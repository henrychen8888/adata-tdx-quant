# -*- coding: utf-8 -*-
"""adata 增量数据层：复权校验、资金流、龙虎榜、财务、概念。

定位：
    TDX lday 负责「全市场、可回测」的骨架数据（离线、快、完整）；
    adata 负责「外部维度」与「权威复权校验」（联网、按需、带缓存）。

所有函数在网络失败时返回 None / 空表，不阻断主流程——
A 股量化最怕的不是没数据，而是因为一个外部接口挂掉导致整条流水线停摆。
"""

from __future__ import annotations

import os
import time
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

_CACHE: Dict[str, object] = {}


def _adata():
    try:
        import adata  # noqa: F401
        return adata
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"adata 未安装，请先 pip install adata（{e}）")


def _cache_dir(root: str) -> str:
    d = os.path.join(root, ".atq", "cache", "adata")
    os.makedirs(d, exist_ok=True)
    return d


def _cached_parquet(path: str, ttl_hours: float, fn) -> pd.DataFrame:
    if os.path.exists(path):
        age_h = (time.time() - os.path.getmtime(path)) / 3600.0
        if age_h < ttl_hours:
            try:
                return pd.read_parquet(path)
            except Exception:
                pass
    df = fn()
    if isinstance(df, pd.DataFrame) and not df.empty:
        try:
            df.to_parquet(path)
        except Exception:
            pass
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


# --------------------------------------------------------------------------- #
# 行情与复权
# --------------------------------------------------------------------------- #
def kline(
    code: str, start_date: str, end_date: Optional[str] = None,
    adjust_type: int = 1, k_type: int = 1, retries: int = 2,
) -> pd.DataFrame:
    """单只股票 K 线（默认前复权）。"""
    ad = _adata()
    for i in range(retries + 1):
        try:
            df = ad.stock.market.get_market(
                stock_code=str(code).zfill(6), start_date=start_date,
                end_date=end_date, k_type=k_type, adjust_type=adjust_type,
            )
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
        except Exception:
            time.sleep(0.5 * (i + 1))
    return pd.DataFrame()


def verify_adjust(
    panel,
    dates: Iterable[str] = (),
    n_periods: int = 20,
    sample: int = 12,
    root: str = ".",
    ttl_hours: float = 12,
) -> pd.DataFrame:
    """用 adata 前复权序列校验 TDX 复权流水线。

    对比口径：指定日期区间的累计收益（不比较绝对价，避免复权基准差异）。
    """
    d = pd.Timestamp(panel.dates[-1])
    d0 = d - pd.Timedelta(days=int(n_periods * 1.6))
    # 优先抽样近期有除权事件的股票，否则随机抽样
    adj = panel.adj
    has_event = (adj.pct_change().abs() > 0.001).any()
    pool = list(adj.columns[has_event]) if has_event.any() else list(panel.codes)
    rng = np.random.default_rng(7)
    codes = list(rng.choice(pool, size=min(sample, len(pool)), replace=False))
    pure = list(rng.choice(panel.codes, size=min(sample, len(pool)), replace=False))

    rows = []
    for code in list(dict.fromkeys(codes + pure)):
        try:
            tdx_r = panel.close_adj[code].loc[:d].iloc[-1] / panel.close_adj[code].loc[:d].iloc[-(n_periods + 1)] - 1
        except Exception:
            continue
        path = os.path.join(_cache_dir(root), f"k_{code}.parquet")
        df = _cached_parquet(path, ttl_hours, lambda c=code: kline(c, d0.strftime("%Y-%m-%d")))
        if df.empty:
            continue
        s = df.set_index("trade_date")["close"].astype(float)
        if len(s) < n_periods + 1:
            continue
        ad_r = s.iloc[-1] / s.iloc[-(n_periods + 1)] - 1
        rows.append(
            {
                "code": code,
                "name": panel.meta["name"].get(code, "") if "name" in panel.meta.columns else "",
                "tdx_ret%": round(tdx_r * 100, 2),
                "adata_ret%": round(ad_r * 100, 2),
                "diff_pct": round((tdx_r - ad_r) * 100, 2),
                "除权": bool(adj[code].pct_change().abs().max() > 0.001),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 情绪与资金
# --------------------------------------------------------------------------- #
def capital_flow(code: str, start_date: str, root: str = ".", ttl_hours: float = 6) -> pd.DataFrame:
    path = os.path.join(_cache_dir(root), f"cf_{code}.parquet")
    ad = _adata()
    return _cached_parquet(
        path, ttl_hours,
        lambda: ad.stock.market.get_capital_flow(stock_code=str(code).zfill(6), start_date=start_date),
    )


def lhb(report_date: str, root: str = ".", ttl_hours: float = 6) -> pd.DataFrame:
    path = os.path.join(_cache_dir(root), f"lhb_{report_date}.parquet")
    ad = _adata()
    return _cached_parquet(
        path, ttl_hours, lambda: ad.sentiment.hot.list_a_list_daily(report_date=report_date)
    )


def core_index(code: str, root: str = ".", ttl_hours: float = 24 * 7) -> pd.DataFrame:
    path = os.path.join(_cache_dir(root), f"fin_{code}.parquet")
    ad = _adata()
    return _cached_parquet(path, ttl_hours, lambda: ad.stock.finance.get_core_index(stock_code=str(code).zfill(6)))


def concepts(code: str, root: str = ".", ttl_hours: float = 24 * 7) -> pd.DataFrame:
    path = os.path.join(_cache_dir(root), f"cc_{code}.parquet")
    ad = _adata()
    return _cached_parquet(path, ttl_hours, lambda: ad.stock.info.get_concept_east(stock_code=str(code).zfill(6)))


# --------------------------------------------------------------------------- #
# 汇总增强
# --------------------------------------------------------------------------- #
def enrich_picks(
    picks: pd.DataFrame,
    trade_date: str,
    root: str = ".",
    with_finance: bool = True,
    with_lhb: bool = True,
    sleep: float = 0.12,
) -> pd.DataFrame:
    """为 Top-N 选股补充：5/10/20 日主力净流入、龙虎榜、ROE/净利增速、概念。"""
    out = picks.copy()
    start = (pd.Timestamp(trade_date) - pd.Timedelta(days=40)).strftime("%Y-%m-%d")

    lhb_df = lhb(trade_date, root) if with_lhb else pd.DataFrame()
    lhb_codes = set(lhb_df["stock_code"].astype(str).str.zfill(6)) if not lhb_df.empty else set()

    flows = []
    for code in out["code"].astype(str):
        cf = capital_flow(code, start, root)
        row = {"code": code, "main5": np.nan, "main10": np.nan, "main20": np.nan}
        if not cf.empty and "main_net_inflow" in cf.columns:
            v = pd.to_numeric(cf["main_net_inflow"], errors="coerce") / 1e8
            row["main5"] = float(v.tail(5).sum())
            row["main10"] = float(v.tail(10).sum())
            row["main20"] = float(v.tail(20).sum())
        flows.append(row)
        time.sleep(sleep)
    out = out.merge(pd.DataFrame(flows), on="code", how="left")
    out["龙虎榜"] = out["code"].astype(str).isin(lhb_codes).map({True: "是", False: ""})

    if with_finance:
        fin = []
        for code in out["code"].astype(str):
            fi = core_index(code, root)
            row = {"code": code, "ROE": np.nan, "净利增速%": np.nan, "毛利率%": np.nan}
            if not fi.empty and "report_date" in fi.columns:
                fi = fi.sort_values("report_date")
                last = fi.iloc[-1]
                row["ROE"] = pd.to_numeric(last.get("roe_wtd"), errors="coerce")
                row["净利增速%"] = pd.to_numeric(last.get("net_profit_yoy_gr"), errors="coerce")
                row["毛利率%"] = pd.to_numeric(last.get("gross_margin"), errors="coerce")
            fin.append(row)
            time.sleep(sleep)
        out = out.merge(pd.DataFrame(fin), on="code", how="left")

    return out

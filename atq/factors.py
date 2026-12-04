# -*- coding: utf-8 -*-
"""因子层：基于 (日期 x 代码) 宽表的向量化因子计算。

所有因子统一约定「值越大越好」，方向已在定义时处理（例如波动率取负）。
因子在横截面上做 z-score（按日）后再加权，避免量纲差异。

注意：通达信 lday 为不复权价，长周期动量会被除权污染。本模块用
    (1) 单日涨跌幅 winsorize 到 ±limit_pct*1.15，
    (2) 除权嫌疑日标记 is_exdiv
两层处理降低污染；对最终候选仍建议用 atq.feed 拉前复权复核。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .tdx import Panel, limit_pct

EPS = 1e-9


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _limit_series(panel: Panel) -> pd.Series:
    names = panel.meta["name"] if "name" in getattr(panel.meta, "columns", []) else pd.Series("", index=panel.codes)
    return pd.Series({c: limit_pct(c, str(names.get(c, "") or "")) for c in panel.codes})


def _clean_returns(panel: Panel) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (复权日收益, 除权嫌疑标记)。

    panel.with_adjust() 已用复权因子消除除权缺口，此处只做极值保护。
    """
    close = panel.close_adj.astype("float64")
    ret = close.pct_change()
    lim = _limit_series(panel)
    is_exdiv = ret.abs() > (lim.values[None, :] * 1.15)
    ret_c = ret.mask(is_exdiv).ffill(limit=3)
    return ret_c, is_exdiv


def zscore(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """按日横截面标准化。"""
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    z = df.sub(mu, axis=0).div(sd, axis=0)
    return z.clip(-clip, clip)


def pct_rank(df: pd.DataFrame) -> pd.DataFrame:
    """按日横截面百分位（0~100）。"""
    return df.rank(axis=1, pct=True) * 100.0


def _roll(df: pd.DataFrame, win: int, fn: str, min_periods: int | None = None) -> pd.DataFrame:
    mp = min_periods if min_periods is not None else max(5, win // 2)
    return getattr(df.rolling(win, min_periods=mp), fn)()


# --------------------------------------------------------------------------- #
# 因子计算
# --------------------------------------------------------------------------- #
def compute_factors(panel: Panel) -> Dict[str, pd.DataFrame]:
    close = panel.close_adj.astype("float64")
    high = panel.high_adj.astype("float64")
    low = panel.low_adj.astype("float64")
    open_ = panel.open_adj.astype("float64")
    vol = panel.volume.astype("float64")
    amt = panel.amount.astype("float64")

    ret, is_exdiv = _clean_returns(panel)
    lim = _limit_series(panel)

    ma5, ma10 = _roll(close, 5, "mean"), _roll(close, 10, "mean")
    ma20, ma60 = _roll(close, 20, "mean"), _roll(close, 60, "mean")

    f: Dict[str, pd.DataFrame] = {}

    # ---- 动量 ----
    f["mom5"] = (close / close.shift(5) - 1)
    f["mom20"] = (close / close.shift(20) - 1)
    f["mom60"] = (close / close.shift(60) - 1)

    # ---- 趋势 ----
    f["trend_align"] = (
        (ma5 > ma10).astype(float) + (ma10 > ma20).astype(float) + (ma20 > ma60).astype(float)
    )
    f["bias20"] = close / ma20 - 1                      # 乖离，过大反而风险
    f["ma20_slope"] = ma20 / ma20.shift(5) - 1

    # MACD(12,26,9) 柱状值，按价格归一化
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    f["macd_hist"] = (dif - dea) * 2 / close

    # RSI14 → 转为「靠近 58 最优」的钟形分
    delta = close.diff()
    up = delta.clip(lower=0).rolling(14, min_periods=8).mean()
    dn = (-delta.clip(upper=0)).rolling(14, min_periods=8).mean()
    rsi = 100 - 100 / (1 + up / (dn + EPS))
    f["rsi_fit"] = -((rsi - 58).abs() / 30.0)
    f["rsi"] = rsi

    # ---- 突破与位置 ----
    hh20 = _roll(high, 20, "max").shift(1)
    f["breakout20"] = (close > hh20).astype(float)
    hh60 = _roll(high, 60, "max")
    ll60 = _roll(low, 60, "min")
    f["pos60"] = (close - ll60) / (hh60 - ll60 + EPS)      # 0~1 区间位置
    f["dist_high60"] = close / hh60 - 1                    # <=0，越接近 0 越强

    # ---- 量价 ----
    f["vol_ratio"] = _roll(vol, 5, "mean") / (_roll(vol, 20, "mean") + EPS)
    f["amt_ratio"] = _roll(amt, 5, "mean") / (_roll(amt, 20, "mean") + EPS)
    f["liq"] = np.log1p(_roll(amt, 20, "mean"))
    # 放量突破：突破且量比>1.3
    f["vol_break"] = f["breakout20"] * (f["vol_ratio"] > 1.3).astype(float)
    # 缩量回调：20 日动量仍正、近 3 日回落、量能收缩
    f["shrink_pull"] = (
        (f["mom20"] > 0.05) & (close < close.shift(3)) & (f["vol_ratio"] < 0.9)
    ).astype(float)

    # ---- 情绪 / 涨停基因 ----
    lim_up = ((ret >= lim.values[None, :] * 0.97) & (close >= high * 0.999)).astype(float)
    f["limitup20"] = lim_up.rolling(20, min_periods=5).sum()
    f["limitup5"] = lim_up.rolling(5, min_periods=2).sum()
    # 连板数：逐列递推（涨停则 +1，否则归零），700 行 x 5000 列毫秒级
    arr = lim_up.values
    streak_arr = np.zeros_like(arr)
    for i in range(1, arr.shape[0]):
        streak_arr[i] = np.where(arr[i] > 0, streak_arr[i - 1] + 1.0, 0.0)
    f["streak"] = pd.DataFrame(streak_arr, index=close.index, columns=close.columns)
    # 炸板：盘中触及涨停价但收盘未封住
    pre_close = close.shift(1)
    touch = high >= pre_close * (1 + lim.values[None, :]) - 0.01
    f["zhadan"] = (touch & (ret < lim.values[None, :] * 0.97)).astype(float)

    # ---- 形态质量 ----
    body = (close - open_).abs()
    rng = (high - low).replace(0, np.nan)
    f["upper_shadow"] = -(((high - close.clip(lower=open_)) / rng).fillna(0))  # 上影线占比取负
    f["body_ratio"] = (body / rng).fillna(0)                                  # 实体饱满度

    # ---- 风险 ----
    f["vol20"] = ret.rolling(20, min_periods=10).std() * np.sqrt(252)
    dd = close / _roll(close, 60, "max") - 1
    f["maxdd60"] = dd.rolling(60, min_periods=20).min()

    # 风险项统一取负（越大越好）
    f["low_vol"] = -f["vol20"]
    f["low_dd"] = -f["maxdd60"].abs()

    f["is_exdiv"] = is_exdiv.astype(float)
    return f


# --------------------------------------------------------------------------- #
# 选股过滤
# --------------------------------------------------------------------------- #
def build_mask(
    panel: Panel,
    min_amount: float = 3e7,
    min_price: float = 3.0,
    max_price: float = 500.0,
    min_bars: int = 120,
    exclude_st: bool = True,
    exclude_bj: bool = True,
    exclude_new: int = 60,
    exclude_limitup: bool = False,
    exclude_suspended: bool = True,
    stabilize: bool = False,
    max_vol20: float | None = None,
    min_traded_days: int | None = None,
) -> pd.DataFrame:
    """生成可交易掩码（True = 可入选）。

    stabilize / max_vol20 / min_traded_days 为「护栏」：
      止跌企稳、波动上限、近 20 日成交天数下限。
    这三项同时作用于选股与回测，避免「回测有护栏、实盘没护栏」的口径漂移。
    """
    close, amt, vol = panel.close, panel.amount, panel.volume
    c_adj = panel.close_adj
    mask = close.notna() & (close >= min_price) & (close <= max_price)
    mask &= (_roll(amt.astype("float64"), 20, "mean") >= min_amount)
    mask &= (close.notna().cumsum() >= min_bars)

    meta = panel.meta
    if exclude_st and "name" in meta.columns:
        names = meta["name"].reindex(panel.codes).fillna("")
        bad = names.str.upper().str.contains("ST") | names.str.contains("退")
        mask.loc[:, bad.values] = False
    if exclude_bj:
        bj = pd.Series([c.startswith(("4", "8", "920")) for c in panel.codes], index=panel.codes)
        mask.loc[:, bj.values] = False
    if exclude_new and "list_date" in meta.columns:
        ld = pd.to_datetime(meta["list_date"].reindex(panel.codes), errors="coerce")
        for i, d in enumerate(mask.index):
            ok = (d - ld).dt.days >= exclude_new
            mask.iloc[i, ~ok.fillna(False).values] = False
    if exclude_limitup:
        lim = _limit_series(panel).values[None, :]
        ret = close.pct_change()
        up = (ret >= lim * 0.97) & (close >= panel.high * 0.999)
        mask &= ~up
    if exclude_suspended:
        mask &= vol > 0
    if stabilize:
        ret5 = c_adj.pct_change(5)
        ma5 = c_adj.rolling(5, min_periods=3).mean()
        mask &= (ret5 > -0.18) & (c_adj > ma5)
    if max_vol20 is not None:
        v20 = c_adj.pct_change().rolling(20, min_periods=10).std() * np.sqrt(252)
        mask &= v20 < max_vol20
    if min_traded_days is not None:
        mask &= (vol > 0).rolling(20, min_periods=10).sum() >= min_traded_days
    return mask

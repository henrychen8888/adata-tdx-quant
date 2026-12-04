# -*- coding: utf-8 -*-
"""回测层：不重叠期次回测（贴近 A 股实盘约束）。

规则：
  1. T 日收盘出信号，T+1 开盘等权买入；
  2. 开盘价已达涨停（一字板）视为无法成交，跳过；
  3. 持有 hold 个交易日后，以开盘价卖出；停牌顺延至下一个有效价；
  4. 每次调仓独立结算，期次不重叠，净值按期收益连乘（避免重叠样本虚增复利）；
  5. 成本按双边计（默认单边 0.15%：佣金+印花税+滑点）；
  6. 可选 MA 择时：指数在均线下方时空仓。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .model import ScoreResult
from .tdx import limit_pct


@dataclass
class BacktestResult:
    equity: pd.Series          # 期次净值（index=调仓日）
    benchmark: pd.Series       # 同期基准净值
    period: pd.DataFrame       # 每期明细
    trades: pd.DataFrame       # 逐笔明细
    metrics: Dict[str, float]


def _limit_frame(panel) -> pd.DataFrame:
    names = panel.meta["name"] if "name" in panel.meta.columns else pd.Series("", index=panel.codes)
    vals = np.array([limit_pct(c, str(names.get(c, "") or "")) for c in panel.codes])
    return pd.DataFrame(np.tile(vals[None, :], (len(panel.close), 1)),
                        index=panel.close.index, columns=panel.codes)


def run_backtest(
    res: ScoreResult,
    top_n: int = 50,
    hold: int = 20,
    rebalance: Optional[int] = None,
    cost: float = 0.0015,
    start: Optional[str] = None,
    end: Optional[str] = None,
    min_score: float = 0.0,
    guard: Optional[Dict[str, bool]] = None,
    timing: Optional[pd.Series] = None,
    min_gap_days: int = 0,
) -> BacktestResult:
    panel = res.panel
    rebalance = rebalance or hold
    dates = panel.close.index
    if start:
        dates = dates[dates >= pd.Timestamp(start)]
    if end:
        dates = dates[dates <= pd.Timestamp(end)]
    if len(dates) <= hold + 5:
        raise ValueError("回测区间过短，至少需要 hold+5 个交易日")

    op, cl = panel.open_adj, panel.close_adj
    op_raw, cl_raw = panel.open, panel.close
    lim = _limit_frame(panel)
    guard = guard or {}
    vol20 = res.factors.get("vol20")
    mom5 = res.factors.get("mom5")
    traded = (panel.volume > 0).rolling(20, min_periods=10).sum()

    sig_list = list(dates[:: max(1, rebalance)])
    sig_list = [d for d in sig_list if panel.dates.get_loc(d) + 1 + hold < len(panel.dates)]

    period_rows, trade_rows = [], []
    for sig in sig_list:
        i = panel.dates.get_loc(sig)
        e_d, x_d = panel.dates[i + 1], panel.dates[i + 1 + hold]

        # 择时
        if timing is not None:
            tv = timing.get(sig, np.nan)
            if not (np.isfinite(tv) and tv > 0):
                period_rows.append({"date": sig, "ret": 0.0, "n": 0, "regime": "空仓"})
                continue

        s = res.score.loc[sig].copy()
        if guard.get("stabilize"):
            # 超跌但不能是接飞刀：近 5 日跌幅 > -18%，且收盘站上近 5 日均价
            ma5_here = cl.iloc[max(0, i - 4): i + 1].mean()
            ok = (mom5.loc[sig] > -0.18) & (cl.iloc[i] > ma5_here)
            s = s.where(ok)
        if guard.get("low_vol") and vol20 is not None:
            s = s.where(vol20.loc[sig] < 0.9)
        if guard.get("traded") :
            s = s.where(traded.loc[sig] >= 18)
        if guard.get("no_limitup"):
            ret = cl.pct_change()
            up = (ret.loc[sig] >= lim.loc[sig] * 0.97) & (cl_raw.loc[sig] >= panel.high.loc[sig] * 0.999)
            s = s.where(~up)

        s = s.dropna()
        if min_score > 0:
            s = s[s >= min_score]
        picks = s.sort_values(ascending=False).head(top_n).index
        if len(picks) == 0:
            period_rows.append({"date": sig, "ret": 0.0, "n": 0, "regime": "无标的"})
            continue

        prev_close = cl_raw.loc[sig, picks]
        buy_px = op_raw.loc[e_d, picks]
        can_buy = ~(buy_px >= prev_close * (1 + lim.loc[e_d, picks] * 0.97))
        can_buy &= buy_px.notna() & (buy_px > 0)
        picks = picks[can_buy]
        if len(picks) == 0:
            period_rows.append({"date": sig, "ret": 0.0, "n": 0, "regime": "全部一字板"})
            continue

        e_px, x_px = op.loc[e_d, picks], op.loc[x_d, picks]
        r = x_px / e_px - 1
        fallback = cl.loc[e_d:x_d, picks].ffill().iloc[-1]
        r = r.where(r.notna(), fallback / e_px - 1)
        r = r.dropna()
        if len(r) == 0:
            period_rows.append({"date": sig, "ret": 0.0, "n": 0, "regime": "无有效价格"})
            continue

        net = r.mean() - 2 * cost
        period_rows.append({"date": sig, "ret": float(net), "n": int(len(r)), "regime": "持仓"})
        for code, rr in r.items():
            trade_rows.append({
                "code": code,
                "name": panel.meta["name"].get(code, "") if "name" in panel.meta.columns else "",
                "signal_date": sig.date(), "entry_date": e_d.date(), "exit_date": x_d.date(),
                "entry": round(float(op_raw.loc[e_d, code]), 2),
                "exit": round(float(op_raw.loc[x_d, code]), 2),
                "ret_pct": round(float(rr - 2 * cost) * 100, 2),
                "score": round(float(res.score.loc[sig, code]), 1),
            })

    period = pd.DataFrame(period_rows).set_index("date")
    if period.empty:
        raise ValueError("回测未产生任何期次")

    equity = (1 + period["ret"]).cumprod()
    # 基准：全市场等权（同一掩码池）同期收益
    pool = cl.pct_change()
    b_rets = []
    for sig in period.index:
        i = panel.dates.get_loc(sig)
        if i + 1 + hold >= len(panel.dates):
            b_rets.append(0.0); continue
        e_d, x_d = panel.dates[i + 1], panel.dates[i + 1 + hold]
        r = (cl.loc[x_d] / cl.loc[e_d] - 1).where(res.mask.reindex([sig]).iloc[0].fillna(False))
        b_rets.append(float(r.mean()) if r.notna().any() else 0.0)
    bench = pd.Series(b_rets, index=period.index).apply(lambda x: 1 + x).cumprod()

    trades = pd.DataFrame(trade_rows)
    metrics = _metrics(period, equity, trades, bench, hold)
    return BacktestResult(equity=equity, benchmark=bench, period=period, trades=trades, metrics=metrics)


def _metrics(period: pd.DataFrame, equity: pd.Series, trades: pd.DataFrame,
             bench: pd.Series, hold: int) -> Dict[str, float]:
    r = period["ret"]
    n = len(r)
    periods_per_year = 252 / max(hold, 1)
    total = equity.iloc[-1] - 1
    ann = (1 + total) ** (periods_per_year / max(n, 1)) - 1
    mdd = float((equity / equity.cummax() - 1).min())
    sharpe = float(r.mean() / r.std() * np.sqrt(periods_per_year)) if r.std() > 0 else 0.0
    downside = r[r < 0].std()
    sortino = float(r.mean() / downside * np.sqrt(periods_per_year)) if downside and downside > 0 else 0.0
    calmar = float(ann / abs(mdd)) if mdd < 0 else 0.0

    if len(trades):
        wins = trades.loc[trades["ret_pct"] > 0, "ret_pct"]
        losses = trades.loc[trades["ret_pct"] <= 0, "ret_pct"]
        win_rate = len(wins) / len(trades)
        avg_win = wins.mean() if len(wins) else 0.0
        avg_loss = losses.mean() if len(losses) else 0.0
        pf = abs(wins.sum() / losses.sum()) if losses.sum() != 0 else 99.0
        avg_trade = trades["ret_pct"].mean()
    else:
        win_rate = avg_win = avg_loss = pf = avg_trade = 0.0

    b_total = bench.iloc[-1] - 1
    holding_ratio = (period["regime"] == "持仓").mean()
    return {
        "累计收益%": round(total * 100, 2),
        "年化收益%": round(ann * 100, 2),
        "最大回撤%": round(mdd * 100, 2),
        "夏普": round(sharpe, 2),
        "索提诺": round(sortino, 2),
        "卡玛": round(calmar, 2),
        "单笔胜率%": round(win_rate * 100, 1),
        "期次胜率%": round(float((r > 0).mean()) * 100, 1),
        "平均盈利%": round(avg_win, 2),
        "平均亏损%": round(avg_loss, 2),
        "盈亏比": round(pf, 2),
        "单笔期望%": round(avg_trade, 2),
        "基准收益%": round(b_total * 100, 2),
        "超额收益%": round((total - b_total) * 100, 2),
        "持仓期占比%": round(holding_ratio * 100, 1),
        "期次数": n,
        "交易笔数": len(trades),
    }

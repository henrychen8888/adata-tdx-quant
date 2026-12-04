# -*- coding: utf-8 -*-
"""模型层：多维度加权打分。

设计要点：
  1. 因子 → 维度分（维度内加权 z-score）→ 总分（维度加权）；
  2. 每个维度单独输出 0~100 分，方便在报告里解释「为什么选它」；
  3. 权重集中在 PRESETS，改策略不用改代码；
  4. 总分再做横截面百分位 → 0~100，便于设阈值。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from .factors import build_mask, compute_factors, pct_rank, zscore
from .tdx import Panel

# --------------------------------------------------------------------------- #
# 维度定义：权重可为负（表示该因子值越大越应扣分）
# --------------------------------------------------------------------------- #
DIMENSIONS: Dict[str, Dict[str, float]] = {
    "趋势": {"trend_align": 0.35, "ma20_slope": 0.25, "macd_hist": 0.25, "bias20": -0.15},
    "动量": {"mom20": 0.40, "mom5": 0.25, "mom60": 0.20, "pos60": 0.15},
    "量价": {"vol_ratio": 0.30, "amt_ratio": 0.20, "vol_break": 0.25, "shrink_pull": 0.15, "liq": 0.10},
    "情绪": {"limitup20": 0.40, "limitup5": 0.25, "streak": 0.20, "zhadan": -0.15},
    "风险": {"low_vol": 0.45, "low_dd": 0.35, "upper_shadow": 0.20},
    "形态": {"body_ratio": 0.40, "dist_high60": 0.40, "pos60": 0.20},
}

PRESETS: Dict[str, Dict[str, float]] = {
    # 波段接力：动量+量价为主，兼顾趋势
    "swing": {"趋势": 0.22, "动量": 0.26, "量价": 0.20, "情绪": 0.12, "风险": 0.10, "形态": 0.10},
    # 趋势中线：趋势权重最高，看重低回撤
    "trend": {"趋势": 0.32, "动量": 0.22, "量价": 0.12, "情绪": 0.06, "风险": 0.16, "形态": 0.12},
    # 打板情绪：涨停基因、连板、量能
    "daban": {"情绪": 0.30, "量价": 0.22, "动量": 0.20, "趋势": 0.10, "风险": 0.08, "形态": 0.10},
    # 防守稳健：低波动低回撤优先
    "defensive": {"风险": 0.40, "趋势": 0.22, "动量": 0.12, "量价": 0.10, "情绪": 0.02, "形态": 0.14},
}

PRESET_ALIAS = {
    "波段": "swing", "接力": "swing",
    "趋势": "trend", "中线": "trend",
    "打板": "daban", "情绪": "daban",
    "防守": "defensive", "稳健": "defensive",
}


@dataclass
class ScoreResult:
    panel: Panel
    factors: Dict[str, pd.DataFrame]
    dims: Dict[str, pd.DataFrame]   # 维度分 0~100
    total_z: pd.DataFrame           # 加权 z 总分
    score: pd.DataFrame             # 总分百分位 0~100
    mask: pd.DataFrame
    preset: str
    weights: Dict[str, float] = field(default_factory=dict)

    def latest(self, top: int = 30, min_score: float = 0.0) -> pd.DataFrame:
        return latest_picks(self, top=top, min_score=min_score)


def resolve_preset(name: str) -> str:
    n = (name or "swing").strip().lower()
    if n in PRESETS:
        return n
    if name in PRESET_ALIAS:
        return PRESET_ALIAS[name]
    raise KeyError(f"未知策略预设：{name}，可选 {list(PRESETS)}")


def score_panel(
    panel: Panel,
    preset: str = "swing",
    custom_weights: Dict[str, float] | None = None,
    mask_kwargs: Dict | None = None,
    dim_spec: Dict[str, Dict[str, float]] | None = None,
    factors: Dict[str, pd.DataFrame] | None = None,
    extra_factors: Dict[str, pd.DataFrame] | None = None,
    extra_weights: Dict[str, float] | None = None,
    extra_dim_weight: float = 0.0,
) -> ScoreResult:
    """打分主入口。

    dim_spec      : atq.calibrate.build_spec 生成的 IC 校准结果；不传则用内置先验。
    extra_factors : 用户自带因子（如通达信封单比、首板时间），需为 (日期 x 代码) 宽表，
                    会被自动横截面标准化并并入「自定义」维度。
    """
    preset = resolve_preset(preset)
    spec = dict(dim_spec or DIMENSIONS)
    w = dict(custom_weights or PRESETS[preset])

    fac = factors if factors is not None else compute_factors(panel)
    if extra_factors:
        fac = {**fac, **extra_factors}
        ew = extra_weights or {k: 1.0 for k in extra_factors}
        s = sum(abs(v) for v in ew.values()) or 1.0
        spec["自定义"] = {k: v / s for k, v in ew.items()}
        w["自定义"] = extra_dim_weight
    elif "自定义" in spec:
        spec.pop("自定义")

    tot = sum(abs(v) for v in w.values())
    w = {k: v / tot for k, v in w.items() if abs(v) > 1e-9}
    z = {k: zscore(v) for k, v in fac.items()}

    dims_z: Dict[str, pd.DataFrame] = {}
    for dim, fw in spec.items():
        if abs(w.get(dim, 0.0)) < 1e-9:
            continue
        s = sum(abs(v) for v in fw.values()) or 1.0
        acc = None
        for fname, fw_w in fw.items():
            term = z[fname] * (fw_w / s)
            acc = term if acc is None else acc + term
        dims_z[dim] = acc

    total = None
    for dim, dw in w.items():
        term = dims_z[dim] * dw
        total = term if total is None else total + term
    assert total is not None

    mask = build_mask(panel, **(mask_kwargs or {}))
    total = total.where(mask)
    dims_pct = {d: pct_rank(v.where(mask)) for d, v in dims_z.items()}
    score = pct_rank(total)

    return ScoreResult(
        panel=panel, factors=fac, dims=dims_pct, total_z=total, score=score,
        mask=mask, preset=preset, weights=w,
    )


def latest_picks(res: ScoreResult, top: int = 30, min_score: float = 0.0) -> pd.DataFrame:
    """取最新交易日的 Top-N 选股结果，附行情与因子原值。"""
    d = res.score.index[-1]
    s = res.score.loc[d].dropna()
    if min_score > 0:
        s = s[s >= min_score]
    s = s.sort_values(ascending=False).head(top)

    panel = res.panel
    def col(df):
        return df.loc[d].reindex(s.index)

    out = pd.DataFrame(
        {
            "code": s.index,
            "name": panel.meta["name"].reindex(s.index).values if "name" in panel.meta.columns else "",
            "score": s.values.round(1),
            "close": col(panel.close).values.round(2),
            "ret1": (col(panel.close) / panel.close.shift(1).loc[d].reindex(s.index) - 1).values * 100,
            "ret5": col(res.factors["mom5"]).values * 100,
            "ret20": col(res.factors["mom20"]).values * 100,
            "ret60": col(res.factors["mom60"]).values * 100,
            "vol_ratio": col(res.factors["vol_ratio"]).values,
            "rsi": col(res.factors["rsi"]).values,
            "limitup20": col(res.factors["limitup20"]).values,
            "streak": col(res.factors["streak"]).values,
            "amt_yi": (col(panel.amount) / 1e8).values,
            "vol20": col(res.factors["vol20"]).values * 100,
            "maxdd60": col(res.factors["maxdd60"]).values * 100,
        }
    )
    for dim in res.dims:
        out[dim] = col(res.dims[dim]).values.round(0)
    out["trade_date"] = d.date()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(2)
    return out.reset_index(drop=True)


def _row_corr(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """逐行 Pearson 相关（先各自按行排名即为 Spearman，无需 scipy）。"""
    am = a.sub(a.mean(axis=1), axis=0)
    bm = b.sub(b.mean(axis=1), axis=0)
    num = (am * bm).sum(axis=1)
    den = np.sqrt((am ** 2).sum(axis=1) * (bm ** 2).sum(axis=1)).replace(0, np.nan)
    return num / den


def ic_analysis(res: ScoreResult, forward: int = 5) -> pd.DataFrame:
    """因子 IC 检验（Rank IC，按日）。forward 为未来 N 日收益。"""
    panel = res.panel
    fwd = panel.close_adj.shift(-forward) / panel.close_adj - 1
    rows = []
    for name, df in res.factors.items():
        if name == "is_exdiv":
            continue
        ic = _row_corr(df.rank(axis=1), fwd.rank(axis=1)).dropna()
        ic = ic[np.isfinite(ic)]
        if len(ic) < 5:
            continue
        rows.append(
            {
                "因子": name,
                "IC均值": ic.mean(),
                "IC_IR": ic.mean() / (ic.std() + 1e-9),
                "IC>0占比": (ic > 0).mean(),
                "样本日": len(ic),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("IC均值", key=lambda s: s.abs(), ascending=False)
    out["IC均值"] = out["IC均值"].round(4)
    out["IC_IR"] = out["IC_IR"].round(3)
    out["IC>0占比"] = out["IC>0占比"].round(3)
    return out.reset_index(drop=True)


def quantile_return(res: ScoreResult, forward: int = 5, q: int = 5) -> pd.DataFrame:
    """按总分分层，统计各层未来 N 日平均收益（单调性检验）。"""
    panel = res.panel
    fwd = panel.close_adj.shift(-forward) / panel.close_adj - 1
    sc = res.score
    labels = np.ceil(sc.rank(axis=1, pct=True) * q).clip(1, q)
    long = pd.DataFrame(
        {"q": labels.stack(), "fwd": fwd.stack()}
    ).dropna()
    out = long.groupby("q")["fwd"].agg(["mean", "count"])
    out["mean"] = out["mean"] * 100
    out.index = [f"Q{int(i)}" for i in out.index]
    return out.rename(columns={"mean": f"{forward}日收益%", "count": "样本数"}).reset_index().rename(columns={"q": "分层"})

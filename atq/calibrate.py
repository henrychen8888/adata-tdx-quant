# -*- coding: utf-8 -*-
"""因子校准层：用样本内 IC 决定因子方向与权重，再交给模型使用。

为什么必须校准：
    同一个因子在不同市场状态下的方向可能相反。2025-2026 样本内，
    动量/波动/流动性因子的 Rank IC 全为负（反转与低波占优），若按「动量越高越好」
    的直觉配权，回测会系统性亏损。校准把方向交给数据，把结构留给人。

流程：
    1. 在训练窗口内计算每个因子的 Rank IC（可多周期加权）；
    2. 以 IC_IR 作为因子权重（带符号），维度内归一化；
    3. 用维度合成分的 IC_IR 决定维度权重；
    4. 输出 spec（可存 JSON），供 model.score_panel 直接使用。
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .model import DIMENSIONS, _row_corr
from .tdx import Panel


def factor_ic(
    panel: Panel,
    factors: Dict[str, pd.DataFrame],
    forward: int = 5,
    start: Optional[str] = None,
    end: Optional[str] = None,
    min_stocks: int = 300,
) -> pd.DataFrame:
    """逐因子 Rank IC 统计（均值、IR、胜率）。"""
    c = panel.close_adj
    fwd = (c.shift(-forward) / c - 1).rank(axis=1)
    idx = c.index
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    fwd = fwd.loc[idx]

    rows = []
    for name, df in factors.items():
        if name in ("is_exdiv", "rsi"):
            continue
        f = df.loc[idx].rank(axis=1)
        valid = (f.notna().sum(axis=1) >= min_stocks) & (fwd.notna().sum(axis=1) >= min_stocks)
        ic = _row_corr(f[valid], fwd[valid]).replace([np.inf, -np.inf], np.nan).dropna()
        if len(ic) < 20:
            continue
        rows.append(
            {
                "factor": name,
                "ic_mean": ic.mean(),
                "ic_std": ic.std(),
                "ic_ir": ic.mean() / (ic.std() + 1e-9),
                "ic_win": (ic > 0).mean(),
                "days": len(ic),
            }
        )
    return pd.DataFrame(rows).sort_values("ic_ir", key=lambda s: s.abs(), ascending=False)


def build_spec(
    panel: Panel,
    factors: Dict[str, pd.DataFrame],
    forward: int = 5,
    train: Optional[Tuple[str, str]] = None,
    dims: Dict[str, Dict[str, float]] = DIMENSIONS,
    min_abs_ic: float = 0.004,
    max_dim_weight: float = 1.0,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], pd.DataFrame]:
    """由训练窗口 IC 生成 (维度内因子权重, 维度权重)。"""
    start, end = train if train else (None, None)
    ic = factor_ic(panel, factors, forward=forward, start=start, end=end)
    ic_map = {r["factor"]: r for _, r in ic.iterrows()}

    dim_spec: Dict[str, Dict[str, float]] = {}
    for dim, fw in dims.items():
        picked = {}
        for fname in fw:
            r = ic_map.get(fname)
            if r is None or abs(r["ic_mean"]) < min_abs_ic:
                continue
            picked[fname] = float(np.clip(r["ic_ir"], -3, 3))
        if not picked:
            dim_spec[dim] = dict(fw)  # 全部不显著时退回默认方向
            continue
        s = sum(abs(v) for v in picked.values())
        dim_spec[dim] = {k: v / s for k, v in picked.items()}

    # 维度权重：用维度合成分的 IC_IR
    from .factors import zscore

    z = {k: zscore(v) for k, v in factors.items()}
    dim_scores = {}
    for dim, fw in dim_spec.items():
        acc = None
        for fname, w in fw.items():
            term = z[fname] * w
            acc = term if acc is None else acc + term
        dim_scores[dim] = acc

    c = panel.close_adj
    fwd = (c.shift(-forward) / c - 1).rank(axis=1)
    idx = c.index
    if start is not None:
        idx = idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]
    dim_ir = {}
    for dim, df in dim_scores.items():
        f = df.loc[idx].rank(axis=1)
        valid = (f.notna().sum(axis=1) >= 300) & (fwd.loc[idx].notna().sum(axis=1) >= 300)
        ic_d = _row_corr(f[valid], fwd.loc[idx][valid]).replace([np.inf, -np.inf], np.nan).dropna()
        dim_ir[dim] = float(ic_d.mean() / (ic_d.std() + 1e-9)) if len(ic_d) > 5 else 0.0

    pos = {d: max(v, 0.0) for d, v in dim_ir.items()}
    if sum(pos.values()) <= 0:            # 全部为负：取绝对值最大的方向
        best = max(dim_ir, key=lambda d: abs(dim_ir[d]))
        pos = {d: (1.0 if d == best else 0.0) for d in dim_ir}
    tot = sum(pos.values())
    dim_weights = {d: v / tot for d, v in pos.items() if v / tot > 0.01}
    s = sum(dim_weights.values())
    dim_weights = {d: v / s for d, v in dim_weights.items()}

    report = ic.copy()
    report["维度"] = report["factor"].map(
        {f: d for d, fw in dims.items() for f in fw}
    )
    report["维度IC_IR"] = report["维度"].map(dim_ir)
    return dim_spec, dim_weights, report


def save_spec(path: str, dim_spec, dim_weights, meta: dict | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"dim_spec": dim_spec, "dim_weights": dim_weights, "meta": meta or {}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_spec(path: str):
    with open(path, "r", encoding="utf-8") as f:
        p = json.load(f)
    return p["dim_spec"], p["dim_weights"], p.get("meta", {})

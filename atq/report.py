# -*- coding: utf-8 -*-
"""交付层：生成单页 HTML 报告（自包含，无外部依赖）。"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _svg_curve(equity: pd.Series, bench: Optional[pd.Series], width=880, height=260) -> str:
    """净值曲线（内联 SVG）。"""
    if len(equity) < 2:
        return "<p>样本不足</p>"
    xs = np.linspace(0, width, len(equity))
    all_vals = np.concatenate([equity.values, bench.values if bench is not None and len(bench) == len(equity) else []])
    lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
    pad = (hi - lo) * 0.08 or 0.02
    lo, hi = lo - pad, hi + pad

    def path(vals):
        ys = height - (np.asarray(vals) - lo) / (hi - lo) * height
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        return pts

    grid = "".join(
        f'<line x1="0" y1="{height - (v - lo) / (hi - lo) * height:.1f}" x2="{width}" '
        f'y2="{height - (v - lo) / (hi - lo) * height:.1f}" stroke="#e8e8ee" stroke-width="1"/>'
        f'<text x="4" y="{height - (v - lo) / (hi - lo) * height - 4:.1f}" font-size="10" fill="#9aa0ab">{v:.2f}</text>'
        for v in np.linspace(lo, hi, 5)
    )
    bench_line = ""
    if bench is not None and len(bench) == len(equity):
        bench_line = (f'<polyline points="{path(bench.values)}" fill="none" stroke="#9aa0ab" '
                      f'stroke-width="1.4" stroke-dasharray="4,3"/>')
    return f"""<svg viewBox="0 0 {width} {height + 20}" width="100%" style="max-width:{width}px">
      {grid}
      <polyline points="{path(equity.values)}" fill="none" stroke="#c0392b" stroke-width="2.2"/>
      {bench_line}
    </svg>"""


def _table(df: pd.DataFrame, max_rows: int = 60, cls: str = "") -> str:
    if df is None or len(df) == 0:
        return '<p class="muted">无数据</p>'
    d = df.head(max_rows).copy()
    head = "".join(f"<th>{c}</th>" for c in d.columns)
    rows = []
    for _, r in d.iterrows():
        tds = []
        for c in d.columns:
            v = r[c]
            style = ""
            if isinstance(v, (int, float, np.floating)) and not pd.isna(v):
                txt = f"{v:,.2f}" if abs(v) < 1e6 else f"{v:,.0f}"
                if c in ("ret_pct", "ret1", "ret5", "ret20", "ret60", "5日收益%", "20日收益%",
                         "10日收益%", "1日收益%", "3日收益%", "平均盈利%", "平均亏损%"):
                    style = ' class="up"' if v > 0 else (' class="down"' if v < 0 else "")
                elif c in ("score",):
                    style = ' class="score"'
            else:
                txt = "" if pd.isna(v) else str(v)
            tds.append(f"<td{style}>{txt}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def _kpi(name: str, value, unit: str = "", tone: str = "") -> str:
    cls = f"kpi {tone}"
    return f'<div class="{cls}"><div class="kpi-v">{value}<span>{unit}</span></div><div class="kpi-n">{name}</div></div>'


def build_report(
    path: str,
    picks: pd.DataFrame,
    metrics: Dict[str, float],
    equity: pd.Series,
    benchmark: pd.Series,
    quantile: pd.DataFrame,
    ic: pd.DataFrame,
    trades: pd.DataFrame,
    meta: Dict,
) -> str:
    m = metrics
    tone = lambda v: "pos" if v > 0 else ("neg" if v < 0 else "")
    kpis = "".join([
        _kpi("年化收益", f"{m.get('年化收益%', 0):.1f}", "%", tone(m.get("年化收益%", 0))),
        _kpi("累计收益", f"{m.get('累计收益%', 0):.1f}", "%", tone(m.get("累计收益%", 0))),
        _kpi("最大回撤", f"{m.get('最大回撤%', 0):.1f}", "%", "neg"),
        _kpi("夏普", f"{m.get('夏普', 0):.2f}"),
        _kpi("单笔胜率", f"{m.get('单笔胜率%', 0):.1f}", "%"),
        _kpi("单笔期望", f"{m.get('单笔期望%', 0):.2f}", "%", tone(m.get("单笔期望%", 0))),
        _kpi("超额收益", f"{m.get('超额收益%', 0):.1f}", "%", tone(m.get("超额收益%", 0))),
        _kpi("交易笔数", m.get("交易笔数", 0)),
    ])

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>AData-TDX-Quant 选股报告 {meta.get('date','')}</title>
<style>
  :root {{ --ink:#1c1f26; --sub:#6b7280; --line:#e8e8ee; --bg:#fbfbfd; --accent:#c0392b; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; font-size:13px; line-height:1.6; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:28px 24px 60px; }}
  h1 {{ font-size:22px; margin:0 0 4px; letter-spacing:.5px; }}
  h2 {{ font-size:15px; margin:34px 0 12px; padding-left:9px; border-left:3px solid var(--accent); }}
  .meta {{ color:var(--sub); font-size:12px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(8,1fr); gap:10px; }}
  .kpi {{ background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px 10px; text-align:center; }}
  .kpi-v {{ font-size:19px; font-weight:600; font-variant-numeric:tabular-nums; }}
  .kpi-v span {{ font-size:11px; color:var(--sub); margin-left:1px; }}
  .kpi-n {{ font-size:11px; color:var(--sub); margin-top:2px; }}
  .kpi.pos .kpi-v {{ color:#c0392b; }} .kpi.neg .kpi-v {{ color:#1e8449; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
  table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }}
  th {{ text-align:right; font-weight:500; color:var(--sub); font-size:11px; padding:7px 8px;
        border-bottom:1px solid var(--line); white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  td {{ text-align:right; padding:6px 8px; border-bottom:1px solid #f4f4f8; font-size:12px; white-space:nowrap; }}
  tbody tr:hover {{ background:#fafafd; }}
  td.up {{ color:#c0392b; }} td.down {{ color:#1e8449; }}
  td.score {{ font-weight:600; }}
  .muted {{ color:var(--sub); font-size:12px; }}
  .note {{ background:#fff8e6; border:1px solid #f0e0b0; border-radius:8px; padding:12px 14px;
           font-size:12px; color:#6b5320; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  @media (max-width:820px) {{ .kpis {{ grid-template-columns:repeat(4,1fr); }} .grid2 {{ grid-template-columns:1fr; }} }}
</style></head><body><div class="wrap">
<h1>AData-TDX-Quant 选股报告</h1>
<div class="meta">数据截止 <b>{meta.get('date','')}</b> · 模型 <b>{meta.get('preset','')}</b> · 池容量 {meta.get('pool','')} 只 ·
持仓 {meta.get('top_n','')} 只 / 持有 {meta.get('hold','')} 日 · 成本 {meta.get('cost','')}%/边 · 复权口径：通达信 lday + 前复权因子</div>
<div class="kpis">{kpis}</div>

<h2>净值曲线</h2>
<div class="card">
{_svg_curve(equity, benchmark)}
<div class="muted">红线＝策略（期次净值）；灰虚线＝同期全市场等权基准。期次不重叠，按期收益连乘。</div>
</div>

<h2>今日选股（Top {meta.get('top_n','')}）</h2>
<div class="card">{_table(picks, 60)}</div>

<h2>模型分层检验（未来 {meta.get('forward', 5)} 日收益）</h2>
<div class="grid2">
  <div class="card">{_table(quantile, 10)}</div>
  <div class="card">{_table(ic.head(12), 12)}</div>
</div>
<div class="muted" style="margin-top:6px">左：按总分十分位，检验单调性；右：单因子 Rank IC（正值为「越大越好」的方向）。</div>

<h2>最近交易明细</h2>
<div class="card">{_table(trades.tail(30).iloc[::-1] if len(trades) else trades, 30)}</div>

<h2>结论与风险</h2>
<div class="note">
<b>口径说明：</b>回测为 T 日收盘出信号、T+1 开盘买入、持有 N 日后开盘卖出；一字板（开盘价≥涨停价）视为无法成交并剔除；
双边成本 {meta.get('cost','')}%/边已计入；使用前复权价，除权跳空不会造成虚假亏损；期次不重叠，净值按期收益连乘。<br>
<b>维度分读法：</b>各维度为横截面百分位（0~100）。本模型经 IC 校准后权重为负（反转/低波方向），
因此「趋势 100」表示该股趋势更弱、「动量 100」表示跌得更多，属正常现象，不是数据错误。<br>
<b>风险提示：</b>因子方向由训练窗口 IC 决定，存在风格切换风险；样本外仅 7 个调仓期，统计效力有限；本报告为量化研究记录，不构成投资建议。
跨市场状态使用前，请重跑 <code>atq calibrate</code> 校准方向，并关注样本外超额是否衰减。
</div>
</div></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path

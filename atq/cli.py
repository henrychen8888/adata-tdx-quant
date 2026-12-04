# -*- coding: utf-8 -*-
"""命令行入口：python -m atq <command>"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import pandas as pd

from . import __version__
from .backtest import run_backtest
from .calibrate import build_spec, load_spec, save_spec
from .factors import compute_factors
from .model import PRESETS, ic_analysis, quantile_return, score_panel
from .report import build_report
from .tdx import TdxStore, load_panel, save_panel

DEFAULT_ROOT = r"d:/new_tdx"

# 工作目录：优先 ATQ_HOME，其次当前目录（产物落在用户项目里，不污染 Skill 安装目录）
PROJ = os.environ.get("ATQ_HOME") or os.getcwd()
def _find_pkg_root() -> str:
    """定位包根：向上查找含 SKILL.md 或 config/ 的目录（兼容 <proj>/atq 与 <skill>/scripts/atq）。"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        d = os.path.dirname(d)
        if os.path.exists(os.path.join(d, "SKILL.md")) or os.path.isdir(os.path.join(d, "config")):
            return d
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


PKG_ROOT = _find_pkg_root()


# --------------------------------------------------------------------------- #
def _root(args) -> str:
    root = args.root or os.environ.get("TDX_ROOT") or DEFAULT_ROOT
    if not os.path.isdir(os.path.join(root, "vipdoc")):
        sys.exit(f"通达信目录无效：{root}（用 --root 指定，或设置环境变量 TDX_ROOT）")
    return root


def _panel(args, root: str):
    cache = os.path.join(PROJ, ".atq", "data", f"panel_{args.bars}")
    fresh = args.refresh
    stamp = f"{cache}.manifest.json"
    if not fresh and os.path.exists(stamp):
        age_h = (time.time() - os.path.getmtime(stamp)) / 3600
        if age_h < args.max_age and not args.refresh:
            pn = load_panel(cache)
            if pn is not None:
                print(f"[数据] 缓存命中 {pn.close.shape} 截止 {pn.last_date().date()}（{age_h:.1f}h 前）", flush=True)
                return pn
    print(f"[数据] 读取通达信 lday（{args.bars} 根）...", flush=True)
    t0 = time.time()
    pn = TdxStore(root).load_panel(max_bars=args.bars, progress=True)
    save_panel(pn, cache)
    print(f"[数据] {pn.close.shape} 只×日  用时 {time.time()-t0:.1f}s  截止 {pn.last_date().date()}", flush=True)
    return pn


def _weights(args):
    """返回 (dim_spec, dim_weights)。先找工作目录 config/，再找 Skill 随包 config/。"""
    if args.weights:
        path = args.weights
        if not os.path.exists(path):
            sys.exit(f"权重文件不存在：{path}")
        spec, w, meta = load_spec(path)
        print(f"[权重] {path}（训练窗口 {meta.get('train')}）", flush=True)
        return spec, w

    for cand in (
        os.path.join(PROJ, "config", f"weights_{args.model}.json"),
        os.path.join(PKG_ROOT, "config", f"weights_{args.model}.json"),
        os.path.join(PKG_ROOT, "config", "weights_reversal.json") if args.model == "reversal" else "",
    ):
        if cand and os.path.exists(cand):
            spec, w, meta = load_spec(cand)
            print(f"[权重] {cand}（训练窗口 {meta.get('train')}）", flush=True)
            return spec, w
    return None, None


def _apply_best(panel, args):
    """构造 ScoreResult：优先 IC 校准权重，其次预设先验。护栏统一进掩码。"""
    fac = compute_factors(panel)
    spec, w = _weights(args)
    preset = PRESET_OF.get(args.model, args.model)
    if spec is None:
        print(f"[权重] 未找到校准文件，使用内置先验 {preset}", flush=True)
    mask_kw = dict(min_amount=args.min_amount, exclude_st=True,
                   exclude_bj=not args.include_bj, exclude_new=args.min_new_days)
    if args.guard:
        mask_kw.update(stabilize=True, max_vol20=args.max_vol, min_traded_days=18)
    res = score_panel(panel, preset=preset, custom_weights=w, dim_spec=spec, factors=fac,
                      mask_kwargs=mask_kw)
    return res, fac


# --------------------------------------------------------------------------- #
def cmd_update(args):
    _panel(args, _root(args))


def cmd_calibrate(args):
    pn = _panel(args, _root(args))
    fac = compute_factors(pn)
    spec, w, rep = build_spec(pn, fac, forward=args.forward, train=(args.train_start, args.train_end))
    out = os.path.join(PROJ, "config", f"weights_{args.model}.json")
    save_spec(out, spec, w, meta={"train": [args.train_start, args.train_end], "forward": args.forward,
                                  "built": datetime.now().isoformat(timespec="seconds"),
                                  "bars": args.bars})
    print(f"\n[校准] 权重已写入 {out}")
    print("\n维度权重：", {k: round(v, 3) for k, v in w.items()})
    for d, s in spec.items():
        print(f"  {d}: ", {k: round(v, 3) for k, v in s.items()})
    print("\n因子 IC（训练窗口）：")
    print(rep[["factor", "维度", "ic_mean", "ic_ir", "ic_win", "days"]].head(15).to_string(index=False))


def cmd_screen(args):
    pn = _panel(args, _root(args))
    res, _ = _apply_best(pn, args)
    picks = res.latest(top=args.top, min_score=args.min_score)
    stamp = str(pn.last_date().date())
    out = os.path.join(PROJ, "out", f"picks_{args.model}_{stamp}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    picks.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[选股] {stamp}  {len(picks)} 只 → {out}\n")
    cols = ["code", "name", "score", "close", "ret1", "ret20", "vol_ratio", "limitup20"] + list(res.dims)
    print(picks[[c for c in cols if c in picks.columns]].to_string(index=False))

    if args.block:
        st = TdxStore(_root(args))
        path = st.write_block(args.block, picks["code"].tolist(), allow_create=args.allow_create, overwrite=args.overwrite)
        print(f"\n[通达信] 已写入板块 {args.block}：{path}")
        print("         通达信里按 F6/E 打开板块即可看到；若未显示，重启通达信。")


def cmd_backtest(args):
    pn = _panel(args, _root(args))
    res, _ = _apply_best(pn, args)
    timing = None
    if args.timing:
        timing = TdxStore(_root(args)).index_timing(INDEX_CODE, "sh", ma=args.timing_ma,
                                                    max_bars=args.bars + 30).reindex(pn.dates).ffill().fillna(0)
    bt = run_backtest(res, top_n=args.top, hold=args.hold, rebalance=args.rebalance,
                      cost=args.cost / 100, start=args.start, end=args.end,
                      min_score=args.min_score, timing=timing)
    print("\n[回测]")
    for k, v in bt.metrics.items():
        print(f"  {k:12s} {v}")
    out = os.path.join(PROJ, "out", f"trades_{args.model}.csv")
    bt.trades.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[交易明细] {out}")
    return res, bt


def cmd_run(args):
    pn = _panel(args, _root(args))
    res, fac = _apply_best(pn, args)

    stamp = str(pn.last_date().date())
    picks = res.latest(top=args.top, min_score=args.min_score)

    if args.enrich:
        try:
            from .feed import enrich_picks
            print("[增强] 拉取资金流/财务（adata）...", flush=True)
            picks = enrich_picks(picks, stamp, root=PROJ)
        except Exception as e:
            print(f"[增强] 跳过：{e}")

    out_csv = os.path.join(PROJ, "out", f"picks_{args.model}_{stamp}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    picks.to_csv(out_csv, index=False, encoding="utf-8-sig")

    timing = None
    if args.timing:
        timing = TdxStore(_root(args)).index_timing(INDEX_CODE, "sh", ma=args.timing_ma,
                                                    max_bars=args.bars + 30).reindex(pn.dates).ffill().fillna(0)
    bt = run_backtest(res, top_n=args.top, hold=args.hold, rebalance=args.rebalance,
                      cost=args.cost / 100, start=args.start, end=args.end,
                      min_score=args.min_score, timing=timing)

    q = quantile_return(res, forward=args.forward)
    ic = ic_analysis(res, forward=args.forward)
    out_html = os.path.join(PROJ, "out", f"report_{args.model}_{stamp}.html")
    build_report(
        out_html, picks, bt.metrics, bt.equity, bt.benchmark, q, ic, bt.trades,
        {
            "date": stamp, "preset": args.model, "pool": int(res.mask.iloc[-1].sum()),
            "top_n": args.top, "hold": args.hold, "cost": args.cost,
            "forward": args.forward,
        },
    )
    print(f"\n[选股] {len(picks)} 只 → {out_csv}")
    print("[回测]")
    for k, v in bt.metrics.items():
        print(f"  {k:12s} {v}")
    print(f"\n[报告] {out_html}")

    if args.block:
        st = TdxStore(_root(args))
        path = st.write_block(args.block, picks["code"].tolist(), allow_create=args.allow_create, overwrite=args.overwrite)
        print(f"[通达信] 板块 {args.block} 已更新（{len(picks)} 只）：{path}")
    return out_html


def cmd_verify(args):
    from .feed import verify_adjust
    pn = _panel(args, _root(args))
    df = verify_adjust(pn, n_periods=args.verify_days, sample=args.verify_n, root=PROJ)
    print("\n[复权校验] TDX 前复权 vs adata 前复权（累计收益对比）")
    print(df.to_string(index=False))
    if len(df):
        print(f"\n平均绝对偏差 {df['diff_pct'].abs().mean():.2f} 个百分点（<1 为优，>3 需检查除权处理）")


def cmd_blocks(args):
    st = TdxStore(_root(args))
    pairs = st.block_map()
    rows = []
    for name, code in pairs:
        rows.append({"板块": name, "代码": code, "成分数": len(st.read_block(name))})
    df = pd.DataFrame(rows)
    if df.empty:
        print("未解析到已注册板块（blocknew.cfg 缺失或无记录）")
        return
    df = df.sort_values("成分数", ascending=False)
    print(df.head(args.limit).to_string(index=False))
    n_files = len([f for f in os.listdir(st.blocknew) if f.lower().endswith(".blk")]) if os.path.isdir(st.blocknew) else 0
    print(f"\n已注册 {len(df)} 个板块，.blk 文件 {n_files} 个。")
    print("提示：.blk 文件名是板块代码（如「首板」→ SB.blk），写板块时直接传中文名即可。")


# --------------------------------------------------------------------------- #
INDEX_CODE = "000001"

# 模型名 → 维度结构预设
PRESET_OF = {"reversal": "swing", "momentum": "swing", "daban": "daban",
             "swing": "swing", "trend": "trend", "defensive": "defensive"}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", help="通达信安装目录（默认 d:/new_tdx 或 TDX_ROOT）")
    common.add_argument("--bars", type=int, default=500, help="读取的日线根数（默认 500，约 2 年）")
    common.add_argument("--refresh", action="store_true", help="强制重建行情缓存")
    common.add_argument("--max-age", type=float, default=8, help="缓存有效期（小时，默认 8）")
    common.add_argument("--model", default="reversal",
                        choices=["reversal", "momentum", "swing", "trend", "daban", "defensive"],
                        help="模型：reversal=IC校准低吸(默认) / momentum=先验动量 / daban=打板情绪")
    common.add_argument("--weights", help="指定 IC 校准权重 JSON")
    common.add_argument("--top", type=int, default=50, help="持仓/选股数量")
    common.add_argument("--hold", type=int, default=20, help="持有交易日数")
    common.add_argument("--rebalance", type=int, help="调仓间隔（默认=hold）")
    common.add_argument("--cost", type=float, default=0.15, help="单边成本 %%（默认 0.15）")
    common.add_argument("--start", help="回测起始日 YYYY-MM-DD")
    common.add_argument("--end", help="回测结束日")
    common.add_argument("--min-score", type=float, default=0.0, help="入选最低分（0~100）")
    common.add_argument("--min-amount", type=float, default=3e7, help="20日日均成交额下限（元）")
    common.add_argument("--min-new-days", type=int, default=60, help="上市天数下限")
    common.add_argument("--include-bj", action="store_true", help="纳入北交所")
    common.add_argument("--guard", action="store_true", help="启用止跌/低波/流动性护栏")
    common.add_argument("--max-vol", type=float, default=0.7, help="护栏：20日年化波动率上限（小数，默认 0.8=80%%）")
    common.add_argument("--timing", action="store_true", help="启用指数 MA 择时（空仓信号）")
    common.add_argument("--timing-ma", type=int, default=20, help="择时均线周期")
    common.add_argument("--forward", type=int, default=20, help="分层/IC 检验的前瞻天数")
    common.add_argument("--train-start", default="2024-11-01")
    common.add_argument("--train-end", default="2026-04-30")
    common.add_argument("--block", help="写入通达信自定义板块名（需先在通达信建好空板块）")
    common.add_argument("--allow-create", action="store_true", help="允许直接生成未注册的 .blk")
    common.add_argument("--overwrite", action="store_true", help="允许覆盖已有成分股的板块")
    common.add_argument("--enrich", action="store_true", help="用 adata 补充资金流/财务/龙虎榜")
    common.add_argument("--verify-days", type=int, default=20)
    common.add_argument("--verify-n", type=int, default=12)
    common.add_argument("--limit", type=int, default=30, help="blocks 命令显示条数")

    p = argparse.ArgumentParser(prog="atq", description=f"AData-TDX-Quant v{__version__} — A股通达信量化选股流水线")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, helptext in [
        ("update", cmd_update, "刷新行情缓存"),
        ("calibrate", cmd_calibrate, "IC 校准因子方向与权重"),
        ("screen", cmd_screen, "今日选股（可写入通达信板块）"),
        ("backtest", cmd_backtest, "回测"),
        ("run", cmd_run, "选股+回测+HTML 报告（默认全流程）"),
        ("verify", cmd_verify, "adata 复权校验"),
        ("blocks", cmd_blocks, "列出自定义板块"),
    ]:
        sp = sub.add_parser(name, parents=[common], help=helptext, description=helptext)
        sp.set_defaults(func=fn)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

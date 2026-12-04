# -*- coding: utf-8 -*-
"""环境自检：依赖、通达信目录、板块注册表、数据新鲜度。

用法：python <skill>/scripts/check_env.py [--root d:/new_tdx]
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys


def ok(msg):
    print(f"  [OK]   {msg}")


def warn(msg):
    print(f"  [WARN] {msg}")


def err(msg):
    print(f"  [FAIL] {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("TDX_ROOT", r"d:/new_tdx"))
    args = ap.parse_args()
    fails = 0

    print("1) Python 依赖")
    print(f"   python {sys.version.split()[0]}")
    for pkg, required in (("pandas", True), ("numpy", True), ("pyarrow", False), ("adata", False)):
        try:
            m = importlib.import_module(pkg)
            ok(f"{pkg} {getattr(m, '__version__', '')}")
        except Exception:
            if required:
                fails += 1
                err(f"{pkg} 未安装（必需）：pip install {pkg}")
            else:
                warn(f"{pkg} 未安装（可选：缺失将降级为 pickle 缓存 / 无法做复权校验与资金流增强）")

    print("\n2) 通达信目录")
    vipdoc = os.path.join(args.root, "vipdoc")
    if not os.path.isdir(vipdoc):
        fails += 1
        err(f"未找到 {vipdoc}（用 --root 指定安装目录，或设置 TDX_ROOT）")
        print("\n结论：环境不完整，先安装通达信并下载盘后数据。")
        return 1
    ok(f"vipdoc: {vipdoc}")
    total = 0
    for mk in ("sh", "sz", "bj"):
        d = os.path.join(vipdoc, mk, "lday")
        n = len([f for f in os.listdir(d) if f.endswith(".day")]) if os.path.isdir(d) else 0
        total += n
        print(f"         {mk}/lday: {n} 个 .day 文件")
    if total < 1000:
        warn("日线文件偏少，可能未下载完整盘后数据（通达信：盘后数据下载 → 日线）")
    else:
        ok(f"合计 {total} 个日线文件")

    print("\n3) 自定义板块")
    bn = os.path.join(args.root, "T0002", "blocknew")
    cfg = os.path.join(bn, "blocknew.cfg")
    if os.path.exists(cfg):
        raw = open(cfg, "rb").read()
        pairs = []
        for off in range(0, len(raw) - 119, 120):
            rec = raw[off:off + 120]
            name = rec[:50].split(b"\x00")[0].decode("gbk", errors="ignore").strip()
            code = rec[50:100].split(b"\x00")[0].decode("ascii", errors="ignore").strip()
            if name and code:
                pairs.append((name, code))
        ok(f"已注册 {len(pairs)} 个板块，例如：{[p[0] for p in pairs[:5]]}")
        print("         提示：.blk 文件名是板块代码（如「首板」→ SB.blk），写入时传中文名即可。")
    else:
        warn(f"未找到 {cfg}，写入板块将只能生成未登记的 .blk")

    print("\n4) 数据新鲜度")
    try:
        # atq 包位于 Skill 根目录下的 atq/
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from atq.tdx import TdxStore

        st = TdxStore(args.root)
        df = st.read_index("000001", "sh", 5)
        if not df.empty:
            last = df["date"].iloc[-1].date()
            ok(f"上证指数最新交易日：{last}")
            import datetime as _dt

            gap = (_dt.date.today() - last).days
            if gap > 4:
                warn(f"距今天 {gap} 天，可能未下载最新盘后数据")
    except Exception as e:
        warn(f"读取指数失败：{e}")

    print("\n结论：" + ("环境可用，可直接运行 `python scripts/atq.py run --guard`" if fails == 0 else "存在阻断项，请先修复 FAIL 项"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

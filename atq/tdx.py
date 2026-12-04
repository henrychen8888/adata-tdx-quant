# -*- coding: utf-8 -*-
"""通达信本地数据访问层。

职责：
  1. 读取 vipdoc/**/lday/*.day 二进制日线，拼成 (日期 x 代码) 宽表 Panel；
  2. 读取/写入 T0002/blocknew/*.blk 自定义板块；
  3. 提供股票名称、上市日期、板块、涨跌停幅度等静态信息。

lday 文件为定长 32 字节记录，小端：
    date(u4, YYYYMMDD) open(u4) high(u4) low(u4) close(u4) amount(f4) volume(u4) reserved(u4)
其中价格单位为分（/100），amount 单位为元，volume 单位为股。
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REC_SIZE = 32
REC_DTYPE = np.dtype(
    [
        ("date", "<u4"),
        ("open", "<u4"),
        ("high", "<u4"),
        ("low", "<u4"),
        ("close", "<u4"),
        ("amount", "<f4"),
        ("volume", "<u4"),
        ("rsv", "<u4"),
    ]
)

MARKETS = ("sh", "sz", "bj")


# --------------------------------------------------------------------------- #
# 静态信息：名称 / 上市日期（离线，来自 adata 内置 code.csv）
# --------------------------------------------------------------------------- #
def _adata_code_csv() -> Optional[str]:
    """定位 adata 内置的 code.csv（含 5640 只股票代码、简称、上市日）。"""
    try:
        from adata.stock.cache import get_code_csv_path  # type: ignore

        p = get_code_csv_path()
        if os.path.exists(p):
            return p
    except Exception:
        pass
    for base in (
        os.path.expanduser("~/.workbuddy"),
        r"C:\Users\admin\dev\vibe-research\.venv\Lib\site-packages",
    ):
        p = os.path.join(base, "adata", "stock", "cache", "code.csv")
        if os.path.exists(p):
            return p
    return None


def load_code_meta() -> pd.DataFrame:
    """返回 [code, name, list_date]；adata 缺失时返回空表（由 TdxStore 回退扫描）。"""
    p = _adata_code_csv()
    if not p:
        return pd.DataFrame(columns=["code", "name", "list_date"])
    df = pd.read_csv(p, dtype={"stock_code": str})
    df["code"] = df["stock_code"].str.zfill(6)
    df["name"] = df["short_name"].fillna("").str.replace(" ", "", regex=False)
    df["list_date"] = pd.to_datetime(df.get("list_date2"), errors="coerce")
    return df[["code", "name", "list_date"]].drop_duplicates("code")


# A 股代码前缀白名单（用于 adata 不可用时回退，且天然排除指数/基金/债券）
_STOCK_PREFIX = (
    "600", "601", "603", "605", "688", "689",
    "000", "001", "002", "003", "300", "301", "302",
    "430", "831", "832", "833", "834", "835", "836", "837", "838", "839",
    "870", "871", "872", "873", "920",
)


def limit_pct(code: str, name: str = "") -> float:
    """按板块返回涨跌停幅度（不含 ST 特例以外的历史变更）。"""
    if "ST" in name.upper() or "退" in name:
        return 0.05
    if code.startswith(("300", "301", "302")):
        return 0.20
    if code.startswith(("688", "689")):
        return 0.20
    if code.startswith(("8", "4", "920")):
        return 0.30
    return 0.10


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Panel:
    """全市场日线宽表。index=交易日(DatetimeIndex)，columns=6 位代码。

    adj 为前复权因子（最后一日=1）。close_adj = close * adj，用于因子与回测；
    close 保持原始价，用于展示（与通达信盘面对齐）。
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    amount: pd.DataFrame
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    adj: pd.DataFrame = field(default_factory=pd.DataFrame)

    def _f(self, name: str) -> pd.DataFrame:
        df = getattr(self, name)
        if self.adj is None or self.adj.empty:
            return df
        return df * self.adj

    @property
    def open_adj(self) -> pd.DataFrame:
        return self._f("open")

    @property
    def high_adj(self) -> pd.DataFrame:
        return self._f("high")

    @property
    def low_adj(self) -> pd.DataFrame:
        return self._f("low")

    @property
    def close_adj(self) -> pd.DataFrame:
        return self._f("close")

    @property
    def codes(self) -> List[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index  # type: ignore[return-value]

    @property
    def ret1(self) -> pd.DataFrame:
        return self.close_adj.pct_change()

    def slice(self, start=None, end=None) -> "Panel":
        idx = self.close.index
        mask = pd.Series(True, index=idx)
        if start is not None:
            mask &= idx >= pd.Timestamp(start)
        if end is not None:
            mask &= idx <= pd.Timestamp(end)
        sub = self.close.index[mask]
        return Panel(
            open=self.open.loc[sub],
            high=self.high.loc[sub],
            low=self.low.loc[sub],
            close=self.close.loc[sub],
            volume=self.volume.loc[sub],
            amount=self.amount.loc[sub],
            meta=self.meta,
            adj=self.adj.loc[sub] if not self.adj.empty else self.adj,
        )

    def last_date(self) -> pd.Timestamp:
        return self.close.index[-1]

    def with_adjust(self) -> "Panel":
        """计算前复权因子并返回新 Panel（幂等）。"""
        if self.adj is not None and not self.adj.empty:
            return self
        return Panel(
            open=self.open, high=self.high, low=self.low, close=self.close,
            volume=self.volume, amount=self.amount, meta=self.meta,
            adj=compute_adj_factor(self),
        )


def compute_adj_factor(panel: "Panel") -> pd.DataFrame:
    """构造前复权因子。

    除权日 P_t 会跳空下跌 k（如 10 送 10 则 k=0.5），但经济收益为 0。
    令复权因子 f_t 满足 A_t = P_t·f_t 连续，则
        f_t = f_{t-1} · (1+r_t) / (P_t/P_{t-1})
    即 f = Π(1+清洗收益) / Π(1+原始收益)。最后归一化到末日 f=1（前复权）。
    """
    close = panel.close.astype("float64")
    ret = close.pct_change()
    names = panel.meta["name"] if "name" in getattr(panel.meta, "columns", []) else pd.Series("", index=panel.codes)
    lim = np.array([limit_pct(c, str(names.get(c, "") or "")) for c in panel.codes])[None, :]
    jump = ret.lt(-lim * 1.2) | ret.gt(lim * 1.2 + 0.15)
    ret_clean = ret.mask(jump, 0.0).fillna(0.0)
    raw_idx = (1 + ret.fillna(0.0)).cumprod()
    clean_idx = (1 + ret_clean).cumprod()
    adj = clean_idx / raw_idx.replace(0, np.nan)
    adj = adj / adj.iloc[-1]
    return adj.fillna(1.0).astype("float64")


# --------------------------------------------------------------------------- #
# 通达信存储
# --------------------------------------------------------------------------- #
class TdxStore:
    """通达信安装目录访问器。"""

    def __init__(self, root: str):
        self.root = root
        self.vipdoc = os.path.join(root, "vipdoc")
        self.blocknew = os.path.join(root, "T0002", "blocknew")
        if not os.path.isdir(self.vipdoc):
            raise FileNotFoundError(f"未找到通达信行情目录：{self.vipdoc}")

    # ---------------- 行情 ---------------- #
    def day_files(self, markets: Sequence[str] = ("sh", "sz")) -> List[Tuple[str, str, str]]:
        """返回 [(code, market, path)]。"""
        out: List[Tuple[str, str, str]] = []
        for mk in markets:
            d = os.path.join(self.vipdoc, mk, "lday")
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if not fn.endswith(".day"):
                    continue
                stem = fn[:-4]  # e.g. sh600000
                code = stem[2:]
                if len(code) != 6 or not code.isdigit():
                    continue
                out.append((code, mk, os.path.join(d, fn)))
        return out

    @staticmethod
    def read_day_file(path: str, max_bars: int = 0) -> pd.DataFrame:
        """读取单个 .day 文件；max_bars>0 时只读末尾 max_bars 根。"""
        size = os.path.getsize(path)
        n = size // REC_SIZE
        if n == 0:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])
        skip = max(0, n - max_bars) if max_bars else 0
        with open(path, "rb") as f:
            if skip:
                f.seek(skip * REC_SIZE)
            buf = f.read()
        arr = np.frombuffer(buf, dtype=REC_DTYPE)
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(arr["date"].astype("U8"), format="%Y%m%d", errors="coerce"),
                "open": arr["open"].astype("f8") / 100.0,
                "high": arr["high"].astype("f8") / 100.0,
                "low": arr["low"].astype("f8") / 100.0,
                "close": arr["close"].astype("f8") / 100.0,
                "amount": arr["amount"].astype("f8"),
                "volume": arr["volume"].astype("f8"),
            }
        )
        return df.dropna(subset=["date"]).reset_index(drop=True)

    def read_index(self, index_code: str = "000001", market: str = "sh", max_bars: int = 0) -> pd.DataFrame:
        p = os.path.join(self.vipdoc, market, "lday", f"{market}{index_code}.day")
        if not os.path.exists(p):
            return pd.DataFrame()
        return self.read_day_file(p, max_bars)

    @staticmethod
    def market_of(code: str) -> str:
        """按代码前缀判定归属交易所，避免 sh000001(指数) 与 sz000001(平安银行) 撞车。"""
        if code.startswith(("6", "9")):
            return "sh"
        if code.startswith(("4", "8", "920")):
            return "bj"
        return "sz"

    def stock_files(
        self, markets: Sequence[str] = ("sh", "sz"), codes: Optional[Iterable[str]] = None
    ) -> List[Tuple[str, str, str]]:
        """按前缀定位 A 股个股 .day（不含指数、基金、债券）。

        adata 缺失时回退为「扫描 lday 目录 + 前缀白名单」，保证零外部依赖也能建池。
        """
        meta = load_code_meta()
        if len(meta):
            universe = set(meta["code"])
        else:
            universe = set()
            for mk in markets:
                d = os.path.join(self.vipdoc, mk, "lday")
                if not os.path.isdir(d):
                    continue
                for fn in os.listdir(d):
                    if fn.endswith(".day") and len(fn) == 11 and fn[2:].isdigit():
                        code = fn[2:]
                        if code.startswith(_STOCK_PREFIX) and self.market_of(code) == mk:
                            universe.add(code)
        if codes is not None:
            universe &= {str(c).zfill(6) for c in codes}
        out = []
        for code in sorted(universe):
            mk = self.market_of(code)
            if mk not in markets:
                continue
            path = os.path.join(self.vipdoc, mk, "lday", f"{mk}{code}.day")
            if os.path.exists(path) and os.path.getsize(path) >= REC_SIZE * 60:
                out.append((code, mk, path))
        return out

    def load_panel(
        self,
        max_bars: int = 700,
        markets: Sequence[str] = ("sh", "sz"),
        codes: Optional[Iterable[str]] = None,
        progress: bool = False,
        workers: int = 8,
    ) -> Panel:
        """构建全市场日线宽表。5000+ 只股票约 8~20s（多线程读盘）。"""
        files = self.stock_files(markets, codes)

        cal_df = self.read_index("000001", "sh", max_bars + 5)
        if cal_df.empty:
            raise RuntimeError("无法从上证指数(000001)构建交易日历，请检查 vipdoc。")
        cal = pd.DatetimeIndex(cal_df["date"].values)
        cal_pos = pd.Series(np.arange(len(cal)), index=cal)

        n_d, n_c = len(cal), len(files)
        buf = {k: np.full((n_d, n_c), np.nan, dtype="float32") for k in
               ("open", "high", "low", "close", "volume", "amount")}

        def _load(item):
            j, (code, mk, path) = item
            try:
                return j, self.read_day_file(path, max_bars)
            except Exception:
                return j, None

        from concurrent.futures import ThreadPoolExecutor

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for j, df in ex.map(_load, enumerate(files), chunksize=64):
                done += 1
                if progress and done % 1000 == 0:
                    print(f"  ... {done}/{n_c}", flush=True)
                if df is None or df.empty:
                    continue
                idx = cal_pos.reindex(df["date"]).values
                m = ~np.isnan(idx)
                if not m.any():
                    continue
                ii = idx[m].astype(int)
                for k in buf:
                    buf[k][ii, j] = df[k].values[m].astype("float32")

        cols = [f[0] for f in files]
        frames = {k: pd.DataFrame(v, index=cal, columns=cols) for k, v in buf.items()}
        close = frames["close"]
        alive = close.notna().sum() >= 60
        frames = {k: v.loc[:, alive] for k, v in frames.items()}

        meta = load_code_meta().set_index("code")
        meta = meta.reindex(frames["close"].columns)
        return Panel(meta=meta, **frames).with_adjust()

    # ---------------- 自定义板块 .blk ---------------- #
    # 说明：blocknew.cfg 为 120 字节定长记录：
    #   [0:50]  板块名（GBK）
    #   [50:100] 板块代码（ASCII，即 .blk 文件名）
    #   [100:120] 保留/属性
    # 因此「首板」对应的文件是 SB.blk，而不是「首板.blk」。
    def block_map(self) -> List[Tuple[str, str]]:
        """返回 [(板块名, 板块代码)]。"""
        p = os.path.join(self.blocknew, "blocknew.cfg")
        if not os.path.exists(p):
            return []
        raw = open(p, "rb").read()
        out = []
        for off in range(0, len(raw) - 119, 120):
            rec = raw[off:off + 120]
            name = rec[:50].split(b"\x00")[0].decode("gbk", errors="ignore").strip()
            code = rec[50:100].split(b"\x00")[0].decode("ascii", errors="ignore").strip()
            if name and code and code.isalnum():
                out.append((name, code))
        return out

    def registered_blocks(self) -> List[str]:
        """已注册板块名（只读解析，永不改写 cfg）。"""
        return [n for n, _ in self.block_map()]

    def resolve_block(self, name: str) -> Optional[str]:
        """板块名 → .blk 文件名（代码）。支持直接传代码。"""
        pairs = self.block_map()
        for n, c in pairs:
            if n == name:
                return c
        for n, c in pairs:
            if c.lower() == str(name).lower():
                return c
        return None

    def block_path(self, name: str, allow_create: bool = False) -> str:
        code = self.resolve_block(name)
        if code is None:
            if not allow_create:
                raise PermissionError(
                    f"板块「{name}」未在通达信中注册。\n"
                    f"请先在 通达信 → 板块设置 → 自定义板块 新建空板块「{name}」，再重跑本命令；\n"
                    f"（通达信只识别 blocknew.cfg 中登记过的板块，单纯的 .blk 文件不会显示）"
                )
            code = name
        return os.path.join(self.blocknew, f"{code}.blk")

    def list_blocks(self) -> List[str]:
        """返回自定义板块名（未登记的 .blk 以文件名显示）。"""
        names = {}
        for n, c in self.block_map():
            names[c.lower()] = n
        if not os.path.isdir(self.blocknew):
            return []
        out = []
        for fn in sorted(os.listdir(self.blocknew)):
            if not fn.lower().endswith(".blk"):
                continue
            stem = fn[:-4]
            out.append(names.get(stem.lower(), f"[未登记] {stem}"))
        return out

    def read_block(self, name: str) -> List[str]:
        try:
            p = self.block_path(name)
        except PermissionError:
            p = self.block_path(name, allow_create=True)
        if not os.path.exists(p):
            return []
        out = []
        with open(p, "r", encoding="gbk", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if len(s) >= 7 and s[-6:].isdigit():
                    out.append(s[-6:])
                elif len(s) == 6 and s.isdigit():
                    out.append(s)
        return out

    def write_block(self, name: str, codes: Iterable[str], allow_create: bool = False,
                    overwrite: bool = False) -> str:
        """覆盖写入自定义板块（按板块名自动定位 .blk 文件名）。

        已存在且非空的板块默认拒绝覆盖，避免误删手工维护的成分股。
        """
        path = self.block_path(name, allow_create=allow_create)
        if os.path.exists(path) and os.path.getsize(path) > 0 and not overwrite:
            old = self.read_block(name)
            raise FileExistsError(
                f"板块「{name}」已有 {len(old)} 只成分股，为防误覆盖已中止。\n"
                f"确认要替换请加 --overwrite；建议先新建一个专用空板块，如「ATQ_REVERSAL」。"
            )
        lines = []
        for c in codes:
            c = str(c).zfill(6)
            if not c.isdigit() or len(c) != 6:
                continue
            lines.append(("1" if c.startswith(("6", "9")) else "0") + c)
        os.makedirs(self.blocknew, exist_ok=True)
        with open(path, "w", encoding="gbk", newline="\r\n") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        return path

    def index_timing(self, code: str = "000001", market: str = "sh", ma: int = 20,
                     max_bars: int = 700, use_ma60: bool = False) -> pd.Series:
        """指数择时序列：收盘在均线上方返回 1，否则 0（用于空仓/持仓开关）。"""
        df = self.read_index(code, market, max_bars)
        if df.empty:
            return pd.Series(dtype="float64")
        s = df.set_index("date")["close"].astype(float)
        ma_s = s.rolling(ma).mean()
        mask = (s > ma_s).astype(float)
        if use_ma60:
            mask = mask * (s > s.rolling(60).mean()).astype(float)
        mask.index = pd.DatetimeIndex(mask.index)
        return mask

    def all_stock_codes(self) -> List[str]:
        return [c for c, mk, _ in self.day_files(("sh", "sz"))]


# --------------------------------------------------------------------------- #
# 缓存
# --------------------------------------------------------------------------- #
def _dump_frame(df: pd.DataFrame, base: str) -> str:
    """优先 parquet（体积小），无 pyarrow 时退化为 pickle。"""
    try:
        df.to_parquet(base + ".parquet")
        return os.path.basename(base + ".parquet")
    except Exception:
        df.to_pickle(base + ".pkl")
        return os.path.basename(base + ".pkl")


def _read_frame(d: str, name: str) -> Optional[pd.DataFrame]:
    """按 manifest 记录的文件名读取；兼容旧版「基名 + 扩展名」两种写法。"""
    if not name:
        return None
    for cand in (name, name + ".parquet", name + ".pkl"):
        p = os.path.join(d, cand)
        if os.path.exists(p):
            return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_pickle(p)
    return None


def save_panel(panel: Panel, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = ["open", "high", "low", "close", "volume", "amount"]
    if panel.adj is not None and not panel.adj.empty:
        keys.append("adj")
    base = os.path.basename(path)
    manifest = {}
    for k in keys:
        manifest[k] = _dump_frame(getattr(panel, k), f"{path}.{k}")
    meta = panel.meta.rename_axis("code").reset_index()
    manifest["meta"] = _dump_frame(meta, f"{path}.meta")
    manifest["_base"] = base
    with open(f"{path}.manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False)


def load_panel(path: str) -> Optional[Panel]:
    d = os.path.dirname(path) or "."
    base = os.path.basename(path)
    mf = f"{path}.manifest.json"
    if os.path.exists(mf):
        with open(mf, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {k: f"{base}.{k}.parquet" for k in
                    ("open", "high", "low", "close", "volume", "amount", "adj", "meta")}
    frames = {}
    for k in ("open", "high", "low", "close", "volume", "amount"):
        df = _read_frame(d, manifest.get(k, ""))
        if df is None:
            return None
        frames[k] = df
    adj = _read_frame(d, manifest.get("adj", "")) if manifest.get("adj") else None
    frames["adj"] = adj if adj is not None else pd.DataFrame()
    meta = _read_frame(d, manifest.get("meta", ""))
    if meta is not None and len(meta):
        key = "code" if "code" in meta.columns else meta.columns[0]
        meta = meta.rename(columns={key: "code"}).set_index("code")
    else:
        meta = pd.DataFrame()
    return Panel(meta=meta, **frames).with_adjust()


if __name__ == "__main__":
    import time

    st = TdxStore(r"d:/new_tdx")
    t0 = time.time()
    pn = st.load_panel(max_bars=120, progress=True)
    print(f"panel {pn.close.shape} in {time.time()-t0:.1f}s  last={pn.last_date().date()}")
    print(pn.close.iloc[-1].dropna().head())

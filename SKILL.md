---
name: adata-tdx-quant
slug: adata-tdx-quant
displayName: A 股通达信量化选股
display_name: "A 股通达信量化选股"
display_name_en: "A-Share TDX Quant Screener"
summary: "用通达信本地日线 + adata 构建 A 股量化选股模型：解析 vipdoc/*.day 建全市场宽表、算六维度因子、按 Rank IC 校准因子方向与权重、不重叠期次回测，输出 HTML 报告与通达信自定义板块。"
author: "莫扎特.AI"
icon: "assets/icon.png"
description: "用通达信本地日线 + adata 构建 A 股量化选股模型：解析 vipdoc/*.day 建全市场宽表、算六维度因子、按 Rank IC 校准因子方向与权重、不重叠期次回测，输出 HTML 报告与通达信自定义板块。适用于「A股选股」「通达信量化模型」「因子回测」「IC 校准」「选股结果写进板块」等场景。触发词：A股量化、通达信选股、选股模型、量化回测、因子IC、写入板块、低吸选股、涨停因子失效"
description_zh: "用通达信本地日线 + adata 构建 A 股量化选股模型：解析 vipdoc/*.day 建全市场宽表、算六维度因子、按 Rank IC 校准因子方向与权重、不重叠期次回测，输出 HTML 报告与通达信自定义板块。适用于「A股选股」「通达信量化模型」「因子回测」「IC 校准」「选股结果写进板块」等场景。触发词：A股量化、通达信选股、选股模型、量化回测、因子IC、写入板块、低吸选股、涨停因子失效"
description_en: "Build an A-share quantitative stock selection pipeline from local Tongdaxin (TDX) daily data plus adata: parse vipdoc/*.day into a full-market panel, compute six dimensions of factors, calibrate factor direction and weights by Rank IC, run non-overlapping backtests, and deliver an HTML report plus TDX custom blocks. Use for A-share screening, TDX quant models, factor backtesting, IC calibration, writing picks into TDX blocks, oversold dip buying, and limit-up factor decay analysis."
trigger_phrases:
  - "A股量化"
  - "通达信选股"
  - "选股模型"
  - "量化回测"
  - "因子IC"
  - "IC校准"
  - "写入板块"
  - "低吸选股"
version: 1.0.1
agent_created: true
---

# A 股通达信量化选股

> 作者：**莫扎特.AI** ｜ 引擎：AData-TDX-Quant ｜ 数据：通达信本地 lday + adata

## 这个 Skill 做什么

把两件事接起来：**通达信本地行情**（离线、全市场、可回测）＋ **adata 外部维度**（前复权校验、资金流、龙虎榜、财务），
产出一条从因子计算到落地板块的完整链路。

关键立场：**因子方向由数据决定，不由直觉决定**。
先测 IC，再定权重；顺向动量在某些市场状态下是负 alpha，必须让回测说话。

## 前置条件（先确认，不要跳过）

1. 通达信已安装，且**下载过盘后日线数据**（`<tdx>/vipdoc/sh|sz/lday/*.day`）
2. Python 3.10+，`pandas` `numpy` 必需；`pyarrow` 可选（有则 parquet 缓存，无则自动降级 pickle）
3. `adata` 可选（缺失时无法做复权校验与资金流增强，但选股回测仍可运行）

先跑自检，再干别的：

```bash
python <skill>/scripts/check_env.py --root d:/new_tdx
```

自检会报出：依赖缺失、日线文件数量、已注册板块数、指数最新交易日。**FAIL 项未清零前不要往下走**。

## 十分钟上手

在用户自己的工作目录执行（产物落在当前目录，不污染 Skill 安装目录）：

```bash
# 1. 建库（5093 只 × 500 日，首次约 20~60s，之后走缓存）
python <skill>/scripts/atq.py update --root d:/new_tdx

# 2. 今日选股（默认 reversal 模型，护栏开启）
python <skill>/scripts/atq.py screen --guard --top 30

# 3. 全流程：选股 + 回测 + HTML 报告
python <skill>/scripts/atq.py run --guard --top 50 --hold 20

# 4. 风格切换后重校准因子方向
python <skill>/scripts/atq.py calibrate --forward 20
```

`ATQ_HOME=<目录>` 可把缓存与产物固定到指定目录，默认用当前工作目录。

## 命令表

| 命令 | 作用 | 关键参数 |
|---|---|---|
| `update` | 重建行情宽表缓存 | `--bars 500` `--refresh` |
| `calibrate` | 训练窗口 IC → 因子方向与权重 | `--forward` `--train-start/--train-end` |
| `screen` | 今日选股，可写板块 | `--top` `--guard` `--block` |
| `backtest` | 区间回测 | `--start` `--end` `--cost` `--timing` |
| `run` | 选股+回测+报告 | `--enrich`（adata 资金流/财务） |
| `verify` | TDX 复权 vs adata 前复权校验 | `--verify-n` |
| `blocks` | 列出已注册板块与成分数 | `--limit` |

## 四条硬规则（违反则结果必错）

1. **复权**：`lday` 是不复权价，除权日会出现「不可能的跌幅」。必须走 `Panel.with_adjust()`，
   用 `adj = Π(1+清洗收益) / Π(1+原始收益)` 还原连续价格。直接把不复权价喂给动量因子，回测会出现虚假 -50% 单笔亏损。
2. **板块文件名是代码不是中文名**：`blocknew.cfg` 每条 120 字节 = 名称(GBK 50B) + 代码(ASCII 50B) + 属性(20B)。
   「首板」对应的文件是 `SB.blk`。写板块时传中文名，由 `resolve_block()` 映射；直接写「首板.blk」通达信不认。
3. **护栏必须写进可交易掩码**（`build_mask`），选股与回测共用。只在回测里过滤，实盘榜单会漏出波动率 137% 的极端股。
4. **回测期次不重叠**。把逐日重叠持仓当连续期连乘，回撤会虚高到 -95%。

## 模型口径（必须如实告诉用户）

默认 `reversal`：IC 校准后的**反转 + 低波 + 缩量 + 止跌**，持有 20 日、50 只等权、双边成本 0.15%。

| 指标 | 全样本 2024-11~2026-12 | 样本外 2026-05~12 |
|---|---|---|
| 年化 | +8.65% | -20.9%（基准 -22.3%） |
| 最大回撤 | -14.2% | -8.2% |
| 单笔胜率 | 46.8% | 34.9% |
| 盈亏比 | 1.29 | 0.72 |
| 超额 | +6.3% | +10.1% |

两条必须同时说清楚的事：

- **胜率只有 ~47%，不是 65-70%**。它的钱来自盈亏比 1.29，不是高胜率。任何"高胜率"话术都是骗人。
- **`--model momentum`（追涨/打板先验）在本样本是 -62.5% 年化**。用户坚持要跑，先给结论再问是否继续，不要默认。

榜单特征是 `ret20` 在 -20%~-37%、`maxdd60` 在 -30%~-65%，即**系统在买超跌股**。
提示用户：单票 ≤2%、分 2~3 批建仓、跌破买入价 -8% 无条件止损。

## 交付物落点

```
<ATQ_HOME>/.atq/data/panel_500.*          行情缓存（80MB 级，勿提交）
<ATQ_HOME>/out/picks_<model>_<date>.csv   选股清单
<ATQ_HOME>/out/trades_<model>.csv         逐笔交易
<ATQ_HOME>/out/report_<model>_<date>.html HTML 报告
<ATQ_HOME>/config/weights_<model>.json    IC 校准产物
<tdx>/T0002/blocknew/<代码>.blk           通达信板块
```

## 扩展：接入用户自有因子

通达信封单比、首板时间、连板率等 L2 数据，做成 `code,date,value` CSV 后：

```python
wide = df.pivot(index="date", columns="code", values="value")
res = score_panel(panel, preset="swing", extra_factors={"封单比": wide},
                  extra_weights={"封单比": 1.0}, extra_dim_weight=0.25)
```

自动横截面标准化，并入「自定义」维度。

## 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `未找到 vipdoc` | 路径不对或未装通达信 | `--root` 指定，或设 `TDX_ROOT` |
| 板块写成功但通达信看不到 | 板块未在 `blocknew.cfg` 注册 | 先在通达信建同名空板块；或 `--allow-create` 后手工导入 |
| `板块已有 N 只成分股` | 防误覆盖保护 | 确认后加 `--overwrite`，建议改用新建专用板块 |
| 选股全是最弱的股票 | 校准权重为负（反转模型） | 正常现象，见「模型口径」 |
| 回撤 -90% 级 | 用了重叠期次或未复权 | 检查 `backtest.py` 版本与 `adj` 是否加载 |
| 反复重建缓存 | manifest 缺失 | 删 `.atq/data` 后 `update --refresh` |

## 参考文档

- `references/tdx_formats.md` — lday / .blk / blocknew.cfg 二进制格式（含字节布局，改代码前必读）
- `references/factor_notes.md` — 24 个因子定义、维度权重、IC 实测值
- `references/empirical_2026.md` — 回测实验记录、参数扫描、样本外表现与已知局限
- `assets/ATQ_公式集.txt` — 通达信条件选股/副图公式（板块法 + 内置复现法）

## 边界

- 本 Skill 输出研究结论，**不构成投资建议**；换市场状态必须重跑 `calibrate`。
- 不修改 `blocknew.cfg`，不覆盖用户已维护的板块成分股（除非显式 `--overwrite`）。
- 股票池来自当前在市代码表，存在幸存者偏差；未做行业中性化。

---

**A 股通达信量化选股** ｜ 作者 **莫扎特.AI** ｜ v1.0.1

行情口径、回测结论与已知局限见 `references/empirical_2026.md`。
二次分发或引用本 Skill 的结论，请保留署名与"不构成投资建议"的声明。

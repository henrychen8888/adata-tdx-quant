# -*- coding: utf-8 -*-
"""AData-TDX-Quant (atq)

把 adata 的数据能力 + 通达信本地行情，组装成一套可回测、可直接落到通达信板块的
A 股量化选股流水线。

三层架构：
  1. 数据层  atq.tdx (离线全市场日线) / atq.feed (adata 增量维度)
  2. 因子层  atq.factors (向量化宽表因子)
  3. 模型层  atq.model (预设权重打分) / atq.backtest (事件驱动回测)
  4. 交付层  atq.report (HTML) / atq.tdx (自定义板块 .blk)
"""

__version__ = "1.0.0"
__all__ = ["tdx", "feed", "factors", "model", "backtest", "report"]

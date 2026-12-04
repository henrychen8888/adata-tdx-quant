# -*- coding: utf-8 -*-
"""统一入口：任意目录下执行
    python <skill>/scripts/atq.py run --guard
产物落在当前工作目录（或 ATQ_HOME 指定的目录）。
"""
import os
import sys

# atq 包位于 Skill 根目录下的 atq/，此处把根目录加入模块搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atq.cli import main  # noqa: E402

if __name__ == "__main__":
    main()

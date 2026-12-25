"""日志模块。

生产环境建议输出结构化日志（JSON）便于 ELK 采集，
这里为了可读性采用统一的文本格式，并保留切换 JSON 的扩展点。
"""

import logging
import sys

from app.core.config import get_settings

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging() -> None:
    """初始化全局日志。应在应用入口（main.py）最先调用。"""
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format=_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,  # 覆盖 uvicorn 默认配置，保证格式统一
    )


def get_logger(name: str) -> logging.Logger:
    """各模块统一通过此函数获取 logger，name 传 __name__。"""
    return logging.getLogger(name)

"""文档加载器。

职责单一：把 knowledge 目录下的文档读成统一的 Document 结构。
当前支持 .md / .txt；生产环境可扩展 PDF、Word、网页爬虫等
（实现 BaseLoader 接口即可，不影响下游）。
"""

from dataclasses import dataclass, field
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_SUFFIXES = {".md", ".txt"}


@dataclass
class Document:
    """统一文档结构：内容 + 元数据（来源、标题等，供检索引用溯源）。"""

    content: str
    metadata: dict = field(default_factory=dict)


def load_documents(knowledge_dir: str) -> list[Document]:
    """递归加载知识库目录下所有支持的文档。"""
    root = Path(knowledge_dir)
    if not root.exists():
        logger.warning("知识库目录不存在: %s", knowledge_dir)
        return []

    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        docs.append(
            Document(
                content=content,
                metadata={"source": path.name, "path": str(path)},
            )
        )
    logger.info("加载知识文档 %d 篇（目录: %s）", len(docs), knowledge_dir)
    return docs

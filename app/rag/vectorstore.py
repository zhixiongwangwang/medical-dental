"""轻量向量库（自研，接口对齐主流向量数据库）。

为什么自研而不是直接上 FAISS/Milvus：
1. 面试场景：能讲清向量检索本质（余弦相似度 + Top-K）比调库更加分；
2. 生产场景：诊所知识库量级（几百~几千 chunk）用 numpy 暴力检索
   已是毫秒级，引入重型组件反而是过度设计；
3. 接口隔离：BaseVectorStore 抽象保证未来可平滑替换为
   FAISS / Milvus / PGVector，上层无感知。

持久化：JSON 文件（chunk 数量级小，足够；量大后换 DB）。
"""

import json
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.core.logging import get_logger
from app.rag.loader import Document

logger = get_logger(__name__)


@dataclass
class SearchResult:
    """单条检索结果：内容、元数据、相似度得分（0~1，越大越相似）。"""

    content: str
    metadata: dict
    score: float


class BaseVectorStore(ABC):
    """向量库统一接口。替换实现（FAISS/Milvus）时保持这两个方法签名即可。"""

    @abstractmethod
    def add(self, docs: list[Document], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(
        self, query_vector: np.ndarray, top_k: int = 4
    ) -> list[SearchResult]: ...


class InMemoryVectorStore(BaseVectorStore):
    """基于 numpy 的余弦相似度向量库，支持 JSON 持久化。"""

    def __init__(self, persist_path: str | None = None):
        self._docs: list[Document] = []
        self._vectors: np.ndarray | None = None
        self._persist_path = persist_path

    # ---------------- 写入 ----------------
    def add(self, docs: list[Document], vectors: np.ndarray) -> None:
        """写入 chunk 及其向量（向量需已 L2 归一化，检索时直接点积）。"""
        if len(docs) != len(vectors):
            raise ValueError("文档数与向量数不一致")
        self._docs.extend(docs)
        self._vectors = (
            vectors if self._vectors is None else np.vstack([self._vectors, vectors])
        )
        logger.info("向量库写入 %d 条，当前总量 %d 条", len(docs), len(self._docs))

    # ---------------- 检索 ----------------
    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        """余弦相似度 Top-K 检索（暴力扫描，万级 chunk 内性能足够）。"""
        if self._vectors is None or len(self._docs) == 0:
            return []
        # 向量均已归一化 => 点积即余弦相似度
        scores = self._vectors @ query_vector
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(
                content=self._docs[i].content,
                metadata=self._docs[i].metadata,
                score=float(scores[i]),
            )
            for i in top_idx
        ]

    # ---------------- 持久化 ----------------
    def ranked_indices(self, vector):
        scores = self._vectors @ vector
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")]

    def save(self, fingerprint=""):
        if not self._persist_path:
            return
        path = Path(self._persist_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fingerprint": fingerprint,
            "docs": [asdict(d) for d in self._docs],
            "vectors": self._vectors.tolist(),
        }
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def load(self, fingerprint=""):
        if not self._persist_path:
            return False
        try:
            payload = json.loads(Path(self._persist_path).read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("fingerprint") != fingerprint
            ):
                return False
            docs = [Document(**d) for d in payload["docs"]]
            vectors = np.asarray(payload["vectors"], dtype=np.float32)
            if (
                vectors.ndim != 2
                or len(docs) != len(vectors)
                or not np.isfinite(vectors).all()
            ):
                return False
            self._docs, self._vectors = docs, vectors
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def all_docs(self) -> list[Document]:
        """返回全部 chunk 文档（供检索器统计词频等用途）。"""
        return list(self._docs)

    def __len__(self) -> int:
        return len(self._docs)

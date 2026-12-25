"""Embedding 工厂 —— 向量化模型同样支持动态替换。

与 LLM 工厂同一设计模式：统一接口 + 注册表。
- openai: 调用 OpenAI 兼容 Embedding API（也兼容 bge/m3e 等私有化部署）
- hash:   本地字符 n-gram 哈希向量，零外部依赖的兜底实现，
          效果有限但足以跑通流程、支撑单元测试。
"""

from abc import ABC, abstractmethod

import numpy as np

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class BaseEmbeddings(ABC):
    """Embedding 统一接口：文本列表 -> 向量矩阵 (n, dim)。"""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray: ...

    @property
    @abstractmethod
    def dim(self) -> int: ...

    def set_idf(self, idf_table: dict[str, float]) -> None:
        """可选钩子：注入语料 IDF 权重（仅本地哈希实现使用，语义模型忽略）。"""


class OpenAIEmbeddings(BaseEmbeddings):
    """OpenAI 兼容协议的 Embedding 实现。"""

    def __init__(self, api_key: str, base_url: str, model: str):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url or None)
        self._model = model
        self._dim: int | None = None

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        vectors = np.array([d.embedding for d in resp.data], dtype=np.float32)
        self._dim = vectors.shape[1]
        return vectors / np.maximum(
            np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
        )

    @property
    def dim(self) -> int:
        if self._dim is None:
            # 首次调用前维度未知，用一次探测请求确定
            self.embed(["dimension probe"])
        return self._dim  # type: ignore[return-value]


class HashEmbeddings(BaseEmbeddings):
    """本地哈希 Embedding（兜底实现）。

    原理：TF-IDF 加权的字符 bi-gram 哈希向量 ——
    把文本的字符 bi-gram 映射到固定维度桶，按「词频 × IDF」加权，
    再做 L2 归一化。IDF 表由检索器在构建索引时从语料统计注入，
    保证「拔牙」「根管」等罕见术语在向量中占主导，
    「什么」「注意」等高频泛词被压制。
    生产环境请切换为 openai / bge-large-zh 等语义向量模型。

    注意：必须使用确定性哈希（MD5）。Python 内置 hash() 对字符串
    按进程随机加盐（PYTHONHASHSEED），会导致持久化的向量索引
    在重启后与新计算的查询向量对不上 —— 这是一个真实的工程坑。
    """

    def __init__(self, dim: int = 1024):
        self._dim = dim
        self._idf_table: dict[str, float] = {}  # {ngram: idf}，空表时退化为纯词频

    def set_idf(self, idf_table: dict[str, float]) -> None:
        """注入语料级 IDF 权重表（由检索器在索引构建/加载后调用）。"""
        self._idf_table = idf_table

    @staticmethod
    def _stable_hash(text: str) -> int:
        """确定性哈希：同一文本在任何进程、任何时间都得到同一整数。"""
        import hashlib

        return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:8], "big")

    def embed(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            # 字符 n-gram：bi-gram 保证召回，tri-gram 保证术语精准度，
            # 对中文检索效果优于词级别（无需分词）
            grams = [text[j : j + 2] for j in range(max(len(text) - 1, 1))]
            grams += [text[j : j + 3] for j in range(max(len(text) - 2, 1))]
            for g in grams:
                # TF × IDF：未注入 IDF 表时权重默认为 1（纯词频）
                mat[i, self._stable_hash(g) % self._dim] += self._idf_table.get(g, 1.0)
            # L2 归一化，便于余弦相似度直接点积计算
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat

    @property
    def dim(self) -> int:
        return self._dim


def create_embeddings(settings: Settings | None = None) -> BaseEmbeddings:
    """Embedding 工厂入口。"""
    settings = settings or get_settings()
    provider = settings.embedding_provider.lower()
    if provider == "openai":
        logger.info(
            "初始化 Embedding: openai 兼容 API, model=%s", settings.embedding_model
        )
        return OpenAIEmbeddings(
            api_key=settings.embedding_api_key or settings.llm_api_key,
            base_url=settings.embedding_base_url or settings.llm_base_url,
            model=settings.embedding_model,
        )
    if provider == "hash":
        logger.info("初始化 Embedding: 本地哈希向量, dim=%d", settings.embedding_dim)
        return HashEmbeddings(dim=settings.embedding_dim)
    raise ValueError(f"不支持的 Embedding provider: {provider}（可选: openai / hash）")

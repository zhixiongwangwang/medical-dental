"""小语料检索：按标题切分，双路召回，RRF 融合与独立证据过滤。"""

import hashlib
import json
import math
import re
import threading
from collections import Counter
from functools import lru_cache
from typing import Literal

from app.core.config import Settings, get_settings
from app.rag.embeddings import create_embeddings
from app.rag.loader import Document, load_documents
from app.rag.splitter import split_documents
from app.rag.vectorstore import InMemoryVectorStore, SearchResult


def grams(text):
    return [text[i : i + n] for n in (2, 3) for i in range(len(text) - n + 1)]


def sections(docs):
    parts = []
    for doc in docs:
        blocks = re.split(r"(?m)^##\s+", doc.content)
        for block in blocks if len(blocks) == 1 else blocks[1:]:
            heading = block.splitlines()[0].strip("# ")
            topic = doc.metadata["source"].rsplit(".", 1)[0]
            parts.append(
                Document(
                    topic + " / " + block.strip(),
                    {"source": doc.metadata["source"], "heading": heading},
                )
            )
        if len(blocks) > 1 and len(blocks[0].strip().splitlines()) > 1:
            parts.append(
                Document(
                    blocks[0], {"source": doc.metadata["source"], "heading": "引言"}
                )
            )
    return split_documents(parts)


class BM25:
    def __init__(self, docs):
        self.tf = [Counter(grams(doc.content)) for doc in docs]
        df = Counter(term for freq in self.tf for term in freq)
        self.idf = {
            t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }
        self.lengths = [sum(f.values()) for f in self.tf]
        self.avg = max(1, sum(self.lengths) / max(1, len(docs)))

    def rank(self, query):
        terms = set(grams(query)) & self.idf.keys()
        scores = {}
        for i, f in enumerate(self.tf):
            norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg)
            score = sum(self.idf[t] * f[t] * 2.2 / (f[t] + norm) for t in terms)
            if score > 0:
                scores[i] = score
        return sorted(scores, key=scores.get, reverse=True)


# 保留未在语料中出现的内容词，避免只因主题重合就通过。
FILLER = re.compile(
    r"请问|我想知道|告诉我|可以|能不能|是否|应该|怎么|什么|如何|需要|多久|一次|建议|多少|有何|哪些|[喝吃能吗呢了的在是要会有后？?，。、\s]"
)


def coverage(query, content):
    # 价格、报销等强事实需要独立证据，不因治疗项目同名而返回科普片段。
    if re.search("多少钱|费用|价格|收费", query) and not re.search(
        r"元|价格|费用|收费", content
    ):
        return 0.0
    if re.search("报销|医保", query) and not re.search("报销|医保", content):
        return 0.0
    parts = [p for p in FILLER.split(query) if len(p) >= 2]
    terms = {p[i : i + 2] for p in parts for i in range(len(p) - 1)}
    return sum(t in content for t in terms) / max(1, len(terms))


class KnowledgeRetriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.lock = threading.RLock()
        self.snapshot = None

    def build_index(self, rebuild=False):
        with self.lock:
            if self.snapshot and not rebuild:
                return
            cfg = self.settings
            docs = sections(load_documents(cfg.knowledge_dir))
            version = [
                "section-v2",
                cfg.embedding_provider,
                cfg.embedding_model,
                cfg.embedding_dim,
                cfg.embedding_base_url,
                [(doc.metadata, doc.content) for doc in docs],
            ]
            digest = hashlib.sha256(
                json.dumps(version, sort_keys=True).encode()
            ).hexdigest()
            store = InMemoryVectorStore(cfg.vector_store_path)
            sparse = BM25(docs)
            emb = create_embeddings(cfg)
            emb.set_idf(sparse.idf)
            if docs and (rebuild or not store.load(digest)):
                store.add(docs, emb.embed([doc.content for doc in docs]))
                store.save(digest)
            self.snapshot = (store, sparse, emb)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.1,
        *,
        mode: Literal["dense", "bm25", "rrf"] = "rrf",
        gate: bool = True,
        topic_check: bool = True,
    ) -> list[SearchResult]:
        self.build_index()
        store, sparse, emb = self.snapshot
        if not len(store) or top_k <= 0:
            return []
        docs = store.all_docs()
        scores = Counter()
        ranks = []
        if mode in ("dense", "rrf"):
            order = store.ranked_indices(emb.embed([query])[0])
            ranks.append([i for i, score in order if score >= score_threshold])
        if mode in ("bm25", "rrf"):
            ranks.append(sparse.rank(query))
        for rank in ranks:
            for pos, idx in enumerate(rank[: max(10, 3 * top_k)], 1):
                scores[idx] += 1 / (60 + pos)
        hits = []
        for idx, score in scores.most_common():
            doc = docs[idx]
            support = coverage(query, doc.content)
            # 对照用例：根管文章中出现“种植牙”，但那一节讲的是根管治疗。
            if gate and topic_check:
                topics = re.findall("洗牙|根管|种植|正畸|拔牙|矫正", query)
                if any(
                    t not in doc.metadata["source"] + doc.metadata["heading"]
                    for t in topics
                ):
                    continue
            if gate and support < 0.8:
                continue
            hits.append(
                SearchResult(doc.content, {**doc.metadata, "coverage": support}, score)
            )
            if len(hits) >= top_k:
                break
        return hits

    @staticmethod
    def format_context(results):
        return "\n\n".join(
            f"[{i}] {r.metadata['source']} · {r.metadata['heading']}\n{r.content}"
            for i, r in enumerate(results, 1)
        )


@lru_cache(maxsize=1)
def get_retriever():
    return KnowledgeRetriever()

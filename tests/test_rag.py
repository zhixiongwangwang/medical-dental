"""RAG 模块单元测试：切分、向量库、检索链路。"""

from app.rag.embeddings import HashEmbeddings
from app.rag.loader import Document
from app.rag.splitter import split_text
from app.rag.vectorstore import InMemoryVectorStore


def test_split_text_respects_chunk_size():
    """长文本切分后每个 chunk 不超过限制（含重叠窗口）。"""
    text = "这是一段测试文本。" * 200
    chunks = split_text(text, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)  # 允许重叠带来的少量超出


def test_split_text_keeps_short_text():
    assert split_text("短文本", chunk_size=100) == ["短文本"]


def test_vector_store_search():
    """向量库写入后可检索，且相关内容排在前面。"""
    emb = HashEmbeddings(dim=256)
    docs = [
        Document(content="拔牙后不要刷牙漱口，咬紧棉球止血", metadata={"source": "a"}),
        Document(content="隐形矫正的价格大约三万到五万", metadata={"source": "b"}),
    ]
    store = InMemoryVectorStore()
    store.add(docs, emb.embed([d.content for d in docs]))

    results = store.search(emb.embed(["拔牙后护理注意事项"])[0], top_k=2)
    assert len(results) == 2
    assert results[0].metadata["source"] == "a"  # 相关内容应排在首位
    assert results[0].score >= results[1].score


def test_empty_store_returns_empty():
    emb = HashEmbeddings(dim=256)
    store = InMemoryVectorStore()
    assert store.search(emb.embed(["任意问题"])[0]) == []

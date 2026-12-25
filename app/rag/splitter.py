"""文本切分器。

为什么需要切分（面试常考）：
- Embedding 模型有上下文长度限制，且长文本向量会稀释语义；
- 检索粒度越合适，命中精度越高。

实现策略：递归切分（与 LangChain RecursiveCharacterTextSplitter 同思路）——
优先按「段落」切，段落仍超长的再按「句子」切，最后兜底按字符硬切，
并保留 chunk_overlap 重叠窗口防止语义在边界处被截断。
"""

from app.rag.loader import Document


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """递归切分单段文本为多个 chunk。"""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    # 分隔符优先级：段落 > 换行 > 句末标点 > 任意字符
    separators = ["\n\n", "\n", "。", "！", "？", "；", ""]
    chunks = _recursive_split(text, separators, chunk_size, chunk_overlap)

    # 滑动窗口重叠：只在顶层应用一次（递归层级内不叠加，避免窗口膨胀）。
    # 后一个 chunk 带上前一个的尾部，防止语义在边界处被截断。
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-chunk_overlap:]
            overlapped.append(tail + chunks[i])
        chunks = overlapped

    return [c for c in chunks if c.strip()]


def _recursive_split(
    text: str, separators: list[str], chunk_size: int, chunk_overlap: int
) -> list[str]:
    sep = separators[0]
    # 用当前优先级的分隔符拆分
    pieces = text.split(sep) if sep else list(text)

    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        # 拼回分隔符（句读符属于语义的一部分）
        candidate = buffer + (sep if buffer and sep else "") + piece
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            # 单个 piece 仍超长 -> 降级用下一优先级分隔符继续切
            if len(piece) > chunk_size and len(separators) > 1:
                chunks.extend(
                    _recursive_split(piece, separators[1:], chunk_size, chunk_overlap)
                )
                buffer = ""
            else:
                buffer = piece
    if buffer:
        chunks.append(buffer)

    return chunks


def split_documents(
    docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 50
) -> list[Document]:
    """把文档列表切分为 chunk 文档列表，元数据向下传递并追加 chunk 序号。"""
    chunks: list[Document] = []
    for doc in docs:
        for i, piece in enumerate(split_text(doc.content, chunk_size, chunk_overlap)):
            chunks.append(
                Document(
                    content=piece,
                    metadata={**doc.metadata, "chunk_index": i},
                )
            )
    return chunks

"""会话记忆模块。

设计：定义 BaseMemoryStore 接口 + 内存实现。
- 内存实现满足单机部署与演示；
- 生产多实例部署时替换为 Redis 实现（接口不变，注入即可），
  这也是「可替换组件」统一设计哲学的一部分。

记忆策略：滑动窗口 —— 只保留最近 N 轮，防止上下文无限膨胀
导致 token 超限与成本失控（生产必须考虑的问题）。
"""

import threading
from abc import ABC, abstractmethod

from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_HISTORY_TURNS = 10  # 每个会话最多保留 10 轮（20 条消息）


class BaseMemoryStore(ABC):
    @abstractmethod
    def get_history(self, session_id: str) -> list[dict]: ...

    @abstractmethod
    def append(self, session_id: str, role: str, content: str) -> None: ...

    @abstractmethod
    def clear(self, session_id: str) -> None: ...


class InMemoryMemoryStore(BaseMemoryStore):
    """进程内会话记忆。dict + 锁保证多线程安全。"""

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS):
        self._store: dict[str, list[dict]] = {}
        self._lock = threading.Lock()
        self._max_messages = max_turns * 2  # 一轮 = user + assistant 两条

    def get_history(self, session_id: str) -> list[dict]:
        with self._lock:
            # 返回副本，防止调用方修改内部状态
            return list(self._store.get(session_id, []))

    def append(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            history = self._store.setdefault(session_id, [])
            history.append({"role": role, "content": content})
            # 滑动窗口裁剪：超出窗口则丢弃最旧的消息
            if len(history) > self._max_messages:
                del history[: len(history) - self._max_messages]

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._store.pop(session_id, None)


# 模块级单例
_store = InMemoryMemoryStore()


def get_memory_store() -> BaseMemoryStore:
    return _store

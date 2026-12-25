"""Agent 基类 —— 多 Agent 体系的统一抽象。

每个 Agent 三要素：
1. name        —— 身份标识，用于路由与日志追踪
2. description —— 能力描述，供 Supervisor 做路由决策参考
3. system_prompt —— 角色设定（Prompt Engineering 的核心载体）

所有 Agent 共享同一个 LLM 实例（由工厂注入），
Agent 之间的差异只体现在 Prompt、可用工具和上下文组装方式上 ——
这就是「Prompt as Config」的设计，新增 Agent 几乎零成本。
"""

from abc import ABC, abstractmethod

from app.core.llm_factory import BaseLLM, Message
from app.core.logging import get_logger

logger = get_logger(__name__)


class AgentContext:
    """一次请求的处理上下文：贯穿所有 Agent 的「病历夹」。

    各 Agent 可读写的共享数据都放这里，避免 Agent 之间直接耦合。
    """

    def __init__(self, session_id: str, message: str, history: list[Message]):
        self.session_id = session_id
        self.message = message  # 当前用户输入
        self.history = history  # 会话历史（滑动窗口）
        self.route_path: list[str] = []  # Agent 流转路径（链路追踪）
        self.data: dict = {}  # Agent 间传递数据的共享黑板


class BaseAgent(ABC):
    """所有专科 Agent 的基类。子类只需声明角色信息并实现 handle()。"""

    name: str = "base"
    description: str = ""
    system_prompt: str = ""

    def __init__(self, llm: BaseLLM):
        # 依赖注入：LLM 由外部工厂创建注入，Agent 不关心用的是哪家模型
        self._llm = llm

    @abstractmethod
    def handle(self, ctx: AgentContext) -> str:
        """处理请求并返回回复文本。子类实现具体业务逻辑。"""

    # ---------------- 通用工具方法 ----------------
    def _chat(self, ctx: AgentContext, extra_context: str = "") -> str:
        """标准对话流程：system prompt + (可选)补充上下文 + 历史 + 当前输入。

        extra_context 用于注入 RAG 检索结果、工具返回等动态信息。
        """
        system = self.system_prompt
        if extra_context:
            system += f"\n\n【参考信息】\n{extra_context}"
        messages: list[Message] = (
            [{"role": "system", "content": system}]
            + ctx.history
            + [{"role": "user", "content": ctx.message}]
        )
        logger.info("[%s] 调用 LLM，消息数=%d", self.name, len(messages))
        return self._llm.chat(messages)

    def _record_route(self, ctx: AgentContext) -> None:
        """记录流转路径，便于链路追踪与调试。"""
        ctx.route_path.append(self.name)

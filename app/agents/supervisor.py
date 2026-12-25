"""优先规则 → 预约状态 → 多意图 → 结构化模型路由 → 规则降级。"""

import threading

from app.agents.appointment import AppointmentAgent
from app.agents.base import AgentContext, BaseAgent
from app.agents.billing import BillingAgent
from app.agents.knowledge import KnowledgeAgent
from app.agents.policy import URGENT, Route, priority
from app.agents.react_agent import ReActAgent
from app.agents.reception import ReceptionAgent
from app.agents.triage import TriageAgent
from app.core.llm_factory import BaseLLM, create_llm
from app.core.logging import get_logger
from app.memory.store import get_memory_store
from app.models.schemas import ChatResponse

logger = get_logger(__name__)

_ROUTER_PROMPT = """你是一个意图路由器。根据用户消息，判断应该由哪个专员处理，只输出 JSON，例如 {"intent":"appointment"}。
可选专员：
- appointment：预约挂号、查询预约、取消预约、查号源
- triage：描述牙齿疼痛、牙龈肿痛等身体不适症状，咨询该看什么科
- billing：咨询价格、费用、医保、收费
- knowledge：口腔健康知识（洗牙、拔牙护理、根管治疗、正畸、种牙科普等）
- reception：打招呼、诊所信息、闲聊及以上都不属于的情况
- react：复杂多任务请求（需要连续查询多个信息源、多步骤才能完成）

路由规则：症状咨询优先于知识科普；只要提到预约/挂号/改约/取消，一律给 appointment；
只有当请求明显需要多个步骤（如「先查排班再帮我约」「顺便帮我看看价格」）时才用 react。"""

# 多任务指令标记词：出现这些词且命中 ≥2 个业务意图时，交给 ReAct 循环处理
_MULTI_TASK_MARKERS = [
    "顺便",
    "另外",
    "还要",
    "同时",
    "一起",
    "并且",
    "以及",
    "再帮我",
    "然后",
]

# 意图识别关键词（与关键词兜底路由共用一套，避免双重维护）
_INTENT_KEYWORDS = {
    "appointment": ["预约", "挂号", "改约", "取消", "号源"],
    "triage": ["疼", "痛", "肿", "出血", "掉", "难受"],
    "billing": ["多少钱", "价格", "费用", "收费", "医保", "报销"],
    "knowledge": ["洗牙", "拔牙", "根管", "正畸", "种植", "矫正", "护理", "科普"],
}


class SupervisorAgent(BaseAgent):
    """编排器：接收请求 -> 路由 -> 委派 -> 汇总响应。"""

    name = "supervisor"
    description = "意图识别与任务分发"

    def __init__(self, llm: BaseLLM | None = None):
        super().__init__(llm or create_llm())
        # Worker 注册表：name -> Agent 实例。新增 Agent 在此注册即可。
        self._workers: dict[str, BaseAgent] = {
            a.name: a
            for a in (
                ReceptionAgent(self._llm),
                TriageAgent(self._llm),
                AppointmentAgent(self._llm),
                KnowledgeAgent(self._llm),
                BillingAgent(self._llm),
                ReActAgent(self._llm),  # 复杂任务兜底：ReAct 循环
            )
        }
        self._memory = get_memory_store()
        self._locks = [threading.Lock() for _ in range(64)]

    # ---------------- 主流程 ----------------
    def handle(self, ctx: AgentContext) -> str:
        """框架要求实现的方法；实际入口为 chat()。"""
        return self.dispatch(ctx)

    def chat(self, session_id: str, message: str) -> ChatResponse:
        """对外统一入口：一轮完整的请求处理。

        流程：加载记忆 -> 构建上下文 -> 路由 -> 委派执行 -> 写回记忆。
        """
        with self._locks[hash(session_id) % len(self._locks)]:
            return self._turn(session_id, message.strip())

    def _turn(self, session_id: str, message: str) -> ChatResponse:
        ctx = AgentContext(
            session_id=session_id,
            message=message,
            history=self._memory.get_history(session_id),
        )
        ctx.route_path.append(self.name)

        try:
            reply = self.dispatch(ctx)
        except Exception:
            # 全局兜底：任何 Agent 异常都不能导致用户无响应
            logger.warning("agent failed")
            ctx.data["status"] = "error"
            reply = "系统开小差了，请稍后再试；紧急情况请直接致电诊所。"

        # 写回会话记忆（滑动窗口）
        self._memory.append(session_id, "user", message)
        self._memory.append(session_id, "assistant", reply)

        return ChatResponse(
            session_id=session_id,
            reply=reply,
            handled_by=ctx.route_path[-1] if ctx.route_path else self.name,
            route_path=ctx.route_path,
            trace=ctx.data.get("events", []),
            status=ctx.data.get("status", "ok"),
            sources=ctx.data.get("sources", []),
            routing=ctx.data.get("routing", "policy"),
        )

    def dispatch(self, ctx: AgentContext) -> str:
        """路由并委派给 Worker。"""
        flag = priority(ctx.message)
        booking = self._workers["appointment"]
        if flag:
            booking.reset(ctx.session_id)
            ctx.data["status"] = "handoff_required"
            ctx.route_path.append("triage" if flag == "urgent" else "human")
            return (
                URGENT
                if flag == "urgent"
                else "请直接联系诊所前台。演示系统尚未连接人工坐席。"
            )
        if booking.continues(ctx):
            target = "appointment"
            ctx.data["routing"] = "state"
        else:
            target = self._route(ctx)
        if target != "appointment":
            booking.reset(ctx.session_id)
        return self._workers[target].handle(ctx)

    def _route(self, ctx: AgentContext) -> str:
        if self._is_complex_task(ctx.message):
            ctx.data["routing"] = "multi_intent"
            return "react"
        try:
            raw = self._llm.chat(
                [
                    {"role": "system", "content": _ROUTER_PROMPT},
                    {"role": "user", "content": ctx.message},
                ]
            ).strip()
            result = Route.model_validate_json(raw)
            ctx.data["routing"] = "structured"
            return result.intent
        except Exception:
            ctx.data["routing"] = "fallback"
            return self._keyword_route(ctx.message)

    @staticmethod
    def _is_complex_task(message: str) -> bool:
        """复杂任务判定：多任务标记词 + 命中 ≥2 个业务意图。

        刻意保守（要求显式连接词），因为 ReAct 循环成本与延迟都高于单轮路由 ——
        「能用简单架构解决的，就不要上复杂循环」是编排设计的基本原则。
        """
        if not any(m in message for m in _MULTI_TASK_MARKERS):
            return False
        hit = sum(
            1 for kws in _INTENT_KEYWORDS.values() if any(k in message for k in kws)
        )
        return hit >= 2

    @staticmethod
    def _keyword_route(message: str) -> str:
        """兜底规则路由。优先级即业务紧急度：预约 > 症状 > 费用 > 知识 > 接待。"""
        for name, keywords in _INTENT_KEYWORDS.items():
            if any(k in message for k in keywords):
                return name
        return "reception"

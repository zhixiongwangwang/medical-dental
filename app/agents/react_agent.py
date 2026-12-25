"""ReAct Agent —— 带「思考-行动-观察」循环的自主智能体。

与 Supervisor 单轮路由的本质区别（面试重点）：

  单轮路由：  路由一次 -> 执行一次 -> 返回           （确定、快、便宜）
  ReAct 循环：Thought -> Action -> Observation
              -> Thought -> Action -> Observation -> Final Answer
              （由 LLM 自主决定「用哪个工具、用几次、何时收敛」）

本模块实现的是**自研 ReAct 循环**（不依赖 LangChain AgentExecutor），
核心工程要点：

1. **输出协议解析**：要求 LLM 按固定格式输出 Thought / Action / Action Input
   / Final Answer，用正则解析；同时兼容 JSON 输出（不同模型习惯不同）。
2. **循环安全阀**：最大迭代次数 + 重复动作检测（死循环保护），
   这是 ReAct 上生产必须解决的问题 —— LLM 可能反复调同一个工具。
3. **错误自愈**：工具异常不抛出，而是作为 Observation 回灌给 LLM，
   让它自行修正参数重试。
4. **全过程可观测**：每一步的 thought/action/observation 都记录到 trace，
   通过 API 返回，便于调试与演示（生产可接入 LangSmith 类链路追踪）。
"""

import json
import re
from dataclasses import dataclass, field

from app.agents.base import AgentContext, BaseAgent
from app.core.config import get_settings
from app.core.llm_factory import BaseLLM
from app.core.logging import get_logger
from app.tools.registry import Tool, build_default_tools, render_tools_prompt

logger = get_logger(__name__)

# ---------------------------------------------------------------------
# ReAct 协议 Prompt：约束模型严格按格式输出，是循环能跑通的前提
# ---------------------------------------------------------------------
REACT_SYSTEM_PROMPT = """你是口腔诊所的智能助理，使用 ReAct 循环解决复杂问题。

可用工具：
{tools}

请严格按以下格式作答，每次只输出一个步骤：

只允许查询，不得宣称已提交或取消预约。
Action: 工具名（必须是上面列出的工具之一）
Action Input: 工具入参

当你收集到足够信息后，按以下格式给出最终答复：

Final Answer: 给患者的完整回复（专业、亲切、不超过 250 字）

【铁律】
1. 一次只能输出一个 Action，不要同时调用多个工具。
2. 绝不编造工具返回的信息；工具没查到就如实告知患者。
3. 涉及具体诊断时，必须提示患者以医生面诊为准。"""

# 解析正则：兼容 "Action: xxx" 与 "Action: xxx\nAction Input: yyy" 的多种排版
_ACTION_RE = re.compile(r"Action\s*[:：]\s*([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
_ACTION_INPUT_RE = re.compile(
    r"Action\s*Input\s*[:：]\s*(.+)", re.IGNORECASE | re.DOTALL
)
_FINAL_RE = re.compile(r"Final\s*Answer\s*[:：]\s*(.+)", re.IGNORECASE | re.DOTALL)
_THOUGHT_RE = re.compile(
    r"Thought\s*[:：]\s*(.+?)(?=\n(?:Action|Final)|$)", re.IGNORECASE | re.DOTALL
)


@dataclass
class ReActStep:
    """一次循环迭代的完整记录（可观测性载体）。"""

    iteration: int
    thought: str = ""
    action: str = ""
    action_input: str = ""
    observation: str = ""

    def summary(self) -> str:
        """人类可读的一行摘要，用于链路追踪展示。"""
        if self.action:
            return f"[{self.iteration}] {self.action}({self.action_input[:40]}) -> {self.observation[:60]}"
        return f"[{self.iteration}] {self.thought[:60]}"


@dataclass
class ReActTrace:
    """整个循环的轨迹。"""

    steps: list[ReActStep] = field(default_factory=list)

    def add(self, step: ReActStep) -> None:
        self.steps.append(step)

    def to_lines(self) -> list[str]:
        return [s.summary() for s in self.steps]


class ReActAgent(BaseAgent):
    """ReAct 循环 Agent：面向需要多步推理/多工具协作的复杂请求。"""

    name = "react"
    description = "复杂任务处理：多步推理 + 连续调用多个工具（ReAct 循环）"

    def __init__(
        self, llm: BaseLLM | None = None, tools: dict[str, Tool] | None = None
    ):
        super().__init__(llm)  # type: ignore[arg-type]  # 由 Supervisor 注入
        self._tools = tools if tools is not None else build_default_tools()
        # 最大迭代次数来自配置，便于按模型能力/成本预算调优
        self._max_iterations = get_settings().react_max_iterations

    # ---------------- 主循环 ----------------
    def handle(self, ctx: AgentContext) -> str:
        self._record_route(ctx)
        trace = ReActTrace()
        events = ctx.data.setdefault("events", [])
        scratchpad = ""  # 累积的思考-行动-观察记录
        seen_actions: set[str] = set()  # 死循环保护：已执行过的 (action, input)

        system_prompt = REACT_SYSTEM_PROMPT.format(
            tools=render_tools_prompt(self._tools)
        )

        for i in range(1, self._max_iterations + 1):
            # 每轮把「用户问题 + 已有 scratchpad」作为输入，让 LLM 决定下一步
            user_content = f"用户问题：{ctx.message}\n\n{scratchpad}".rstrip()
            raw = self._llm.chat(
                [
                    {"role": "system", "content": system_prompt},
                    *ctx.history[-4:],  # 保留少量历史，控制 token
                    {"role": "user", "content": user_content},
                ]
            )
            logger.info("ReAct step %d", i)

            payload = _parse_json_output(raw) if raw.lstrip().startswith("{") else None
            if payload and isinstance(payload.get("action"), str):
                params = payload.get("action_input", "")
                if not isinstance(params, str):
                    params = json.dumps(params, ensure_ascii=False, sort_keys=True)
                raw = f"Action: {payload['action']}\nAction Input: {params}"
            step = ReActStep(iteration=i)

            # ---- 1. 收敛判断：模型给出最终答案，循环结束 ----
            final = _FINAL_RE.search(raw)
            if final:
                step.thought = self._extract_thought(raw)
                trace.add(step)
                ctx.data["react_trace"] = trace.to_lines()
                answer = final.group(1).strip()
                if not seen_actions or re.search(
                    r"预约成功|挂号成功|已.{0,8}(预约|取消|挂号|预订)", answer
                ):
                    ctx.data["status"] = "abstained"
                    return "本次仅支持查询，未提交或取消任何预约。"
                return answer

            # ---- 2. 解析 Action ----
            action_match = _ACTION_RE.search(raw)
            if not action_match:
                # 模型没按格式输出：直接把它的输出当作回答（容错，不浪费这次调用）
                logger.warning("[react] 未解析到 Action/Final Answer，按普通回复处理")
                trace.add(ReActStep(iteration=i, thought=raw[:80]))
                ctx.data["react_trace"] = trace.to_lines()
                ctx.data["status"] = "abstained"
                return "暂时无法完成查询，请分开提问。"

            step.thought = self._extract_thought(raw)
            step.action = action_match.group(1)
            input_match = _ACTION_INPUT_RE.search(raw)
            step.action_input = input_match.group(1).strip() if input_match else ""
            # 去掉可能混入的后续标记文本
            step.action_input = re.split(
                r"\n(?:Thought|Observation|Action)\s*[:：]", step.action_input
            )[0].strip()

            # ---- 3. 工具是否存在 ----
            tool = self._tools.get(step.action)
            if tool is None:
                step.observation = (
                    f"不存在名为 {step.action} 的工具。"
                    f"可用工具：{', '.join(self._tools)}"
                )
                logger.warning("[react] 未知工具: %s", step.action)
            else:
                # ---- 4. 死循环保护：同一工具 + 同一入参重复调用 ----
                canonical = step.action_input
                try:
                    canonical = json.dumps(
                        json.loads(canonical), sort_keys=True, ensure_ascii=False
                    )
                except json.JSONDecodeError:
                    pass
                key = f"{step.action}::{canonical}"
                if key in seen_actions:
                    step.observation = "该工具已用相同参数调用过，请换一个思路或直接给出 Final Answer。"
                    logger.warning("[react] 检测到重复动作，注入纠正提示")
                else:
                    seen_actions.add(key)
                    events.append(tool.name)
                    step.observation = tool.run(step.action_input)

            trace.add(step)
            # ---- 5. 把 Observation 写回 scratchpad，进入下一轮 ----
            scratchpad += (
                f"Thought: {step.thought}\n"
                f"Action: {step.action}\n"
                f"Action Input: {step.action_input}\n"
                f"Observation: {step.observation}\n\n"
            )

        # 达到最大迭代仍未收敛：用最后一次观察结果兜底回复（安全阀）
        ctx.data["react_trace"] = trace.to_lines()
        logger.warning("[react] 达到最大迭代次数 %d，走兜底回复", self._max_iterations)
        ctx.data["status"] = "iteration_limit"
        return self._fallback_reply(ctx, trace)

    # ---------------- 辅助 ----------------
    @staticmethod
    def _extract_thought(raw: str) -> str:
        m = _THOUGHT_RE.search(raw)
        return m.group(1).strip() if m else ""

    def _fallback_reply(self, ctx: AgentContext, trace: ReActTrace) -> str:
        """迭代耗尽兜底：把已获得的观察结果汇总，绝不返回空响应。"""
        observations = [
            s.observation
            for s in trace.steps
            if s.observation and not s.observation.startswith("不存在")
        ]
        if observations:
            head = observations[-1][:400]
            return (
                f"我为您查询到以下信息：\n{head}\n\n"
                f"如需进一步帮助，建议直接到诊或致电诊所，由医生为您详细解答。"
            )
        return (
            "抱歉，这个问题我暂时无法完整处理。"
            "建议您换个说法，或直接到诊咨询我们的医生。"
        )


def _parse_json_output(raw: str) -> dict | None:
    """兼容部分模型直接输出 JSON 的习惯（如 {"action": "...", "action_input": "..."}）。

    预留的扩展点：不同模型对 ReAct 格式的遵循度不同，
    生产环境可用此函数做「文本协议 / JSON 协议」双通道解析。
    """
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group())
        return data if isinstance(data, dict) and "action" in data else None
    except json.JSONDecodeError:
        return None

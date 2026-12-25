"""ReAct 循环 Agent 测试。

覆盖点（面试可讲）：
1. 循环能跑通：Thought -> Action -> Observation -> Final Answer
2. 工具真实被执行（观察结果来自工具而不是模型编造）
3. 最大迭代次数安全阀生效
4. 死循环保护：同一工具+同一入参不会被执行两次
5. 复杂多任务请求能被 Supervisor 正确路由到 react
"""

from app.agents.base import AgentContext
from app.agents.react_agent import ReActAgent
from app.core.llm_factory import MockLLM
from app.tools.registry import Tool, build_default_tools


def _make_agent(tools: dict | None = None) -> ReActAgent:
    return ReActAgent(llm=MockLLM(), tools=tools or build_default_tools())


def _ctx(message: str) -> AgentContext:
    return AgentContext(session_id="t", message=message, history=[])


def test_react_loop_completes_with_final_answer():
    """标准 ReAct 循环：一轮工具调用后收敛到 Final Answer。"""
    agent = _make_agent()
    ctx = _ctx("拔牙后应该怎么护理")
    reply = agent.handle(ctx)

    assert reply
    # 轨迹里应包含一次工具调用（证明真的走了循环而不是直接回答）
    assert ctx.data["react_trace"], "应记录 ReAct 轨迹"
    assert any("search_knowledge" in line for line in ctx.data["react_trace"])


def test_react_tool_actually_executed():
    """观察结果必须来自真实工具执行（预约场景返回真实号源）。"""
    agent = _make_agent()
    ctx = _ctx("帮我看看明天有没有号源，上午的")
    agent.handle(ctx)
    trace = "\n".join(ctx.data["react_trace"])
    assert "check_available_slots" in trace
    # 真实工具返回的号源数据中应包含时间段，证明结果不是模型编造
    assert "09:00" in trace or "10:00" in trace


def test_react_respects_max_iterations():
    """安全阀：模型永远不收敛时，达到最大迭代次数后必须返回兜底回复。"""

    class NeverFinishLLM(MockLLM):
        """恶意模型：永远输出 Action，从不给 Final Answer，且每次换参数规避去重。"""

        def __init__(self):
            self._n = 0

        def chat(self, messages, **kwargs):
            self._n += 1
            return (
                f"Thought: 我再查一次\nAction: search_knowledge\n"
                f"Action Input: 拔牙护理 第{self._n}次"
            )

    agent = ReActAgent(llm=NeverFinishLLM(), tools=build_default_tools())
    ctx = _ctx("拔牙后应该怎么护理")
    reply = agent.handle(ctx)

    assert reply, "达到迭代上限必须仍有回复（不能空响应）"
    assert len(ctx.data["react_trace"]) <= 5, "迭代次数不得超过配置上限"


def test_react_dead_loop_protection():
    """死循环保护：同工具同参数重复调用时，第二次起不再执行，注入纠正提示。"""
    calls = {"n": 0}

    def fake_tool(raw: str) -> str:
        calls["n"] += 1
        return "固定观察结果"

    tools = {
        "search_knowledge": Tool(
            name="search_knowledge",
            description="测试用",
            parameters="query",
            func=fake_tool,
        )
    }

    class RepeatLLM(MockLLM):
        def chat(self, messages, **kwargs):
            return (
                "Thought: 再查一次\nAction: search_knowledge\nAction Input: 同一个查询"
            )

    agent = ReActAgent(llm=RepeatLLM(), tools=tools)
    ctx = _ctx("随便问问")
    agent.handle(ctx)

    assert calls["n"] == 1, "相同动作只应真正执行一次（死循环保护）"


def test_supervisor_routes_complex_task_to_react(supervisor):
    """多任务复杂请求 -> react；单任务请求仍走原专科 Agent（不做过度路由）。"""
    complex_resp = supervisor.chat("x1", "顺便帮我查一下明天的号源，另外洗牙多少钱")
    assert complex_resp.handled_by == "react"
    assert complex_resp.trace, "复杂请求应返回 ReAct 轨迹"

    simple_resp = supervisor.chat("x2", "洗牙多少钱")
    assert simple_resp.handled_by == "billing", "单任务不应被路由到 ReAct 循环"

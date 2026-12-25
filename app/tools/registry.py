"""工具注册表 —— ReAct Agent 的「手脚」清单。

与 app/tools/clinic_tools.py 的区别：
- clinic_tools.py 是「代码内直接调用」的函数（Agent 内部硬编码调用）；
- 本模块把它们包装成 **带自描述元数据的工具**，供 LLM 自主选择调用，
  这正是 Function Calling / ReAct 的基础设施。

每个 Tool 包含三要素（与 Function Calling 的 JSON Schema 等价）：
1. name        —— 工具名，LLM 输出的 Action 必须精确匹配
2. description —— 自然语言描述，LLM 据此判断「什么时候该用我」
3. parameters  —— 参数说明，LLM 据此构造 Action Input
"""

import json
from dataclasses import dataclass
from typing import Callable

from app.core.logging import get_logger
from app.models.db import DOCTORS
from app.tools import clinic_tools

logger = get_logger(__name__)


@dataclass
class Tool:
    """一个可被 LLM 调用的工具。"""

    name: str
    description: str
    parameters: str  # 参数说明（自然语言，写入 Prompt）
    func: Callable[..., str]

    def run(self, raw_input: str) -> str:
        """一次动作只执行一次。JSON 通过签名检查后再展开。"""
        from inspect import signature

        raw_input = raw_input.strip()
        try:
            if raw_input.startswith("{"):
                kwargs = json.loads(raw_input)
                try:
                    signature(self.func).bind(**kwargs)
                except TypeError:
                    if self.name != "check_available_slots":
                        return "工具调用失败：参数不正确"
                else:
                    return str(self.func(**kwargs))
            return str(self.func(raw_input))
        except (ValueError, TypeError):
            return "工具调用失败：输入格式不正确"
        except Exception:
            logger.warning("工具 %s 执行异常", self.name)
            return "工具执行出错"


def _search_knowledge(query: str) -> str:
    """RAG 检索工具：口腔健康知识问答。"""
    from app.rag.retriever import get_retriever

    results = get_retriever().retrieve(query, top_k=3)
    if not results:
        return "知识库中未找到相关内容。"
    return get_retriever().format_context(results)


def _check_slots(raw: str) -> str:
    """号源查询工具。入参支持纯文本日期或 JSON {"date": "...", "department": "..."}。"""
    date, department = raw, None
    if "{" in raw:
        try:
            data = json.loads(raw)
            date, department = data.get("date", raw), data.get("department")
        except json.JSONDecodeError:
            pass
    return clinic_tools.check_available_slots(date, department)


def _doctor_schedule(department: str) -> str:
    """医生排班查询工具。"""
    lines = [f"- {d}：{name}" for name, d in DOCTORS if department in d]
    return (
        ("本诊所各科室医生：\n" + "\n".join(lines)) if lines else "未找到该科室排班。"
    )


def build_default_tools() -> dict[str, Tool]:
    """构建默认工具集。新增工具只需在此追加一项，ReAct Agent 自动可用。"""
    from app.agents.billing import lookup_price

    tools = [
        Tool(
            name="lookup_price",
            description="查诊疗项目演示价格",
            parameters="问题原文",
            func=lookup_price,
        ),
        Tool(
            name="search_knowledge",
            description="检索口腔健康知识库，回答治疗科普、术后护理、预防保健类问题。适用于『XX是什么』『XX怎么护理』等知识性问题。",
            parameters="query: 检索关键词或患者原问题（纯文本）",
            func=_search_knowledge,
        ),
        Tool(
            name="check_available_slots",
            description="查询某天某科室的空闲号源。适用于患者询问『还有号吗』『什么时候能看』。",
            parameters='JSON 格式：{"date": "YYYY-MM-DD", "department": "科室名(可选)"}',
            func=_check_slots,
        ),
        Tool(
            name="doctor_schedule",
            description="查询某科室的医生名单与排班，适用于患者指定科室但不认识医生时。",
            parameters="department: 科室名，如 正畸科",
            func=_doctor_schedule,
        ),
    ]
    return {t.name: t for t in tools}


def render_tools_prompt(tools: dict[str, Tool]) -> str:
    """把工具清单渲染成写入 Prompt 的文本（等价于 JSON Schema 的文本化形式）。"""
    lines = []
    for t in tools.values():
        lines.append(f"- {t.name}：{t.description}\n  参数：{t.parameters}")
    return "\n".join(lines)

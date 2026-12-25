"""LLM 工厂 —— 模型动态替换的核心模块。

设计思想（面试重点）：
1. 面向接口编程：所有模型都实现统一的 BaseLLM.chat() 接口，
   上层 Agent 只依赖抽象，不感知具体厂商。
2. 工厂模式 + 注册表：根据配置中的 provider 动态实例化，
   新增一家模型只需：写一个类 + 注册一行，符合开闭原则。
3. 目前主流厂商（OpenAI/DeepSeek/通义千问/Ollama/vLLM）均兼容
   OpenAI Chat Completions 协议，因此一个 OpenAICompatibleLLM
   配合不同的 base_url 即可覆盖绝大多数场景。
4. MockLLM 为内置规则模型：无 API Key 也能跑通全链路，
   用于单元测试和本地演示，避免 CI 依赖外部服务。
"""

from abc import ABC, abstractmethod
from typing import Callable

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# 对话消息类型：与 OpenAI 协议保持一致 {"role": "...", "content": "..."}
Message = dict[str, str]


class BaseLLM(ABC):
    """LLM 统一抽象接口。任何新模型接入都需实现 chat()。"""

    @abstractmethod
    def chat(self, messages: list[Message], **kwargs) -> str:
        """输入消息列表，返回模型文本回复。

        :param messages: [{"role": "system/user/assistant", "content": "..."}]
        :return: 模型生成的文本
        """


class OpenAICompatibleLLM(BaseLLM):
    """基于 OpenAI 兼容协议的通用实现。

    一个类覆盖所有兼容 OpenAI 协议的服务商，区别仅在于
    base_url / api_key / model 三个参数 —— 配置即替换。
    """

    def __init__(self, api_key: str, base_url: str, model: str, temperature: float):
        # 延迟导入：只有真正使用该 provider 时才加载 SDK，
        # 避免 mock 模式下也强制依赖 openai 包的网络初始化。
        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key, base_url=base_url or None, timeout=15, max_retries=1
        )
        self._model = model
        self._temperature = temperature

    def chat(self, messages: list[Message], **kwargs) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=kwargs.get("temperature", self._temperature),
        )
        return resp.choices[0].message.content or ""


class MockLLM(BaseLLM):
    """内置规则假模型。

    用途：
    1. 单元测试 —— 不依赖外部 API，结果确定可断言；
    2. 本地演示 —— 无 Key 也能体验完整多 Agent 流程；
    3. 故障降级 —— 生产上可作为 LLM 不可用时的兜底（ Fallback 模式）。
    """

    def chat(self, messages: list[Message], **kwargs) -> str:
        # 取最后一条用户消息做关键词匹配
        user_msg = ""
        for m in reversed(messages):
            if m["role"] == "user":
                user_msg = m["content"]
                break

        system_msg = messages[0]["content"] if messages else ""

        # ReAct 循环场景：按「是否已有 Observation」模拟多步推理，
        # 保证无 Key 环境也能演示 Thought -> Action -> Observation -> Final Answer
        if "ReAct" in system_msg:
            return self._mock_react(user_msg)
        # 预约信息抽取场景：用正则从对话中解析要素，输出结构化 JSON，
        # 保证无 Key 环境下也能演示完整的预约落库流程
        if "提取预约信息" in system_msg:
            return self._mock_extract(user_msg)
        # Supervisor 路由场景：输出必须可被路由解析
        if "路由" in system_msg or "router" in system_msg.lower():
            import json

            return json.dumps({"intent": self._mock_route(user_msg)})
        return f"【模拟回复】已收到您的问题：{user_msg}（当前使用 mock 模型，配置真实 API Key 后此处将由大模型生成）"

    @staticmethod
    def _mock_react(user_content: str) -> str:
        """模拟 ReAct 多步循环。

        逻辑：从输入中还原「用户问题」与「已执行的步数」，
        第 1 步挑一个工具执行，第 2 步直接给出 Final Answer。
        工具选择按关键词决策，与真实模型的推理路径形似。
        """
        import re

        # 还原用户问题（约定格式：第一行是「用户问题：xxx」）
        m = re.search(r"用户问题[:：](.+)", user_content)
        question = m.group(1).strip() if m else user_content.strip()
        # 统计已产生的 Observation 数量 = 已执行步数
        done_steps = user_content.count("Observation:")

        if done_steps == 0:
            # 第 1 步：决定用哪个工具
            if any(k in question for k in ("预约", "号源", "有号", "挂号", "改约")):
                from datetime import date, timedelta

                tomorrow = (date.today() + timedelta(days=1)).isoformat()
                return (
                    "Thought: 患者想了解预约情况，我需要先查询可用的号源。\n"
                    f"Action: check_available_slots\n"
                    f'Action Input: {{"date": "{tomorrow}"}}'
                )
            if any(k in question for k in ("多少钱", "价格", "费用", "收费")):
                return f"Action: lookup_price\nAction Input: {question}"
            return (
                "Thought: 我需要先检索口腔健康知识库获取权威资料。\n"
                "Action: search_knowledge\n"
                f"Action Input: {question}"
            )

        if (
            done_steps == 1
            and "Action: check_available_slots" in user_content
            and any(k in question for k in ("多少钱", "费用", "价格"))
        ):
            return f"Action: lookup_price\nAction Input: {question}"
        evidence = [
            part.split("\nThought:")[0].strip()[:200]
            for part in user_content.split("Observation:")[1:]
        ]
        return "Final Answer: " + "\n".join(evidence)

    @staticmethod
    def _mock_extract(conversation: str) -> str:
        """模拟预约要素抽取：正则解析姓名/手机号/日期/时间。"""
        import json
        import re
        from datetime import date, timedelta

        info: dict = {"action": "book"}
        if "取消" in conversation:
            info["action"] = "cancel"
        elif "查询" in conversation or "我的预约" in conversation:
            info["action"] = "query"

        elif "号源" in conversation or "有号" in conversation:
            info["action"] = "check"
        from app.models.db import DOCTORS

        for doctor, dept in DOCTORS:
            if doctor in conversation:
                info["doctor"] = doctor
            if dept in conversation:
                info["department"] = dept
        phone = re.search(r"1\d{10}", conversation)
        if phone:
            info["phone"] = phone.group()
        name = re.search(r"我叫([一-龥]{2,4})", conversation)
        if name:
            info["name"] = name.group(1)
        if "明天" in conversation:
            info["date"] = (date.today() + timedelta(days=1)).isoformat()
        elif "后天" in conversation:
            info["date"] = (date.today() + timedelta(days=2)).isoformat()
        t = re.search(r"(\d{1,2})\s*[点时]", conversation)
        if t:
            hour = int(t.group(1))
            # 口语习惯：「下午3点」即 15:00
            if ("下午" in conversation or "晚上" in conversation) and hour < 12:
                hour += 12
            info["time"] = f"{hour:02d}:00"
        appt_id = re.search(r"预约号?\s*(\d+)", conversation)
        if appt_id:
            info["appointment_id"] = int(appt_id.group(1))
        return json.dumps(info, ensure_ascii=False)

    @staticmethod
    def _mock_route(user_msg: str) -> str:
        """模拟意图路由：关键词匹配，保证无 Key 时流程可演示。"""
        rules = [
            (["预约", "挂号", "改约", "取消", "号源"], "appointment"),
            (["疼", "痛", "肿", "出血", "难受", "不舒服"], "triage"),
            (["多少钱", "价格", "费用", "收费", "医保"], "billing"),
            (
                ["洗牙", "拔牙", "根管", "正畸", "种植", "护理", "是什么", "怎么"],
                "knowledge",
            ),
        ]
        for keywords, agent in rules:
            if any(k in user_msg for k in keywords):
                return agent
        return "reception"


# ---------------------------------------------------------------------
# 注册表：provider -> (工厂函数)
# 各 provider 的差异收敛为「默认 base_url」，其余逻辑完全一致。
# ---------------------------------------------------------------------
_PROVIDERS: dict[str, Callable[[Settings], BaseLLM]] = {}


def _register(name: str, default_base_url: str):
    """装饰器：把一个 OpenAI 兼容 provider 注册进工厂。"""

    def build(settings: Settings) -> BaseLLM:
        base_url = settings.llm_base_url or default_base_url
        logger.info("初始化 LLM: provider=%s model=%s", name, settings.llm_model)
        return OpenAICompatibleLLM(
            api_key=settings.llm_api_key,
            base_url=base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
        )

    _PROVIDERS[name] = build
    return build


# 主流 OpenAI 兼容服务商的默认接入地址
_register("openai", "https://api.openai.com/v1")
_register("deepseek", "https://api.deepseek.com/v1")
_register("qwen", "https://dashscope.aliyuncs.com/compatible-mode/v1")
_register("ollama", "http://localhost:11434/v1")  # 本地开源模型
_register("vllm", "http://localhost:8000/v1")  # 私有化部署推理框架
_PROVIDERS["mock"] = lambda settings: MockLLM()


def create_llm(settings: Settings | None = None) -> BaseLLM:
    """工厂入口：根据配置创建 LLM 实例。

    替换模型示例（零代码改动）：
        LLM_PROVIDER=deepseek LLM_MODEL=deepseek-chat
    """
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()
    if provider not in _PROVIDERS:
        supported = ", ".join(sorted(_PROVIDERS))
        raise ValueError(f"不支持的 LLM provider: {provider}，可选: {supported}")
    return _PROVIDERS[provider](settings)

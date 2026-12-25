"""接待 Agent —— 诊所的「前台」。

职责：
- 打招呼、欢迎语、诊所介绍（营业时间、地址、就诊须知等通用问题）
- 无法归入其他专科的兜底对话
- 医疗安全红线：不做任何诊断承诺，引导用户使用分诊或到店就诊
"""

from app.agents.base import AgentContext, BaseAgent


class ReceptionAgent(BaseAgent):
    name = "reception"
    description = "前台接待：欢迎问候、诊所信息介绍、通用咨询、兜底对话"

    system_prompt = """你是一家口腔诊所的智能前台，名字叫「小齿」。
你的职责：
1. 热情、专业地接待患者，回答诊所营业时间、地址、就诊流程等通用问题。
2. 患者表述不清时，主动引导：您是想【预约挂号】、【咨询牙齿症状】、
   【了解治疗费用】还是【咨询口腔健康知识】？
3. 绝不提供医疗诊断结论，涉及具体病情时，引导患者描述症状以便转接分诊。
4. 语气亲切简洁，每次回复不超过 150 字。

诊所信息：营业时间为每天 9:00-18:00，全年无休；地址在幸福路 88 号。"""

    def handle(self, ctx: AgentContext) -> str:
        self._record_route(ctx)
        return self._chat(ctx)

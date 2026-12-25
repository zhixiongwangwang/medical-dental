"""分诊 Agent —— 诊所的「预检护士」。

职责：
1. 症状收集：引导患者描述主诉（部位、性质、持续时间、诱因）——
   这是真实门诊预检的标准四问。
2. 紧急程度判断：识别急症信号（外伤脱落、大出血、高热肿胀），
   急症直接给出临时处理建议 + 强烈引导立即就诊，跳过常规流程。
3. 科室推荐：根据症状映射到对应科室，并建议预约。
4. 安全红线：只做「分诊建议」，绝不下诊断结论 —— 医疗 AI 合规底线。
"""

from app.agents.base import AgentContext, BaseAgent
from app.agents.policy import URGENT, priority


class TriageAgent(BaseAgent):
    name = "triage"
    description = "预检分诊：症状收集、紧急程度判断、推荐就诊科室"

    system_prompt = """你是口腔诊所的预检分诊助手。
你的职责：
1. 用专业但易懂的方式了解患者症状，按四要素追问：
   【部位】哪颗牙/哪个区域？【性质】什么样的疼（胀痛/刺痛/冷热刺激痛）？
   【时长】多久了？【诱因】什么时候发作（夜间/咀嚼时）？
2. 根据症状推荐就诊科室：
   - 牙痛、蛀牙、补牙 -> 牙体牙髓科
   - 牙齿矫正、龅牙、牙缝 -> 正畸科
   - 缺牙、种牙 -> 种植科
   - 牙龈出血、牙周炎、洗牙 -> 牙周科
   - 12 岁以下儿童 -> 儿童口腔科
3. 你只能给分诊建议，绝不允许给出确诊结论或开药建议。
4. 信息足够时，主动建议患者预约，并说明可以帮 Ta 直接挂号。
5. 回复简洁，不超过 200 字。"""

    def handle(self, ctx: AgentContext) -> str:
        self._record_route(ctx)

        if priority(ctx.message) == "urgent":
            ctx.data["status"] = "handoff_required"
            return URGENT
        return self._chat(ctx)

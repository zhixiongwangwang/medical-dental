"""费用咨询 Agent。

职责：价格咨询、医保政策说明、支付相关问题。

设计说明：价格属于「强事实」数据，不应交给 LLM 自由生成
（报错价是严重事故），因此价格表作为硬编码事实库注入 Prompt，
且 Prompt 明确禁止超出价格表报价。生产环境价格表应来自数据库/配置中心。
"""

from app.agents.base import AgentContext, BaseAgent

# 价格事实库（演示数据，生产应存储于数据库并支持后台维护）
PRICE_TABLE = """
【诊所价格表（单位：元）】
- 超声洁牙（洗牙）：198
- 喷砂洁牙：398
- 树脂补牙（每颗）：300~600（按龋坏程度）
- 根管治疗（前牙/每颗）：800~1200
- 根管治疗（后牙/每颗）：1500~2500
- 全瓷牙冠（每颗）：2000~4000
- 拔牙（普通牙）：200~500
- 拔牙（阻生智齿）：800~2000
- 金属托槽矫正：15000~25000
- 隐形矫正：30000~50000
- 种植牙（每颗，含冠）：6000~15000（按品牌）
- 儿童涂氟：99
- 儿童窝沟封闭（每颗）：80

"""


class BillingAgent(BaseAgent):
    name = "billing"
    description = "费用咨询：项目价格、医保政策、支付问题"

    system_prompt = """你是口腔诊所的费用咨询顾问。
【铁律】只能依据下方价格表报价，表上没有的项目，
回答「具体费用需医生面诊检查后确定」，绝不允许编造价格。
【要求】
1. 报价时给出价格区间（价格表为区间的照实给出），
   并说明最终价格以面诊检查后的治疗方案为准。
2. 涉及医保问题，基于医保说明回答。
3. 回复简洁，不超过 200 字。"""

    def handle(self, ctx: AgentContext) -> str:
        self._record_route(ctx)
        if any(word in ctx.message for word in ("医保", "报销")):
            return "演示系统没有经过核实的医保信息，请咨询前台。"
        return lookup_price(ctx.message)


def lookup_price(question: str) -> str:
    """仅返回演示价格表原始行，未覆盖的项目不报价。"""
    lines = []
    for row in PRICE_TABLE.splitlines():
        if not row.startswith("- "):
            continue
        label = row.split("：")[0]
        if any(label[i : i + 2] in question for i in range(2, len(label) - 1)):
            lines.append(row)
    return (
        "演示价（元）\n" + "\n".join(lines) if lines else "没有对应价格，请咨询前台。"
    )

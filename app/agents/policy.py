"""可单独测试的优先路由策略。样例规则未经过临床验证。"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Route(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal[
        "appointment", "billing", "knowledge", "reception", "triage", "react"
    ]


RISK = re.compile(
    r"大出血|血止不住|出血不止|呼吸困难|喘不上气|吞咽困难|高烧|脸肿|无法张口|外伤|牙齿?脱落|牙掉了"
)
URGENT = "您描述的情况可能需要紧急处理。请立即联系当地急救服务或前往急诊，不要等待线上预约。系统未代您呼叫急救。"


def priority(message: str) -> str | None:
    if RISK.search(re.sub(r"\s+", "", message)):
        return "urgent"
    if any(x in message for x in ("转人工", "人工客服", "找真人")):
        return "human"
    return None

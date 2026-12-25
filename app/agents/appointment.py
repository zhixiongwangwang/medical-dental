"""会话内保存结构化草稿，只有精确确认命令才能触发写操作。"""

import re
from datetime import date as date_type
from datetime import timedelta
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from app.agents.base import BaseAgent
from app.core.logging import get_logger
from app.models.db import DOCTORS, validate_slot
from app.tools import clinic_tools

logger = get_logger(__name__)

# 信息抽取 Prompt：要求 LLM 输出严格 JSON，便于代码解析
_EXTRACT_PROMPT = """只从当前一句用户输入提取预约信息，不推测缺失字段，只输出 JSON，不要输出任何其他内容。
字段（没有的信息填 null）：
{
  "action": "book|query|cancel|check",   // book=预约 query=查询我的预约 cancel=取消 check=查号源
  "name": "患者姓名",
  "phone": "11位手机号",
  "date": "YYYY-MM-DD 格式（用户说'明天'等相对日期时结合今天日期推算）",
  "department": "科室名",
  "doctor": "医生姓名",
  "time": "HH:MM 格式",
  "appointment_id": 数字,
  "symptom": "症状简述"
}"""


class Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["book", "cancel", "query", "check"] = "book"
    name: str | None = None
    phone: str | None = None
    doctor: str | None = None
    department: str | None = None
    date: str | None = None
    time: str | None = None
    symptom: str | None = None
    appointment_id: int | None = None


class AppointmentAgent(BaseAgent):
    name = "appointment"

    def __init__(self, llm):
        super().__init__(llm)
        self.drafts = {}

    def reset(self, sid):
        self.drafts.pop(sid, None)

    def continues(self, ctx):
        return ctx.message in ("确认预约", "确认取消", "放弃", "算了") or (
            ctx.session_id in self.drafts
            and re.search(
                r"我叫|手机|\d{2,}|[今明后]天|\d点|医生|预约|取消|挂号|上午|下午",
                ctx.message,
            )
            and not re.search("多少钱|医保|疼|痛|费用|怎么护理", ctx.message)
        )

    def handle(self, ctx):
        self._record_route(ctx)
        sid, msg = ctx.session_id, ctx.message
        expires, old, confirmation = self.drafts.pop(sid, (0, {}, None))
        if monotonic() >= expires:
            old, confirmation = {}, None
        if msg in ("放弃", "算了"):
            return "已放弃当前操作。"
        if msg in ("确认预约", "确认取消"):
            if msg != confirmation:
                ctx.data["status"] = "expired"
                return "没有匹配的待确认操作，请重新发起。"
            if msg == "确认取消":
                result = clinic_tools.cancel_appointment(
                    old["appointment_id"], old["phone"]
                )
            else:
                result = clinic_tools.book_appointment(
                    old["name"],
                    old["phone"],
                    old["doctor"],
                    old["department"],
                    old["date"] + " " + old["time"],
                    old.get("symptom", ""),
                )
            ctx.data["status"] = "committed" if result.ok else "rejected"
            return result.message

        raw = self._llm.chat(
            [
                {
                    "role": "system",
                    "content": _EXTRACT_PROMPT + f"\n今天是{date_type.today()}",
                },
                {"role": "user", "content": msg},
            ]
        )
        try:
            fields = Fields.model_validate_json(raw).model_dump(exclude_none=True)
        except ValidationError:
            ctx.data["status"] = "invalid"
            return "未能确认您的预约信息，请重新描述。"
        if not re.search("取消|查询|号源|预约|挂号", msg) and old:
            fields["action"] = old["action"]
        action = fields["action"]
        info = {**(old if old.get("action") == action else {}), **fields}
        if "phone" in info and not re.fullmatch(r"1\d{10}", info["phone"]):
            return "请提供有效的 11 位手机号。"
        if action == "check":
            return clinic_tools.check_available_slots(
                info.get("date", str(date_type.today() + timedelta(days=1))),
                info.get("department"),
            )
        labels = {
            "phone": "手机号",
            "name": "姓名",
            "date": "日期",
            "time": "时间",
            "appointment_id": "预约号",
        }
        required = {
            "book": ["phone", "name", "date", "time"],
            "cancel": ["phone", "appointment_id"],
            "query": ["phone"],
        }
        missing = [labels[k] for k in required[action] if not info.get(k)]
        if missing:
            self.drafts[sid] = (monotonic() + 600, info, None)
            ctx.data["status"] = "collecting"
            return "请补充预约信息：" + "、".join(missing[:2])
        if action == "query":
            return clinic_tools.query_appointments(info["phone"])
        if action == "cancel":
            summary = f"取消预约号 {info['appointment_id']}"
            confirm = "确认取消"
        else:
            if "department" in fields and "doctor" not in fields:
                info.pop("doctor", None)
            if "doctor" in fields and "department" not in fields:
                info.pop("department", None)
            doctor = info.get("doctor") or next(
                (n for n, d in DOCTORS if info.get("department", "") in d), ""
            )
            dept = info.get("department") or dict(DOCTORS).get(doctor)
            slot = info["date"] + " " + info["time"]
            try:
                validate_slot(doctor, dept, slot)
            except ValueError:
                ctx.data["status"] = "invalid"
                return "该时间或医生不在排班内，请重新选择。"
            info.update(doctor=doctor, department=dept)
            summary = f"{info['name']}，{slot}，{dept} {doctor}"
            confirm = "确认预约"
        self.drafts[sid] = (monotonic() + 600, info, confirm)
        ctx.data["status"] = "awaiting_confirmation"
        return (
            f"{summary}，手机号尾号 {info['phone'][-4:]}。请回复“{confirm}”或“放弃”。"
        )

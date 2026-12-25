"""业务工具集 —— Agent 可调用的「手」。

设计要点（对应 Function Calling 思想）：
1. 每个工具 = 一个纯函数 + 标准化返回（成功/失败 + 人类可读描述），
   Agent 把工具结果直接组织进回复。
2. 工具层做参数校验与异常兜底，Agent 层不感知数据库异常。
3. 当前为「代码内工具调用」；如需升级为 LLM Function Calling，
   只需为每个函数补充 JSON Schema 描述，函数本体不变。
"""

import sqlite3
from dataclasses import dataclass

from app.core.logging import get_logger
from app.models.db import ClinicRepository, validate_slot

logger = get_logger(__name__)


def _repo() -> ClinicRepository:
    return ClinicRepository.get_instance()


def check_available_slots(date: str, department: str | None = None) -> str:
    """查询号源。

    :param date: 日期，格式 YYYY-MM-DD
    :param department: 可选，科室名（如「正畸科」），不传则查全部科室
    :return: 人类可读的空闲号源描述
    """
    slots = _repo().list_available_slots(date, department)
    if not slots:
        return f"{date} 暂无空闲号源" + (f"（{department}）" if department else "")
    lines = [
        f"- {s['slot_time']} | {s['department']} | {s['doctor']}" for s in slots[:12]
    ]
    suffix = f"\n（共 {len(slots)} 个号源，仅展示前 12 个）" if len(slots) > 12 else ""
    return f"{date} 空闲号源：\n" + "\n".join(lines) + suffix


@dataclass(frozen=True)
class WriteResult:
    ok: bool
    message: str


def book_appointment(
    name: str,
    phone: str,
    doctor_name: str,
    department: str,
    slot_time: str,
    symptom: str = "",
) -> WriteResult:
    """创建预约。患者档案自动 upsert，冲突时返回友好提示而非异常。"""
    try:
        validate_slot(doctor_name, department, slot_time)
        patient = _repo().upsert_patient(name, phone)
        appt = _repo().book_appointment(
            patient_id=patient.id,  # type: ignore[arg-type]
            doctor_name=doctor_name,
            department=department,
            slot_time=slot_time,
            symptom=symptom,
        )
        return WriteResult(
            True,
            f"预约成功！预约号 {appt.id}：{slot_time}，{department} {doctor_name}。"
            f"请提前 10 分钟到诊，携带有效身份证件。",
        )
    except ValueError:
        return WriteResult(False, "时间或医生不在可预约排班中，请重新选择。")
    except sqlite3.IntegrityError:
        # 唯一约束兜底：该时段已被其他患者抢先预约（并发场景）
        return WriteResult(
            False, f"很抱歉，{slot_time} {doctor_name}的号刚被约走，请换其他时段。"
        )


def query_appointments(phone: str) -> str:
    """按手机号查询当前有效预约。"""
    appts = _repo().list_appointments_by_phone(phone)
    if not appts:
        return "未查询到您的有效预约记录。"
    lines = [
        f"- 预约号 {a.id}：{a.slot_time} | {a.department} | {a.doctor_name}"
        for a in appts
    ]
    return "您的预约记录：\n" + "\n".join(lines)


def cancel_appointment(appointment_id: int, phone: str) -> WriteResult:
    """取消预约（带手机号归属校验）。"""
    ok = _repo().cancel_appointment(appointment_id, phone)
    if ok:
        return WriteResult(
            True, f"预约 {appointment_id} 已取消。如需重新预约请随时告诉我。"
        )
    return WriteResult(False, "取消失败：未找到该预约，或预约人与手机号不匹配。")

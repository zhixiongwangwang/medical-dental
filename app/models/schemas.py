"""数据模型定义（Pydantic）。

分层说明：
- 会话相关：ChatRequest / ChatResponse —— API 层与 Agent 层之间的契约
- 业务相关：Patient / Appointment —— 与数据库表一一对应
所有跨层传递的数据都必须经过模型校验，杜绝裸字典乱飞。
"""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------
# 会话契约
# ---------------------------------------------------------------------
class ChatMessage(BaseModel):
    """单条对话消息，与 OpenAI 协议对齐。"""

    role: str  # system / user / assistant
    content: str


class ChatRequest(BaseModel):
    """对话请求。session_id 用于多轮会话记忆隔离。"""

    session_id: str = Field(..., description="会话 ID，同一用户的多轮对话应保持一致")
    message: str = Field(..., min_length=1, description="用户输入")


class ChatResponse(BaseModel):
    """对话响应。handled_by 暴露实际处理 Agent，便于前端展示与调试。"""

    session_id: str
    reply: str
    handled_by: str  # 最终处理请求的 Agent 名称
    route_path: list[
        str
    ] = []  # Agent 流转路径，如 ["supervisor", "triage", "appointment"]
    status: str = "ok"
    routing: str = "policy"
    sources: list[str] = Field(default_factory=list)
    trace: list[str] = Field(
        default_factory=list
    )  # ReAct 循环轨迹（仅 react Agent 有值），可观测性展示用


# ---------------------------------------------------------------------
# 业务实体
# ---------------------------------------------------------------------
class AppointmentStatus(str, Enum):
    """预约状态机：预约成功 -> (完成 | 取消)。扩展可加 NO_SHOW（爽约）。"""

    BOOKED = "booked"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class Patient(BaseModel):
    id: int | None = None
    name: str
    phone: str
    created_at: datetime | None = None


class Appointment(BaseModel):
    id: int | None = None
    patient_id: int
    doctor_name: str
    department: str  # 科室：牙体牙髓 / 正畸 / 种植 / 牙周 / 儿牙
    slot_time: str  # 预约时段，格式 "YYYY-MM-DD HH:MM"
    status: AppointmentStatus = AppointmentStatus.BOOKED
    symptom: str = ""  # 主诉症状（由分诊 Agent 收集后写入）
    created_at: datetime | None = None


# 科室常量（业务字典，生产可迁移到配置表）
DEPARTMENTS = ["牙体牙髓科", "正畸科", "种植科", "牙周科", "儿童口腔科"]

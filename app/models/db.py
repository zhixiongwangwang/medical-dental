"""数据库层（Repository 模式）。

选型说明：使用标准库 sqlite3 ——
- 零外部依赖，单文件库，演示和中小规模生产均可用；
- 通过 Repository 层隔离 SQL，未来替换 PostgreSQL/MySQL
  只需改本文件，上层业务零改动。

并发说明：SQLite 写锁粒度为库级，诊所单店场景 QPS 很低，足够；
多店连锁场景建议迁移 PostgreSQL。
"""

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import Appointment, AppointmentStatus, Patient

logger = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    phone      TEXT NOT NULL UNIQUE,          -- 手机号作为患者唯一标识
    created_at TEXT DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS appointments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id  INTEGER NOT NULL REFERENCES patients(id),
    doctor_name TEXT NOT NULL,
    department  TEXT NOT NULL,
    slot_time   TEXT NOT NULL,                -- 'YYYY-MM-DD HH:MM'
    status      TEXT NOT NULL DEFAULT 'booked',
    symptom     TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now', 'localtime'))
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_booked
ON appointments(doctor_name, slot_time) WHERE status='booked';
CREATE INDEX IF NOT EXISTS idx_appt_slot ON appointments(slot_time, status);
"""

# 诊所医生排班（演示数据，生产环境应来自排班表）
DOCTORS = [
    ("张医生", "牙体牙髓科"),
    ("李医生", "正畸科"),
    ("王医生", "种植科"),
    ("刘医生", "牙周科"),
    ("陈医生", "儿童口腔科"),
]

# 每日可预约时段
DAILY_SLOTS = ["09:00", "10:00", "11:00", "14:00", "15:00", "16:00"]


class ClinicRepository:
    """诊所数据仓库：患者 + 预约的全部持久化操作。线程安全单例。"""

    _instance: "ClinicRepository | None" = None
    _lock = threading.Lock()

    def __init__(self, db_path: str | None = None):
        self._db_path = db_path or get_settings().clinic_db_path
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @classmethod
    def get_instance(cls) -> "ClinicRepository":
        """双检锁单例：SQLite 连接集中管理，避免多连接写冲突。"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10)
        conn.row_factory = sqlite3.Row  # 按列名访问结果
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            # 迁移旧演示表，保留预约 ID 及历史记录。
            schema = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name='appointments'"
            ).fetchone()
            if schema and "UNIQUE (doctor_name, slot_time, status)" in schema[0]:
                conn.executescript(
                    "BEGIN IMMEDIATE; ALTER TABLE appointments RENAME TO old_appt;"
                    + _SCHEMA
                    + "INSERT INTO appointments SELECT * FROM old_appt; DROP TABLE old_appt; COMMIT;"
                )
            conn.executescript(_SCHEMA)

    # ---------------- 患者 ----------------
    def find_patient_by_phone(self, phone: str) -> Patient | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE phone = ?", (phone,)
            ).fetchone()
        return Patient(**dict(row)) if row else None

    def create_patient(self, name: str, phone: str) -> Patient:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO patients(name, phone) VALUES (?, ?)", (name, phone)
            )
            pid = cur.lastrowid
        logger.info("患者档案已创建")
        return Patient(id=pid, name=name, phone=phone)

    def upsert_patient(self, name: str, phone: str) -> Patient:
        """存在即返回，不存在则创建 —— 预约场景的常见幂等操作。"""
        return self.find_patient_by_phone(phone) or self.create_patient(name, phone)

    # ---------------- 预约 ----------------
    def list_available_slots(
        self, date: str, department: str | None = None
    ) -> list[dict]:
        """查询某天的空闲号源（医生 × 时段中未被占用的组合）。"""
        doctors = [(n, d) for n, d in DOCTORS if department is None or d == department]
        with self._conn() as conn:
            taken = conn.execute(
                "SELECT doctor_name, slot_time FROM appointments "
                "WHERE slot_time LIKE ? AND status = 'booked'",
                (f"{date}%",),
            ).fetchall()
        taken_set = {(r["doctor_name"], r["slot_time"]) for r in taken}

        available = []
        for name, dept in doctors:
            for t in DAILY_SLOTS:
                slot = f"{date} {t}"
                try:
                    validate_slot(name, dept, slot)
                except ValueError:
                    continue
                if (name, slot) not in taken_set:
                    available.append(
                        {"doctor": name, "department": dept, "slot_time": slot}
                    )
        return available

    def book_appointment(
        self,
        patient_id: int,
        doctor_name: str,
        department: str,
        slot_time: str,
        symptom: str = "",
    ) -> Appointment:
        """创建预约。依赖唯一约束防并发重复预约，冲突时抛 IntegrityError。"""
        validate_slot(doctor_name, department, slot_time)
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO appointments(patient_id, doctor_name, department, slot_time, symptom) "
                "VALUES (?, ?, ?, ?, ?)",
                (patient_id, doctor_name, department, slot_time, symptom),
            )
            appt_id = cur.lastrowid
        logger.info(
            "预约成功: id=%d patient=%d doctor=%s slot=%s",
            appt_id,
            patient_id,
            doctor_name,
            slot_time,
        )
        return Appointment(
            id=appt_id,
            patient_id=patient_id,
            doctor_name=doctor_name,
            department=department,
            slot_time=slot_time,
            symptom=symptom,
        )

    def list_appointments_by_phone(self, phone: str) -> list[Appointment]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT a.* FROM appointments a JOIN patients p ON a.patient_id = p.id "
                "WHERE p.phone = ? AND a.status = 'booked' ORDER BY a.slot_time",
                (phone,),
            ).fetchall()
        return [Appointment(**dict(r)) for r in rows]

    def cancel_appointment(self, appointment_id: int, phone: str) -> bool:
        """取消预约。带患者归属校验，防止越权取消他人预约（安全细节）。"""
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE appointments SET status = ? WHERE id = ? "
                "AND patient_id = (SELECT id FROM patients WHERE phone = ?) AND status = 'booked'",
                (AppointmentStatus.CANCELLED.value, appointment_id, phone),
            )
            ok = cur.rowcount > 0
        if ok:
            logger.info("预约已取消")
        return ok


def validate_slot(doctor: str, department: str, slot_time: str):
    dt = datetime.strptime(slot_time, "%Y-%m-%d %H:%M")
    if (
        dt <= datetime.now()
        or dt.strftime("%Y-%m-%d %H:%M") != slot_time
        or dt.strftime("%H:%M") not in DAILY_SLOTS
        or (doctor, department) not in DOCTORS
    ):
        raise ValueError("无效排班")

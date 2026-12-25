import sqlite3
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agents.base import AgentContext
from app.agents.knowledge import KnowledgeAgent
from app.agents.react_agent import ReActAgent
from app.agents.supervisor import SupervisorAgent
from app.api.main import app
from app.core.config import Settings
from app.models.db import DOCTORS, ClinicRepository
from app.rag.retriever import KnowledgeRetriever
from app.tools.registry import build_default_tools


@pytest.fixture
def db(monkeypatch, tmp_path):
    repo = ClinicRepository(str(tmp_path / "appointments.db"))
    monkeypatch.setattr(ClinicRepository, "_instance", repo)
    return repo


def test_confirm_rebook_and_cancel_twice(supervisor, db):
    phone = "13800000008"
    for _ in range(2):
        reply = supervisor.chat(
            "booking", f"我要预约李医生，我叫李四，手机{phone}，明天上午10点"
        )
        assert reply.status == "awaiting_confirmation" and "李医生" in reply.reply
        assert not db.list_appointments_by_phone(phone)
        assert supervisor.chat("booking", "确认预约").status == "committed"
        (appt,) = db.list_appointments_by_phone(phone)
        assert appt.doctor_name == "李医生"
        assert supervisor.chat("booking", "确认预约").status == "expired"
        assert (
            supervisor.chat("booking", f"取消预约号{appt.id} 手机{phone}").status
            == "awaiting_confirmation"
        )
        assert db.list_appointments_by_phone(phone)
        assert supervisor.chat("booking", "确认取消").status == "committed"
        assert not db.list_appointments_by_phone(phone)


@pytest.mark.parametrize("interrupt", ["转人工", "下午大出血", "放弃", "洗牙多少钱"])
def test_interrupt(supervisor, db, interrupt):
    supervisor.chat("i", "我想预约，我叫李四，手机13800000003，明天上午10点")
    supervisor.chat("i", interrupt)
    assert supervisor.chat("i", "确认预约").status == "expired"
    assert not db.list_appointments_by_phone("13800000003")


def test_modify_and_expire(supervisor, monkeypatch, db):
    monkeypatch.setattr("app.agents.appointment.monotonic", lambda: 1)
    supervisor.chat("m", "我想预约，我叫李四，手机13800000003，明天上午10点")
    assert "15:00" in supervisor.chat("m", "改成下午3点").reply
    monkeypatch.setattr("app.agents.appointment.monotonic", lambda: 605)
    assert supervisor.chat("m", "确认预约").status == "expired"


def test_concurrent_confirm(supervisor, db):
    supervisor.chat("c", "我想预约，我叫李四，手机13800000004，明天上午10点")
    with ThreadPoolExecutor(4) as pool:
        results = list(
            pool.map(lambda _: supervisor.chat("c", "确认预约").status, range(8))
        )
    assert results.count("committed") == 1
    assert len(db.list_appointments_by_phone("13800000004")) == 1


def test_invalid_slot(db):
    with pytest.raises(ValueError):
        db.book_appointment(1, *DOCTORS[0], "2020-01-01 23:30")


def test_migration(tmp_path):
    from app.models.db import _SCHEMA

    path = str(tmp_path / "old.db")
    old = (
        _SCHEMA.split("CREATE UNIQUE INDEX")[0].rstrip().removesuffix(");")
        + ", UNIQUE (doctor_name, slot_time, status));"
    )
    with sqlite3.connect(path) as conn:
        conn.executescript(old)
        conn.execute("INSERT INTO patients(name,phone) VALUES ('test','13800000000')")
        conn.execute(
            "INSERT INTO appointments(patient_id,doctor_name,department,slot_time) VALUES(1,'a','b','c')"
        )
    repo = ClinicRepository(path)
    assert repo.list_appointments_by_phone("13800000000")[0].id == 1


def test_priority_during_outage():
    def unavailable(*args):
        raise AssertionError("model should not be called")

    s = SupervisorAgent(SimpleNamespace(chat=unavailable))
    assert s.chat("z", "呼吸困难还想预约").status == "handoff_required"


def test_bad_router_and_missing_phone(supervisor):
    s = SupervisorAgent(SimpleNamespace(chat=lambda _: "billing or knowledge"))
    assert s.chat("r", "洗牙多少钱").routing == "fallback"
    assert supervisor.chat("r", "查询我的预约").status == "collecting"


def test_two_tools(supervisor, db):
    result = supervisor.chat("mix", "顺便查明天号源，另外洗牙多少钱")
    assert result.trace == ["check_available_slots", "lookup_price"]
    assert "198" in result.reply and "09:00" in result.reply
    assert set(build_default_tools()) == {
        "search_knowledge",
        "check_available_slots",
        "lookup_price",
        "doctor_schedule",
    }


def test_structured_react():
    stream = iter(
        ['{"action":"lookup_price","action_input":"洗牙"}', "Final Answer: 演示价198元"]
    )
    ctx = AgentContext("t", "洗牙", [])
    assert "198" in ReActAgent(SimpleNamespace(chat=lambda _: next(stream))).handle(ctx)
    assert ctx.data["events"] == ["lookup_price"]


@pytest.mark.parametrize("raw", ['{"index":99}', "unsupported", '{"index":0}'])
def test_invalid_evidence(raw):
    ctx = AgentContext("e", "洗牙是什么", [])
    KnowledgeAgent(SimpleNamespace(chat=lambda _: raw)).handle(ctx)
    assert ctx.data["status"] == "abstained"


def test_reindex(tmp_path):
    source = tmp_path / "doc.md"
    source.write_text("## 洗牙\n洗牙护理", encoding="utf-8")
    cfg = Settings(
        knowledge_dir=str(tmp_path), vector_store_path=str(tmp_path / "idx.json")
    )
    first = KnowledgeRetriever(cfg)
    assert first.retrieve("洗牙")
    source.write_text("## 根管\n根管治疗", encoding="utf-8")
    second = KnowledgeRetriever(cfg)
    assert second.retrieve("根管治疗") and not second.retrieve("洗牙")
    source.unlink()
    second.build_index(rebuild=True)
    assert not second.retrieve("根管治疗")


def test_api():
    with TestClient(app) as client:

        def ask(message):
            return client.post(
                "/chat", json={"session_id": "case", "message": message}
            ).json()

        assert ask("拔牙后能坐飞机吗")["status"] == "abstained"
        assert ask("洗牙后注意事项")["sources"] == ["洗牙与牙周.md · 洗牙后注意事项"]
        assert ask("拔牙后可以漱口吗")["status"] == "clarify"


def test_topic_mismatch(supervisor):
    assert supervisor.chat("d", "种植牙能用多久").status == "abstained"


def test_booking_conflict(supervisor, db):
    for i in range(2):
        supervisor.chat(str(i), f"我要预约，我叫李四，手机1380000000{i}，明天上午10点")
    assert supervisor.chat("0", "确认预约").status == "committed"
    result = supervisor.chat("1", "确认预约")
    assert result.status == "rejected" and "成功" not in result.reply

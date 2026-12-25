"""pytest 全局夹具：测试统一使用 mock LLM + hash Embedding + 临时数据库，
保证测试零外部依赖、可重复、跑得快 —— CI 环境的基本要求。
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# 保证测试能 import app 包（以项目根目录为基准）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 测试环境配置：在任何 app 模块导入前注入环境变量
_tmp = tempfile.mkdtemp()
os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["CLINIC_DB_PATH"] = str(Path(_tmp) / "test_clinic.db")
os.environ["VECTOR_STORE_PATH"] = str(Path(_tmp) / "test_vector.json")
os.environ["KNOWLEDGE_DIR"] = str(
    Path(__file__).resolve().parent.parent / "data" / "knowledge"
)


@pytest.fixture()
def supervisor():
    """构建一个干净的全链路编排器（含真实 RAG 与真实工具层）。"""
    from app.agents.supervisor import SupervisorAgent

    return SupervisorAgent()

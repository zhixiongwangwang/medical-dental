"""FastAPI 应用入口。

对外接口：
- POST /chat            多轮对话主入口（多 Agent 协作的统一出口）
- GET  /health          健康检查（K8s/Docker 探活用）
- POST /knowledge/rebuild  重建知识库索引（知识更新后调用）

生产化细节：
- 启动时预热 RAG 索引，避免首个请求冷启动超时；
- CORS 全开放仅用于演示，生产应配置白名单；
- 对话接口幂等性由 session_id + 数据库唯一约束共同保证。
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agents.supervisor import SupervisorAgent
from app.core.logging import get_logger, setup_logging
from app.models.schemas import ChatRequest, ChatResponse
from app.rag.retriever import get_retriever

logger = get_logger(__name__)

# Supervisor 全局单例：进程级复用，避免每请求重建
_supervisor: SupervisorAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化日志、预热知识库索引和编排器。"""
    setup_logging()
    global _supervisor
    logger.info("正在预热知识库索引...")
    get_retriever().build_index()
    _supervisor = SupervisorAgent()
    logger.info("服务启动完成")
    yield
    logger.info("服务关闭")


app = FastAPI(title="口腔诊所智能助手", version="1.0.0", lifespan=lifespan)

# CORS：演示环境放开；生产环境务必改为前端域名白名单
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """多轮对话接口。session_id 相同则共享会话记忆。"""
    assert _supervisor is not None  # lifespan 保证已初始化
    return _supervisor.chat(session_id=req.session_id, message=req.message)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/knowledge/rebuild")
def rebuild_knowledge() -> dict:
    """重建向量索引：知识库文档更新后调用，无需重启服务。"""
    get_retriever().build_index(rebuild=True)
    return {"status": "rebuilt"}

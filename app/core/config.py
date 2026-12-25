"""配置中心。

设计要点：
1. 使用 pydantic-settings 从环境变量 / .env 文件加载配置，
   所有配置集中在此，业务代码不允许散落读 os.environ。
2. LLM / Embedding 通过 provider 字段动态切换 ——
   替换模型 = 改环境变量，零代码改动，这是面试中的高频考点。
3. 所有相对路径自动基于「项目根目录」解析为绝对路径。
   为什么必须这样做：路径若依赖进程工作目录（CWD），则
   在 PyCharm 里点 Run、在项目根目录敲命令行、用 Docker 启动时
   CWD 各不相同，会出现「知识库目录不存在」「数据库写不进去」等
   环境相关 Bug。以 __file__ 为锚点定位项目根目录可彻底消除该问题。
4. 使用 lru_cache 保证全局单例，避免重复解析。
"""

from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录锚点：本文件位于 <root>/app/core/config.py，向上三级即根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 需要做「相对路径 -> 绝对路径」转换的配置项
_PATH_FIELDS = ("clinic_db_path", "knowledge_dir", "vector_store_path")


class Settings(BaseSettings):
    """全局配置对象。字段默认值即「开箱即用」的本地开发配置。"""

    model_config = SettingsConfigDict(
        # .env 也用绝对路径定位，避免「在子目录启动就读不到配置」的经典问题
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",  # 忽略未知环境变量，增强兼容性
    )

    # ---------------- LLM ----------------
    # provider 决定使用哪家模型服务；mock 为内置假模型，供无 Key 环境演示/测试
    llm_provider: str = "mock"  # openai / deepseek / qwen / ollama / vllm / mock
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_base_url: str = ""  # 为空时使用各 provider 内置默认地址
    llm_temperature: float = 0.3  # 医疗场景偏低温度，减少幻觉

    # ---------------- Embedding ----------------
    embedding_provider: str = "hash"  # openai / hash(本地哈希兜底)
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_dim: int = 512  # hash 向量的维度；openai 时会被实际维度覆盖

    # ---------------- 业务 ----------------
    clinic_name: str = "微笑口腔诊所"
    clinic_db_path: str = "data/clinic.db"
    knowledge_dir: str = "data/knowledge"
    vector_store_path: str = "data/vector_store.json"

    # ---------------- Agent 循环 ----------------
    # ReAct 循环最大迭代次数：安全阀，防止无限调用工具（成本与延迟兜底）
    react_max_iterations: int = 5

    # ---------------- 服务 ----------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> "Settings":
        """把配置中的相对路径统一转换为基于项目根目录的绝对路径。

        注意：已经是绝对路径的配置（如测试里注入的临时目录）保持原样，
        因此在任何工作目录下启动、以及任何测试环境下行为都一致。
        """
        for field in _PATH_FIELDS:
            raw = Path(getattr(self, field))
            if not raw.is_absolute():
                # 相对路径 -> 项目根目录下的绝对路径
                setattr(self, field, str((PROJECT_ROOT / raw).resolve()))
        return self


@lru_cache
def get_settings() -> Settings:
    """配置单例。lru_cache 保证进程内只解析一次。"""
    return Settings()

"""dental-clinic-agent 应用包。

包结构说明：
- core/     核心基础设施：配置、日志、LLM 工厂（模型动态替换的关键）
- agents/   多 Agent 体系：编排器 + 各专科 Agent
- rag/      检索增强生成：加载、切分、向量化、检索
- tools/    业务工具：预约、患者档案等（供 Agent 调用）
- models/   数据模型与数据库层
- memory/   会话记忆
- api/      FastAPI 对外接口
"""

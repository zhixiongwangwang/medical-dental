"""本地启动脚本：python scripts/run.py

等价于 uvicorn 命令行，但便于 IDE 一键调试。
"""

import uvicorn

from app.core.config import get_settings

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,  # 开发模式热重载；生产环境关闭
    )

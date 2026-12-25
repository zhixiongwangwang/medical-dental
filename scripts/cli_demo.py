"""命令行演示脚本：不启动 HTTP 服务，直接在终端体验多 Agent 对话。

用法：python -m scripts.cli_demo
适合面试现场演示或快速自测。
"""

from app.agents.supervisor import SupervisorAgent
from app.core.logging import setup_logging


def main() -> None:
    setup_logging()
    supervisor = SupervisorAgent()
    session_id = "cli-demo"

    print("=" * 50)
    print("口腔诊所智能助手（输入 q 退出）")
    print("=" * 50)
    while True:
        user_input = input("\n患者: ").strip()
        if user_input.lower() in {"q", "quit", "exit"}:
            break
        if not user_input:
            continue
        resp = supervisor.chat(session_id, user_input)
        # route_path 展示 Agent 流转过程，面试演示时直观体现多 Agent 协作
        print(f"\n[路由: {' -> '.join(resp.route_path)}]")
        print(resp.routing, resp.status, resp.trace, resp.sources)
        print(f"小齿: {resp.reply}")


if __name__ == "__main__":
    main()

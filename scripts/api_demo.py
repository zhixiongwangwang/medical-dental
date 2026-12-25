"""API 端到端演示脚本：一次性跑通所有 Agent 场景。

用法（需先启动服务）：
    python scripts/run.py            # 终端 A 启动服务
    python scripts/api_demo.py       # 终端 B 跑演示

覆盖场景：接待 / 分诊 / 预约闭环 / 知识问答(RAG) / 费用咨询 / ReAct 复杂任务。
"""

import json
import sys
import urllib.request

BASE_URL = "http://127.0.0.1:8000"

# (会话 ID, 用户消息) —— 同一会话 ID 的多轮消息会共享记忆
SCENARIOS = [
    ("demo-intro", "你好"),
    ("demo-triage", "我牙齿一喝冷水就疼，晚上更厉害，已经三天了"),
    ("demo-bill", "洗牙和根管治疗分别多少钱？医保能报销吗"),
    ("demo-rag", "根管治疗后需要注意什么"),
    ("demo-rag2", "拔牙后应该怎么护理"),
    ("demo-book", "我想预约明天看牙"),
    ("demo-book", "我叫张三，手机13800001111，明天上午10点"),
    ("demo-book", "确认预约"),
    ("demo-book", "查询我的预约13800001111"),
    ("demo-emerg", "我牙齿外伤掉了，出血止不住"),
    ("demo-react", "顺便帮我查一下明天的号源，另外洗牙多少钱"),
]


def post(path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload else None
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    # 健康检查
    try:
        health = post("/health")
    except Exception as e:
        print(f"无法连接服务 {BASE_URL}，请先运行 python scripts/run.py\n错误：{e}")
        sys.exit(1)
    print(f"服务状态: {health}\n" + "=" * 70)

    for session_id, message in SCENARIOS:
        resp = post("/chat", {"session_id": session_id, "message": message})
        print(f"\n患者: {message}")
        print(f"路由: {' -> '.join(resp['route_path'])}")
        if resp.get("trace"):
            for line in resp["trace"]:
                print(f"  · {line}")
        print(f"小齿: {resp['reply']}")
        print("-" * 70)


if __name__ == "__main__":
    main()

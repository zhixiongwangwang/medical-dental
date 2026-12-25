# 口腔诊所助手 · Agent、检索与评测

单诊所面试项目。在同一个 FastAPI 应用中，模型负责意图理解和证据选择，代码负责状态转换、预约提交和引用原文。默认使用离线 MockLLM、中文字符 Hash 向量、SQLite 和四篇示例文档。无需 API Key。

> 仅用于合成数据演示。没有账号鉴权、临床审核和真实人工坐席。请勿接入真实患者或直接公开部署。费用、排班与医疗资料都是示例。

## 五分钟演示

在项目根目录执行，建议 Python 3.12。Windows PowerShell 可以使用以下命令，无需激活虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.run --check --output reports/result.json
.\.venv\Scripts\python.exe -m scripts.cli_demo
```

已安装依赖时也可执行 `python -m uvicorn app.api.main:app --port 8000`，打开 http://127.0.0.1:8000/docs 。POST /chat 示例

```json
{"session_id":"demo-01","message":"顺便查明天号源，另外洗牙多少钱"}
```

| 输入（同一会话逐句输入） | 观察点 |
| --- | --- |
| 顺便查明天号源，另外洗牙多少钱 | trace 顺序为 check_available_slots、lookup_price，展示号源和演示费 |
| 我要预约 → 我叫李四，手机13800000002，明天上午10点 | collecting → awaiting_confirmation，此时未写库 |
| 我下午大出血，血止不住 → 确认预约 | handoff_required 打断草稿，旧确认返回 expired |
| 我想预约李医生，我叫李四，手机13800000002，明天上午10点 → 确认预约 → 确认预约 | committed → expired。重复演示可换时段或取消原预约 |
| 查询我的预约13800000002 | 展示数据库记录。按实际预约号输入“取消预约号1 手机13800000002”，再输入“确认取消” |
| 洗牙后注意事项 → 洗牙后能潜水吗 | 前者显示文件和小节，后者资料不足拒答 |
| 拔牙后可以漱口吗 | 先询问术后时间，避免直接选择错误阶段的护理说明。补充时请重述完整问题 |

## 设计决策

```mermaid
flowchart TD
  A[FastAPI / CLI] --> B[Supervisor]
  B --> C{急症或人工请求}
  C -->|是| D[打断草稿并提示线下求助]
  C -->|否| E{会话状态和意图}
  E --> F[预约草稿和确认]
  F --> G[(SQLite)]
  E --> H[ReAct 只读查询]
  H --> I[号源 / 排班 / 价格 / 知识]
  E --> J[KnowledgeAgent]
  J --> K[Hash 向量与 BM25]
  K --> L[RRF 排序与证据过滤]
  L --> M[引用原文或拒答]
  E --> N[接待 / 分诊 / 费用]
```

1. **执行边界**。app/agents/supervisor.py 先执行优先规则，再处理当前草稿、多意图和 Pydantic JSON 路由。无效路由使用关键词降级。每个会话经分段锁串行处理。急症优先规则独立于 LLM，handoff_required 表示需要人工，没有发出实际通知。
2. **确认状态机**。app/agents/appointment.py 每轮只抽取新增字段。草稿保留 10 分钟，切换业务、放弃、急症或确认后失效。只有明确确认才能提交。SQLite 部分唯一索引限制同一医生同一时段的有效预约，保留多次取消历史。旧演示表会自动迁移，请先备份或直接用空库。运行时请保持单进程。
3. **受限工具循环**。app/agents/react_agent.py 支持文本 Action 和 JSON 动作，规范化 JSON 后去重，默认最多 5 轮。默认注册表不暴露预约写操作。接口 trace 只返回工具名。Mock 复现双工具查询，真实模型选择工具和收敛能力需另测。
4. **检索**。app/rag/retriever.py 使用 Markdown 二级标题和原切分器。向量通道是字符 2/3-gram 的 TF-IDF 哈希向量，BM25 是独立词频检索。两路各取候选，使用 RRF 求和 1/(60 + 排名)，避免直接相加不同量纲的分数。默认阈值 0.1 仅用于向量通道。基于问题内容词的二元组覆盖率、主题和费用证据过滤，覆盖率最低 0.8。该启发式会误拒同义表达。
5. **引用与更新**。app/agents/knowledge.py 中，Mock 选择第一段，真实模型只能选择候选编号或拒答。最终回复引用原文，编号越界或格式错误则拒答。该约束仅适用于知识专员。索引指纹包含文本、切分版本及模型配置，启动时检查缓存，热更新调用 POST /knowledge/rebuild。重建通过替换文件和内存快照切换。
6. **评测**。evaluation/run.py 强制使用临时数据库、Mock 和 512 维 Hash。可编辑 evaluation/cases.json 和 challenge.json。每个检索样例标注问题、文件和小节前缀，空标注表示未覆盖。对话样例逐轮标注专员和状态。报告列出首位失败案例和实际小节。

## 可复现实验

```bash
python -m pytest -q
python -m evaluation.run --check --output reports/result.json
```

开发集包含 16 道有答案题和 8 道资料未覆盖题。每题标注一个相关小节。Hit@1、Recall@3 和 MRR@3 只计算有答案题，未命中倒数排名记 0。拒答率为无答案题返回空集合的比例。dense 为离线 Hash 通道，未使用商业语义模型。

| 配置 | Hit@1 | Recall@3 | MRR@3 | 无答案正确拒答 |
| --- | ---: | ---: | ---: | ---: |
| Hash | 81.25% | 87.50% | 0.833 | 0/8 |
| BM25 | 93.75% | 100% | 0.969 | 1/8 |
| RRF | 81.25% | 93.75% | 0.875 | 0/8 |
| BM25 + 过滤 | 93.75% | 100% | 0.969 | 8/8 |
| RRF + 过滤 | 93.75% | 100% | 0.969 | 8/8 |

12 段合成对话共 18 轮，离线路由命中 18/18，状态与路由整段匹配 12/12，其中两例急症。--check 要求 RRF 加过滤的 Recall@3 至少 75%、无答案正确拒答至少 87.5%、固定对话全部通过。开发集参与调试，不能由此推断真实患者使用效果。

### 面试中值得展示的反例

- **融合一定更好吗？** 在这四篇文档上，单独 BM25 的排序优于未过滤的 RRF。Hash 与 BM25 都依赖字符匹配，互补性有限。引入语义模型前应重新测量成本和增益。
- **检索到了就能答吗？** “种植牙能用多久”会命中根管治疗的小节。挑战集关闭主题过滤时，6 道无答案题拒答 5 道，开启后为 6 道。该样例参与了规则调整。主题过滤仍不能证明语义蕴含。
- **召回和拒答如何权衡？** 另 6 道有答案的挑战题仅命中 4 道。“洁牙多长时间做一回”“牙缝变大和洗牙有关系吗”被误拒。后续可用独立盲测集对比查询改写与语义重排。挑战集单独报告，不计入开发集通过线。
- **为什么要看业务结果？** tests/test_interview.py 直接读取数据库验证确认前后状态、重复确认、并发提交、旧库迁移、冲突及两次退约。非空回复不能证明业务执行成功。

## 模型配置与边界

默认不创建 .env 即可运行。需要真实模型时，在本机复制 .env.example 为 .env，设置 LLM_PROVIDER、LLM_MODEL 和 LLM_API_KEY，按需设置 LLM_BASE_URL。Embedding 可单独配置 EMBEDDING_PROVIDER、EMBEDDING_MODEL、EMBEDDING_API_KEY 和 EMBEDDING_BASE_URL。仅向可信的服务端发送合成数据。不要将密钥写进源码、演示输出或提交记录。

当前会话与草稿保存在进程内，重启后丢失。无用户身份验证，无法验证患者归属。规则可能漏报或误报，知识库未经过临床审核。真实模型、医学正确性、容器运行与生产流量均需独立验证。

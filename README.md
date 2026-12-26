# 企业文档 RAG 智能问答助手

基于 **Python + FastAPI + LangChain + ChromaDB + BGE + DeepSeek** 构建的企业知识库文档问答系统。支持 PDF / Word / TXT 文档解析、中文递归切分、混合检索、重排序、流式问答与引用溯源，并通过评测集与 RAGAS 对检索与生成质量进行量化评估。

---

## 项目亮点

- **多格式文档入库**：支持 PDF、Word、TXT 文档解析，针对中文标点优化递归切分，减少语义截断。
- **混合检索 + RRF 融合**：BGE 向量语义检索 + Jieba 分词 BM25 关键词检索，使用 Reciprocal Rank Fusion 合并召回结果，兼顾语义泛化与专有名词/编号精确匹配。
- **CrossEncoder 重排序**：对融合后的候选片段使用 `BAAI/bge-reranker-base` 精排，提升送入大模型的上下文质量。
- **异步流式问答**：FastAPI + `AsyncOpenAI` + SSE 实现逐 Token 流式输出，首字响应快，前端可实时渲染。
- **引用溯源与防幻觉**：Prompt 强约束“只依据资料回答、资料不足明确说明”，回答附带 `[来源 X]` 引用并展示原文来源卡片与重排分数。
- **量化评估**：自建 10 题评测集计算检索 `Hit@5 / MRR`，并使用 RAGAS 评估 `Faithfulness / Answer Relevancy / Context Precision / Context Recall`。
- **现代化前端**：支持深浅主题切换、示例问题引导、流式打字光标、引用标签点击定位来源卡片。
- **容器化部署**：提供 Dockerfile 与 docker-compose 配置。
![浅色界面](docs/screenshots/ui-light.png)
![深色界面](docs/screenshots/ui-dark.png)

---

## 系统架构

```text
PDF / Word / TXT
       │
       ▼
Document Loader + 中文递归切分
       │
       ├──────────────► Jieba 分词 ──► BM25 索引
       │
       └──► BGE-small-zh Embedding ──► ChromaDB 向量库
                                             │
用户提问 ──► 向量检索 Top-K ──┐               │
              BM25 检索 Top-K ─┴──► RRF 融合 ──► BGE-Reranker 精排 Top-5
                                                       │
                                                       ▼
                                            Prompt 组装（带来源编号 + 防幻觉约束）
                                                       │
                                                       ▼
                                        DeepSeek Async Streaming (SSE)
                                                       │
                                                       ▼
                                     前端流式渲染 + [来源 X] 引用溯源
技术栈
模块	技术选型
开发语言	Python 3.11
后端框架	FastAPI + Uvicorn
RAG 编排	LangChain
向量数据库	ChromaDB
中文 Embedding	BAAI/bge-small-zh-v1.5
关键词检索	BM25 (rank_bm25) + jieba 分词
结果融合	RRF（Reciprocal Rank Fusion）
重排序模型	BAAI/bge-reranker-base (CrossEncoder)
大语言模型	DeepSeek (deepseek-chat) via AsyncOpenAI
流式协议	SSE (Server-Sent Events)
评估框架	RAGAS + 自建 Hit@K / MRR 评测
前端	原生 HTML + CSS + JavaScript
容器化	Docker + Docker Compose
项目结构
text
rag-assistant/
├── app/
│   ├── __init__.py
│   ├── ingestion.py          # 文档加载、切分、向量化与 Chroma 入库
│   ├── retrieval.py          # 向量检索 + BM25 + RRF + CrossEncoder 重排
│   ├── llm.py                # Prompt 构建、同步/异步 DeepSeek 调用
│   ├── rag_engine.py         # RAG 检索与生成编排
│   └── main.py               # FastAPI 接口与 SSE 流式响应
├── scripts/
│   ├── ingest.py             # 文档批量入库脚本
│   └── evaluate.py           # 检索指标与 RAGAS 评估脚本
├── static/
│   └── index.html            # 前端问答工作台
├── data/
│   └── docs/
│       └── test.txt          # 测试知识库文档
├── chroma_db/                # 向量库持久化目录（运行时生成）
├── .env                      # 环境变量（不要提交到 Git）
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
快速开始
1. 环境准备
推荐使用 Python 3.11。

bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
如果首次安装依赖，可执行：

bash
pip install langchain langchain-community langchain-chroma chromadb \
  langchain-text-splitters rank_bm25 sentence-transformers jieba \
  fastapi uvicorn sse-starlette ragas datasets pandas openpyxl \
  pypdf python-docx python-dotenv openai langchain-openai \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
2. 配置环境变量
在项目根目录创建 .env：

env
OPENAI_API_KEY=sk-your-deepseek-api-key
OPENAI_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
无真实 Key 时，代码会自动降级为 Mock 模式，可先跑通检索与前端流程。

3. 文档入库
将知识库文档放入 data/docs/（支持 .pdf、.docx、.txt），然后执行：

bash
python scripts/ingest.py
首次运行会自动下载 BAAI/bge-small-zh-v1.5 嵌入模型（约 100MB）。
如果下载慢，可配置 HuggingFace 国内镜像：

powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
4. 启动服务
bash
python -m uvicorn app.main:app --reload --port 8000
打开浏览器访问：

问答页面：http://127.0.0.1:8000/

Swagger 接口文档：http://127.0.0.1:8000/docs

接口说明
方法	路径	说明
GET	/	前端问答页面
GET	/api/chat?query=...	非流式问答，返回 JSON
GET	/api/chat/stream?query=...	SSE 流式问答，先返回来源，再逐 Token 输出回答
SSE 事件格式：

json
{"type": "sources", "data": [...]}
{"type": "token", "data": "P1级"}
{"type": "token", "data": "网络故障"}
{"type": "token", "data": "要求15分钟内响应。"}
评估结果
1. 检索层评估
评测集：10 道基于企业运维/数据知识库的问题，统计 Top-5 是否命中关键事实词，并计算 MRR。

检索方式	Hit@5	MRR
纯向量检索	100.00% (10/10)	1.0000
混合检索 + 重排	100.00% (10/10)	1.0000
当前测试文档规模较小、问题与知识库高度相关，因此两种方式均达到满分；混合检索与重排链路已验证稳定，后续可通过加入干扰文档或更口语化/带编号的问题进一步拉开对比。

2. 生成层评估（RAGAS + DeepSeek）
指标	分数
Faithfulness	0.9190
Answer Relevancy	0.8064
Context Precision	0.9375
Context Recall	1.0000
Faithfulness 91.9%：回答基本忠实于检索上下文，无明显编造。

Answer Relevancy 80.6%：回答切题。

Context Precision 93.75%：检索上下文大部分有效。

Context Recall 100%：回答所需资料基本被完整召回。

运行评估：

bash
python scripts/evaluate.py
核心实现说明
1. 文档切分
使用 RecursiveCharacterTextSplitter，针对中文标点设置分隔符：

python
separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
chunk_size=300，chunk_overlap=50，避免一句话被截断丢失上下文。

2. 混合检索与 RRF
向量检索负责语义泛化（如“电脑上不了网”匹配“网络连接问题”）；

BM25 负责精确关键词（如 ERR_NET_504、P1、mysqldump）；

两路分数尺度不同，使用 RRF 按排名融合：

text
score(doc) = Σ 1 / (k + rank + 1)
3. CrossEncoder 重排序
向量检索是 Bi-Encoder（查询与文档分别编码，快但粗）；
重排阶段使用 CrossEncoder 将 query 与 doc 拼接后打分，慢但准，因此只对融合后的 Top 候选做精排，再取 Top-5 送入 LLM。

4. SSE 流式输出与引用溯源
FastAPI 使用 StreamingResponse 返回 text/event-stream，后端先推送 sources，再异步推送 token，前端用 fetch + ReadableStream 解析并实时渲染，支持：

打字光标

[来源 X] 标签高亮与点击定位

来源卡片展示 chunk_id、文件名与重排分数

部署（Docker）
Dockerfile
dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY . .

ENV HF_ENDPOINT=https://hf-mirror.com
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
docker-compose.yml
yaml
services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./chroma_db:/app/chroma_db
      - ./data:/app/data
    env_file:
      - .env
启动：

bash
docker compose up --build
安全与注意事项
.env 已加入 .gitignore，不要将真实 API Key 上传到 GitHub。

生产环境建议限制 CORS 来源，并给接口增加鉴权与限流。

首次加载 Embedding 与 Reranker 模型较慢，生产环境可做模型预加载与缓存。

当前为单机本地 ChromaDB，数据量增大后可平滑替换为 Milvus / Qdrant 等向量数据库。

后续可扩展方向
多轮对话与 Query Rewriting：结合历史将指代问题改写为独立查询。

增加文档上传与管理后台，支持增量入库与删除。

引入 Redis 缓存高频问答与检索结果。

接入重排序分数阈值与拒答策略，进一步降低幻觉。

增加更多评测样本与干扰文档，完善消融实验（纯向量 / BM25 / 混合 / 重排）。
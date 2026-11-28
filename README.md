# 知答 · RAG 知识库

Vue 3、Vite、FastAPI、SQLite、LangChain、LangGraph、Chroma 与 Ollama 构成的多知识库问答应用。资料文件、分片索引、聊天记录分别持久化，不依赖另一套 MySQL。

## 功能

- PDF、DOCX、TXT、Markdown、CSV 上传、解析、分片与向量化。
- 独立知识库、组合项目空间、多会话与可调整的检索范围。
- 流式问答、资料来源、相关度过滤及多轮问题理解。
- 文件和分片查看/删除；更新资料重新导入后建立对应索引。
- 电商全业务脱敏快照与客服启用知识、匿名统计的增量同步。
- 公开资料供游客查看/检索，管理操作仅管理员可用；客服库为 staff 私有权限。

## 本地启动

依赖见 backend/requirements.txt 与 frontend/package.json/锁文件。先安装并启动 Ollama，准备自选聊天模型和 **bge-m3** 向量模型；已有模型不重复下载，不擅自替换原索引的向量模型。

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

另开终端：

```powershell
cd frontend
npm ci
npm run dev -- --port 34173 --strictPort
```

网页地址 http://127.0.0.1:34173/rag/。Vite 的 base 固定为 `/rag/`；更改部署前缀前需同步调整代理和路由，不能只更改服务器端口。

| 配置 | 用途 |
|---|---|
| OLLAMA_BASE_URL / OLLAMA_CHAT_MODEL / OLLAMA_EMBED_MODEL | 自有 Ollama 和模型 |
| RAG_DATA_DIR | SQLite、uploads、vectors 的根目录，默认 backend/storage |
| ECOM_RAG_SYNC_TOKEN / SUPPORT_RAG_SYNC_TOKEN | 两套业务集成的独立令牌 |
| YUGAN_ADMIN_USERNAME / YUGAN_ADMIN_PASSWORD_HASH / YUGAN_AUTH_SIGNING_SECRET | 与 Agent 一致的管理员签名身份 |
| RAG_WEB_ORIGINS | 获准网页 Origin 列表 |

首次创建配置参考 backend/.env.example。已有 SQLite、上传资料和 Chroma 目录不得用空测试目录覆盖。仓库不携带原用户的 imports、OCR 临时文件、知识库原始材料或向量数据；启动后的示例项目不代表已导入这些资料。

## 业务同步与检索

```mermaid
flowchart LR
  Commerce[电商数据] --> Export[过滤凭据 / 脱敏]
  Support[客服知识和统计] --> Export
  Export --> Job[后台同步任务]
  Job --> Stable[匹配稳定知识库与记录 ID]
  Stable --> Chunk[分片 / 内容哈希 / 向量复用]
  Chunk --> Store[SQLite / 文件 / Chroma]
  Store --> Retrieve[限定范围检索与来源]
  Retrieve --> Agent[Agent / 业务应用 / 问答页面]
```

首次同步自动创建相应知识库；后续复用其 ID 并增量处理。统计中的实际业务变化会产生更新，完全未变化的快照不新增分片、不重复算向量。任务失败需要查看真实失败状态，不能把“已提交”当作完成。

从业务页面按 knowledge_base_name 打开知识库时必须精确匹配；不存在或当前身份无权查看时给出对应提示，不能选中其他库。Agent 的私有库访问使用既有管理员签名身份，本机地址本身不是管理员凭证。

个人回答模型可通过同源/获准 Origin 的浏览器桥接读取 Agent 当前模型；Key 不复制到 RAG SQLite。可选旧服务器模型配置仅作兼容，不把跨端口 localStorage 当作共享存储。

## 代码与检查

```text
backend/app/main.py          项目、知识库、资料、身份及集成 API
backend/app/rag/             解析、检索、索引与问答图
backend/app/database.py      SQLite 管理
backend/tests/              权限、索引、检索、模型与同步回归
frontend/src/               Vue / JSX 界面、知识库管理与模型桥接
```

```powershell
# backend：指向独立 RAG_DATA_DIR，隔离服务端口后执行
python -m pytest tests -q
# frontend
npm run build
```

当前 16 项后端测试通过。真实隔离验收包含文件导入、两版资料向量检索、删除向量、电商 2851 个分片与客服 30 个分片同步、稳定重复同步零新增/零向量计算，以及 Agent 私有库身份与范围限制。数量是本轮测试快照，不能当成项目固定容量或性能指标。

[电商平台](https://github.com/yuganwinfurt-bot/ecommerce-analysis-platform) · [客服系统](https://github.com/yuganwinfurt-bot/ai-customer-service-agent) · [Agent](https://github.com/yuganwinfurt-bot/yugan-agent)

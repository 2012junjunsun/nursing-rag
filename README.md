# 护理部查询 RAG 系统

[English](README.en.md) | **中文**

三甲医院护理部专用检索增强生成系统。首期实现"精确查资料 + 带出处的总结文档"。

## 核心架构：双通路

| 通路 | 数据 | 处理方式 | 是否上云 |
|---|---|---|---|
| A（本地） | 个体患者数据 | pandas/SQL 确定性计算 | **否** |
| B（云端） | 制度文档 + 群体汇总统计 | 大模型生成 | 是 |

目录 `data/patient/` 与 `data/documents/` 物理分离，从结构上防止患者数据误传云端。

## 当前进度

- [x] 步骤 1：项目骨架与配置外置
- [x] 步骤 2：脱敏工具开发（19 项验收测试通过）
- [x] 步骤 3：评测脚本框架（30 题结构化，19 项验收测试通过）
- [x] 步骤 4：元数据台账设计（14 字段 CSV，16 项验收测试通过）
- [x] 步骤 5：文档解析与清洗（32 项验收测试通过）
- [x] 步骤 5b：Word 表格解析增量（9 项验收测试通过）
- [x] 步骤 6：Chunk 切分（23 项验收测试通过）
- [x] 步骤 7：向量化与双索引入库（29 项验收测试通过）
- [x] 步骤 8：混合检索实现（18 项验收测试通过）
- [x] 步骤 9：Rerank 重排序（13 项验收测试通过）
- [x] 步骤 10：Prompt 工程与数据出口校验（50 项验收测试通过）
- [x] 步骤 11：生成与推理链（38 项验收测试通过）
- [x] 步骤 12：FastAPI 后端（20 项验收测试通过）
- [x] 步骤 13：对话式前端页面（23 项验收测试通过）
- [x] 步骤 14：Word 导出功能（34 项验收测试通过）
- [x] 步骤 15：权限控制收口（服务端固定角色，33 项验收测试通过）
- [x] 步骤 16：批量评测与模拟基线（新增 32 项运行器测试 + 5 项题目集断言）
- [x] 步骤 17：工程优化、迁移运维与真实资料接入准备（复合拒答 + 召回编排 + 证据感知桩，净增 53 项验收测试）
- [x] 步骤 18：真实制度文档导入与判据重标定（DVT v1/v2 入库、Rerank 二次拒答、测试隔离改造、题库重写）
- [x] 步骤 19：批次 2 导入与跨批重标定（再导入 11 份真实制度文档，共 13 份 / 212 chunk；含患者 HIS 截图的《医嘱查对流程》隔离在外；跨批重标定阈值 −1.0、题库扩至 69 题）
- [x] 步骤 20：云端调用限额与失败反馈（切换天翼 AI 至 xing4.0-29b-a4b；单题最多调用模型 3 次；6 类失败归类 + 决策框「再试一次 / 换个问法」；全量 484 项通过）
- [x] 步骤 21：查看源文件（原件副本；前端只传 doc_id、服务端 7 层 fail-closed 校验、审计只写元数据；全量 497 项通过）
- [x] 步骤 22：登录认证（通路 A 身份门禁地基；加盐密码哈希 + HMAC 签名令牌、4 个预置账号、病人数据权限只给主任/干事、制度问答免登录；全量 513 项通过）

**专项工作（非编号步骤）**

- [x] Braden 误拒问题诊断：核实全库 212 chunk 无压疮/Braden 证据、题库第 45 题本就标注应拒答，结论为**正确拒答而非 bug**，判据与题库未改（排障表已留记录防误判）
- [x] 面试材料准备：以资深 Agent 工程师视角产出项目介绍框架、四层追问题库、Agent 岗压缩版；落地两份单文件 HTML——`面试速查卡_Agent岗.html`、`技术问答_面试照读版.html`
- [x] 白名单核对与资料清理：确认台账 13 份全为制度类且对全部角色可见；含患者 HIS 截图的文档隔离在外；经用户核对确认后，将 16 份未纳入文件（381.53 MB）移入系统回收站（可还原）

**全量验收**：`python -m unittest discover -s tests` → **513 项 OK**（零联网、零费用、零真实 API Key）。

## 环境启动

```bash
# 激活虚拟环境（Windows PowerShell）
.venv\Scripts\Activate.ps1

# 运行步骤 1 验收
.venv\Scripts\python.exe health_check.py

# 运行全量测试
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 配置说明

| 文件 | 用途 | 是否进版本库 |
|---|---|---|
| `config/config.yaml` | 路径、模型名、阈值等非敏感配置 | 是 |
| `config/.env.example` | 密钥填写模板 | 是 |
| `config/.env` | 真实 API 密钥、盐值、令牌签名密钥（需自行填写） | **否**（.gitignore 排除） |
| `config/accounts.json` | 登录账号与密码哈希 | **否**（.gitignore 排除） |
| `metadata/document_ledger.example.csv` | 脱敏台账模板（2 行示例） | 是 |
| `metadata/document_ledger.csv` | 真实台账：含本院制度标题、原始文件名、校验值 | **否**（.gitignore 排除） |

首次部署（clone 后）需做两次复制：

```bash
# 1. 复制密钥模板并填写 DEEPSEEK_API_KEY / DEID_SALT / AUTH_SECRET
cp config/.env.example config/.env

# 2. 复制台账模板，按自己的制度文档逐行登记（表头不可改）
cp metadata/document_ledger.example.csv metadata/document_ledger.csv
```

`AUTH_SECRET` 必填：缺失时 `/api/login` 返回 503「认证服务未就绪」，认证模块刻意
fail-closed，不会自动生成临时密钥。生成方式见 `.env.example` 注释。

**DEID_SALT 说明**：去标识化盐值已在步骤 2 自动生成并写入 `config/.env`。
盐一旦变更或丢失，所有历史匿名 ID 将无法重算，请单独备份（可抄录到离线介质）。
绝不提交到版本库。

## 步骤 2：脱敏工具用法

```bash
# 运行验收测试（构造模拟数据，不碰真实患者数据）
.venv\Scripts\python.exe -m unittest tests.test_desensitize -v

# 处理真实 Excel（仅在本地执行，输出留在 data/processed/，不上云）
.venv\Scripts\python.exe -c "from pathlib import Path; from src.desensitize import desensitize_excel; \
desensitize_excel(Path('原始文件.xlsx'), Path('data/processed/脱敏结果.xlsx'))"
```

字段规则在 `config/deid_rules.yaml`，换数据源只改此文件。
每次处理会自动在 `data/patient/` 生成去标识化批次日志（SOP K2）。

**注意事项**：
- 精确科室、入院日期、检验值、年龄按考核刚需原样保留，**仅本地使用，绝不上云**
- 入院日期整列为空时，相对天数转换自动跳过，原时间列保留不删除
- 表头行自动探测（前 3 行匹配已知字段最多的行），规则里的 `header_row` 仅作兜底

## 步骤 3：评测框架用法

```bash
# 题目契约校验（不产出分数）
.venv\Scripts\python.exe -m tests.eval

# 桩数据自测（验证算分逻辑，非真实基线）
.venv\Scripts\python.exe -m tests.eval --demo

# 步骤 16 起接入真实结果
.venv\Scripts\python.exe -m tests.eval --results 结果.json --output output/基线报告.json

# 运行验收测试
.venv\Scripts\python.exe -m unittest tests.test_eval -v
```

**题目分层**：`tests/questions.json` 中每题带 `track` 字段。
现有 30 题全部属 `patient_data`（通路 A 本地计算）；`document_rag`（通路 B）留结构位，
待护理制度文档导入后补 20 题。两类分数分开统计，不互相污染。

**重要**：检索与生成模块（步骤 8–11）尚未实现，本步**不产出真实基线分数**。
`--demo` 的结果仅证明统计逻辑正确，不代表系统质量。

## 步骤 4：元数据台账用法

```bash
# 查看台账摘要并校验（推荐每次编辑后运行）
.venv\Scripts\python.exe -m src.ingest.ledger

# 运行验收测试
.venv\Scripts\python.exe -m unittest tests.test_ledger -v
```

台账文件：`metadata/document_ledger.csv`（UTF-8 BOM，可直接用 Excel 打开）。
登记真实制度时**保留表头、逐行追加**，`doc_id` 不可重复；同一 `family_id`
最多一份 `status=现行`。示例行中的 `TBD` checksum 待真实文档入库时回填。

**台账只含元数据、不含制度正文**，但元数据本身（本院制度标题、原始文件名、
`source=本院`、SHA-256 校验值）仍属内部信息，因此真实台账**不进版本库**，
由 `.gitignore` 排除；公开仓库只保留脱敏模板 `document_ledger.example.csv`。
制度文档原件放在 `data/documents/`，同样已被 `.gitignore` 排除。
本地开发时真实台账照常存在，所有测试与源文件副本功能不受影响。

## 步骤 5：文档解析与清洗用法

```bash
# 生成 5 份教学虚构的模拟文档（按台账 file_path 落盘，可重复执行）
.venv\Scripts\python.exe -m tests.make_sample_docs

# 按台账解析全部文档，输出到 data/processed/parsed/<doc_id>.json
.venv\Scripts\python.exe -m src.ingest.document_parser

# 只解析一份
.venv\Scripts\python.exe -m src.ingest.document_parser --doc-id D-0088

# 运行验收测试
.venv\Scripts\python.exe -m unittest tests.test_document_parser -v
```

**解析产物**：每份 JSON 含台账全部元数据 + 清洗后的文本块数组。每个块带
`source_ref`（段落 `D-0088#p5`、PDF `D-0301#pg1-l3`、表格行 `D-0088#t0-r2`），
指向原文位置，为后续 L3 句级溯源提供定位；`checksum` 为原件 SHA-256，
用于检测文档被悄悄替换。当前 `parser_version = 0.2.0`。

**四条硬约束**：

1. **只清洗排版噪音，绝不改写正文**：全角空格、`\xa0`、行首尾空白、孤立页码可清；
   数字、单位、阈值、标点一律不动（`≤ 12 分`、`24 小时内`、`120/80` 均有回归测试保护）。
2. **解析全入库、检索时过滤**：废止版与外院参考同样解析，`status`/`source` 随 JSON 保存，
   过滤放在检索层，保证历史版本可查。
3. **溯源序号不重编号**：清洗只丢弃噪音块，剩余块的 `para_index` 保持原文位置，允许跳跃。
4. **不静默失败**：扫描件 PDF 无文字层直接报错（需先 OCR）；表格列数不齐写 `warnings`
   并按空值补齐；只有表头时表头单独入库；台账文件缺失或格式不支持均显式抛错。

**步骤 5b 表格解析**：Word 表格按「每行一块 + 拼接表头」入库，例如
`Braden 评分｜危险等级｜复评频次：≤ 12 分｜高危｜每班复评并记录`。
合并单元格按底层单元格对象去重（不按文本，避免误删相邻两格同为「高危」的合法数据）；
空单元格保留占位以便识别数据缺失。解析器输出契约变化后 `parser_version` 由 `0.1.0`
升至 `0.2.0`，**升版后存量 JSON 必须全量重解析**，禁止新旧格式混进同一索引。

**当前限制**：真实文档入库前请确认 PDF 为文字版；扫描件需先 OCR。

## 步骤 6：Chunk 切分用法

```bash
# 按台账解析产物切分全部文档，输出 data/processed/chunks/chunks.json
.venv\Scripts\python.exe -m src.ingest.chunker

# 只切分一份
.venv\Scripts\python.exe -m src.ingest.chunker --doc-id D-0088

# 运行验收测试
.venv\Scripts\python.exe -m unittest tests.test_chunker -v
```

前提：先运行步骤 5 的解析命令。分块器会**强制校验** `parser_version=0.2.0`，
版本不符直接报错拒绝切分，避免新旧格式混进同一索引。

**按类型分别聚合**：段落按「第X条 / 章 / 节」标题开新 chunk，条款下的分项
（如 `1.1`、`4.1`）归入同块，不单独切；表格相邻行合并为一个 chunk；
PDF 行按字数打包。`config/config.yaml` 的 `chunking.max_chars`（当前 500）
按**块边界**兜底，绝不从句子中间硬切。

**每个 chunk 携带**：`chunk_id`、`doc_id`、`family_id`、`title`、`doc_no`、
`issue_date`、`version_label`、`status`、`source`、`doc_type`、`visible_roles`、
`block_types`、`source_refs`（列表）、`text`、`char_count`。
版本与权限标签现在就带上，步骤 8 过滤、步骤 15 权限无需回头重建索引。

当前产物：5 份教学虚构文档 → **29 个 chunk**，`warnings` 为空。
4 份模拟 Word 正文同质，**只用于验证切分逻辑，不可作为检索质量基线**。

## 步骤 7：向量化与双索引入库用法

```bash
# 构建双索引（首次会下载约 90MB 的 BGE ONNX 模型到 data/models/）
.venv\Scripts\python.exe -m src.retrieval.build_index

# 运行验收测试（注入假 embedder，无需下载模型、不产生任何费用）
.venv\Scripts\python.exe -m unittest tests.test_tokenizer tests.test_build_index -v
```

**技术路线说明**：本地 Embedding 模型仍是 `BAAI/bge-small-zh-v1.5`（512 维），
但推理后端用 **fastembed / ONNX Runtime**，不是 sentence-transformers / PyTorch。
原因是本机实测 PyPI 下载仅 30–50 kB/s，torch 的 Windows wheel 200MB+ 需约 2 小时；
ONNX 方案依赖约 30MB，模型从 `hf-mirror.com` 约 12 秒下载完成。
ONNX Runtime 是轻量推理引擎，只负责"把文本算成向量"，不含训练框架。
**模型与 chunk 全程留在本地、不上云**；生成式大模型仍走云端 API。
下载端点、查询前缀、缓存目录都在 `config.yaml` 的 `embedding` 段，换网络只改配置。

**中文分词**：BM25 本身不分词，直接喂整句中文会把一句话当成一个"词"。
`src/retrieval/tokenizer.py` 用 jieba 加载 `config/nursing_terms.txt`（24 个护理术语），
并对「数字 + 单位」做规范化，使 `≤ 12 分` 切成 `12` + `分`、`24 小时内` 切成 `24` + `小时`。

**四个产物**（`data/index/`，已被 `.gitignore` 排除）：

| 文件 | 内容 |
|---|---|
| `faiss.index` | FAISS 向量索引（512 维，归一化后内积即余弦相似度） |
| `chunk_ids.json` | 双索引共用主键；向量第 i 行 ↔ 第 i 个 `chunk_id` |
| `bm25_corpus.json` | 分词后的纯数据，加载时用 `BM25Okapi` 重建（不 pickle 对象） |
| `index_meta.json` | 版本、模型、维度、`query_instruction`、构建时间 |

**Windows 中文路径坑**：`faiss.write_index` / `read_index` 的 C++ 层 `fopen`
打不开含中文的路径（本项目正是 `D:\护理部rag\`）。本模块改用
`faiss.serialize_index` + Python 写文件、`load_faiss_index()` + Python 读字节再反序列化，
并在每次构建后**立刻回读校验**，避免索引写完却读不出来。

**实测冒烟**（29 个 chunk）：向量检索「高危患者 Braden 评分阈值与复评频次」
命中「第三条 评估要求」（余弦 0.707）；BM25 检索「≤ 12 分 高危 复评」
命中表格 chunk（`≤ 12 分｜高危｜每班复评并记录`）。两条通路互补，
正是步骤 8 混合检索要合并的输入。

## 步骤 8：混合检索用法

```bash
# 普通查询
.venv\Scripts\python.exe -m src.retrieval.hybrid_search "高危患者 Braden 评分阈值和复评频次"

# 指定角色 / 控制返回条数 / 包含历史版本与外院参考
.venv\Scripts\python.exe -m src.retrieval.hybrid_search "压疮预防制度" --role 临床护士 --top-k 3
.venv\Scripts\python.exe -m src.retrieval.hybrid_search "压疮预防制度" --include-history --include-external

# 验收测试（自建小索引 + 假 embedder，不下载模型、不产生费用）
.venv\Scripts\python.exe -m unittest tests.test_hybrid_search -v
```

**执行顺序**：向量检索 → 相似度阈值拒答 → BM25 检索 → RRF 融合 →
召回后过滤 → 近重复去重 → 截断 `top_k`。

- **RRF（倒数排名融合）**：`1/(60+rank)`，只用名次，不受余弦（0~1）与
  BM25（无上界）分数尺度差异影响；同一 chunk 在两路命中时分数累加，天然完成合并。
  `retrieval.rrf_k` 可调。
- **反幻觉第一道防线**：最高向量分低于 `llm.similarity_threshold`（当前 0.5）
  直接返回「资料库中未找到相关规定」，**不跑 BM25、不调用云端模型**。
  机制已落地，阈值数值留待步骤 16 评测后调整。
- **召回后过滤**：默认只返回「现行 + 本院」；`--include-history` /
  `--include-external` 显式开启；`visible_roles` 按角色过滤。
  历史版本仍可查，因为过滤不在建索引时做。
- **近重复去重**：按去空白后的文本指纹，同指纹优先保留现行 + 本院；
  `retrieval.dedupe_by_text` 可关闭。
- **查询前缀**：向量 query 加 `query_instruction`（BGE 官方建议），文档侧不加；
  BM25 query 用同一个 `tokenize()`，否则词元不一致。

**实测**（真实索引 + 本地 BGE）：查「高危患者 Braden 评分阈值和复评频次」
返回 4 条，前两条两路都命中、第 3 条仅向量命中、第 4 条仅 BM25 命中，
`after_filter=6 → after_dedupe=4` 证明去重生效；查「医院食堂本周菜单和菜品价格」
**拒答**（最高相似度 0.3903 < 0.5）；`--role 临床护士` 把 FAM-0003 的 chunk 全部排除。

注意：4 份模拟 Word 正文同质，首位命中「跌倒防范制度」里的压疮条款属正常现象，
**不作为检索质量基线**。

## 步骤 9：Rerank 重排序用法

```bash
# 检索 + 重排（首次会下载约 0.57GB 的中文重排模型到 data/models/）
.venv\Scripts\python.exe -m src.retrieval.rerank "高危患者 Braden 评分阈值和复评频次"

# 带角色 / 历史版本 / 返回条数
.venv\Scripts\python.exe -m src.retrieval.rerank "压疮预防制度" --role 临床护士 --top-k 3

# 验收测试（注入假 scorer，不下载 0.57GB 模型、不产生任何费用）
.venv\Scripts\python.exe -m unittest tests.test_rerank -v
```

**为什么需要 Rerank**：向量检索与 BM25 属于「双编码器」思路——查询和文档各自
独立算分，速度快但看不到两者的细粒度交互。**Cross-encoder（交叉编码器）**
把「查询 + 单条文档」拼在一起送进模型，能读出「≤ 12 分」与「评分阈值」的对应关系，
精度更高但慢，所以只用于**对已召回的小候选集重排**，不用于全库搜索。

模型为本地 `BAAI/bge-reranker-v2-m3-int8`（fastembed / ONNX Runtime，约 0.57GB），
是 fastembed 支持的最小中文可用重排模型；`rerank()` 返回的是 **logit 分数**，
可正可负、不是 0~1 的概率，只用于排序，**不能当置信度读**。
模型与 chunk 全程留在本地，仍不上云。

**三条硬边界**：

1. **拒答结果不进入 Rerank**：证据不足时直接返回，连 scorer 都不构造。
2. **过滤不可逆**：Rerank 只接收步骤 8 已过滤的 `results`，拿不到废止版 /
   外院参考 / 无权限 chunk，因此不可能把它们重新排回来。
3. **只改顺序与分数**：`chunk_id`、`source_refs`、`text` 原样保留，并用程序校验
   输出集合是输入候选的子集；同时保留 `rrf_score` 形成**双分数**，
   供步骤 16 评测「重排到底带来多少收益」。

`config.yaml` 的 `retrieval.rerank_top_n`（当前 10）限制进入重排的候选数，
`top_k`（当前 5）控制最终返回条数；模型名在 `rerank` 段。
当前 `rerank_version = 0.1.0`。

## 步骤 10：Prompt 工程与数据出口校验用法

```bash
# 桩数据演示（不加载索引/模型，零联网、零费用）
.venv\Scripts\python.exe -m src.generation.prompt_builder --demo

# 真实全链路：检索 → Rerank → Prompt 组装（仍不调用云端 API）
.venv\Scripts\python.exe -m src.generation.prompt_builder "高危患者 Braden 评分阈值和复评频次"

# 验收测试（全部桩数据，不下载模型、不产生费用）
.venv\Scripts\python.exe -m unittest tests.test_prompt_builder -v
```

**本步边界**：只把「准备发往云端的输入」做对，**不发送**。
返回结果里的 `should_call_llm=True` 只表示"已通过全部校验、可以发送"，
真正调用 DeepSeek 是步骤 11 的事。因此本步不需要 `DEEPSEEK_API_KEY`、不产生费用。

**四件事**：

1. **模板外置**：`config/prompts/answer_v1.txt` 写死 8 条硬规则，
   可由护理部同事直接审阅措辞；`prompt_version = 0.1.0` 约束输出契约。
   模板用 `{{QUERY}}` / `{{CONTEXT}}` / `{{OUTPUT_SCHEMA}}` / `{{EXTRA_NOTES}}`
   四个占位符，渲染用 `str.replace` 而非 `str.format`——
   因为输出契约本身是 JSON、满是花括号，`format()` 会把它误当模板语法解析。
2. **结构化输出契约**：`OUTPUT_SCHEMA` 要求模型只输出一个 JSON 对象，
   每条论断带 `claim` / `source_id` / `quote` / `is_inference`。
   步骤 11 就能逐条用程序比对 `quote` 是否真是该 chunk `text` 的连续子串，
   这是识别「编造引用」的核心手段。
3. **数据出口硬校验**：`query` 与每条证据的**文本字段**都扫描禁送模式
   （患者数据目录痕迹、身份证、手机号、住院号标签），命中直接抛错；
   同时校验 `chunk_id` 必须存在于步骤 6 的 chunk 产物，防止凭空构造证据。
   **用户问题本身也要扫**——临床护士完全可能顺手粘一个住院号。
4. **上下文组装**：证据按 `[1]..[N]` 编号，携带 `doc_id` / `version_label` /
   `status` / `source_refs` / `issue_date`；`review_date` 超过 90 天自动附加
   "该制度可能已滞后，建议核查最新版本"；同一制度族出现多份文档证据时提示
   "并列呈现、不做裁决"。超预算**整条丢弃**，不截断半句，避免引用被切断。

**元数据收口**：步骤 8/9 的检索结果不带 `issue_date` / `review_date`
（后者只存在于台账）。生成层 `enrich_results()` 按 `chunk_id` / `doc_id`
一次性补齐，避免为此回头改动步骤 6/7 的契约并全量重建索引。

**实测**（真实索引 + 本地 BGE + 本地 Rerank）：
相关查询 → 4 条证据通过出口校验、渲染出完整 Prompt、明确标注未调用云端 API；
无关查询「医院食堂本周菜单和菜品价格」→ 拒答，不生成 Prompt。

**踩坑记录**：初版把整条证据（含 `rrf_score` 等浮点分数）序列化后扫正则，
`0.033060109289617486` 的小数尾数被身份证规则误判。修复为：只扫字符串字段，
并给数字类标识符加 `(?<![\d.])` / `(?![\d.])` 边界；已补回归测试。

## 步骤 11：生成与推理链用法

```bash
# 桩客户端端到端演示（不联网、不需要 API Key、零费用）
.venv\Scripts\python.exe -m src.generation.answer_generator --demo

# 真实调用（需先在 config/.env 填入真实 DEEPSEEK_API_KEY，会产生费用）
.venv\Scripts\python.exe -m src.generation.answer_generator "高危患者 Braden 评分阈值和复评频次"

# 验收测试（全部注入假客户端，零费用）
.venv\Scripts\python.exe -m unittest tests.test_answer_generator -v
```

**本轮状态**：真实调用代码已就绪，但**本轮未执行真实 API 调用**。
`config/.env` 里的 `DEEPSEEK_API_KEY` 仍是占位符，CLI 会明确报
"未配置真实 DEEPSEEK_API_KEY" 并停止，**不会发起网络请求**。
想实跑时：复制 `config/.env.example` 为 `config/.env`、填入真实 Key，再运行上面的命令。

**反幻觉闭环（最关键的设计）**：模型只返回结构化 `claims`，
程序**重新排版正文**，绝不直接采用模型写的 `answer_markdown`——
否则模型可以在正文里夹带未经核验的内容，逐条校验 claims 就形同虚设。

**四道准入闸**（任一不满足即拒绝发起云端请求）：
`should_call_llm=True`、步骤 10 的 `outbound_check` 条数与上下文一致、
`prompt` 非空、`architecture.patient_data_cloud_allowed=False`。

**逐条引用校验**：

- `source_id` 必须在本次 `context_items` 中
- `quote` 必须是该 chunk `text` 的**连续子串**（精确匹配）
- `is_inference` 必须是布尔值
- 不通过的论断按选定策略**剔除并记录**，其余可核验内容照常输出，
  答案末尾列出「未通过引用核验（已剔除）」明细
- `Faithfulness` = 通过校验的论断数 ÷ 论断总数，把幻觉率变成可量化数字

**事实与归纳分节**：事实区列原文依据，归纳区统一标注
"基于资料归纳，非原文直接表述"；冲突区"并列呈现、不做裁决"；
免责声明由程序常量强制写入，不采用模型返回的文本（防模型改写）。

**容错与审计**：

- 模型返回带 JSON 代码块标记或前后缀时自动提取。
  **每个问题最多调用云端模型 3 次**（首次 1 次 + 重试 2 次，
  由 `answer.max_retries: 2` 控制）；3 次全部失败后不再调用，
  而是返回 `retry_exhausted=true` 与结构化 `decision` 字段，
  由前端展示"再试一次 / 换个问法"供用户决策。
  **注意：每次重试都会产生一次 API 调用费用。**
- 3 次用尽时失败原因归入 6 类稳定标识（timeout / rate_limited /
  forbidden / http_error / connection / format），只回传用户可读提示，
  不回传原始异常全文（避免泄露端点或内部路径）。
- `output/llm_audit.jsonl` 为追加式审计日志，**只写元数据**：
  时间戳、版本、模型、query 哈希前 12 位、论断数、忠实度、耗时、
  调用次数（`attempts`）、每次失败的类别（`attempt_failures`）、
  是否重试耗尽（`retry_exhausted`）。
  绝不写 query 原文、prompt 全文、chunk 正文或 API Key。
- 超时修复：`llm_client` 已捕获 `TimeoutError`（`socket.timeout` 的别名）
  并转为可重试异常。此前它不属于 `HTTPError`/`URLError` 子类，会穿透
  重试逻辑，导致超时场景"调用 1 次即中断"。

**模型选择（2026-12-11 更新）**：

- 当前云端模型为天翼AI开放平台 `xing4.0-29b-a4b`（无深度思考），
  单次调用超时上限 `request_timeout_seconds: 120`。
- 曾测试 `xing4.1-preview`：默认开启深度思考，探针实测耗时 4.8s~18.6s
  波动明显（含 825~3661 字思考内容），真实 RAG 链路曾超过 60s 超时，
  故切换为更可预测的 `xing4.0-29b-a4b`。
- `xing4.0-29b-intent` 探针超时不可用；`TeleChat3-438B-A24B` 无权限(403)。
- 模型 id 以天翼AI `/v1/models` 返回为准（全小写）。切换模型只需改
  `config.yaml` 的 `llm.model`，无需改代码。

**实测**（桩客户端）：忠实度 1.0、保留 2 条论断、事实与归纳正确分节、
出处为 `D-0088-C007`；真实调用路径被 Key 闸拦住，未产生任何费用。

## 步骤 12：FastAPI 后端用法

```bash
# 桩客户端联调（推荐，零费用）
.venv\Scripts\python.exe -m src.api.server --stub

# 真实客户端（需先在 config/.env 填真实 DEEPSEEK_API_KEY）
.venv\Scripts\python.exe -m src.api.server

# 验收测试（注入桩 pipeline + 桩客户端，不加载索引/模型）
.venv\Scripts\python.exe -m unittest tests.test_api_server -v
```

服务默认 `http://127.0.0.1:8000`，启动后打开
`http://127.0.0.1:8000/docs` 可查看自动生成的 OpenAPI 交互文档。

**八个业务端点**（另有 `GET /` 同源托管查询页面，不计入业务端点）：

| 端点 | 方法 | 作用 |
|---|---|---|
| `/api/ask` | POST | 一问一答（制度问答，**免登录**）；直接消费 `generate_answer()` 的结果 |
| `/api/health` | GET | 启动自检：索引、台账、模板、配置是否就位；只报"密钥是否已配置"，不报密钥值 |
| `/api/meta` | GET | 版本与配置摘要（模型名、阈值、top_k、输出契约字段），不含任何密钥 |
| `/api/export` | POST | 导出带出处总结为 Word；须带 `confirmed=true` 人工确认，失败返回 422 |
| `/api/source` | POST | 查看源文件：按 `doc_id` 复制台账登记的原件副本到 `output/source_copies/` |
| `/api/login` | POST | 身份登录：校验用户名密码，签发 HMAC 令牌；角色来自服务端账号文件 |
| `/api/me` | GET | 用令牌恢复身份；无令牌返回 `logged_in=false`，不算错误 |
| `/api/data/status` | GET | 数据通路门禁探针：仅主任/干事可访问（200），护士长/护士 403，无令牌 401 |

**错误语义**（重要）：

- 业务拒答（资料库中未找到相关规定）→ **HTTP 200 + `refused: true`**，
  它不是错误，前端不需要走异常分支
- 云端 Key 未配置 → **503**，响应里只有提示文字，绝不回显密钥
- 生成准入校验失败 → 422；检索/生成链路异常 → 500，
  且**只返回异常类型名，不回显堆栈或内部路径**
- 空 query → 400；字段不合法（如 `top_k=99`）→ 422（由 pydantic 自动校验）
- 登录密码错误 → 401（用户名不存在与密码错误返回同一文案，防账号枚举）
- 数据通路无令牌/令牌失效 → 401；已登录但角色无权（护士长/护士）→ 403

**设计要点**：

1. **薄封装**：后端只做编排，业务规则全在 `src/generation/`，
   前端拿到什么就展示什么，避免两处拼正文导致引用对不上。
2. **可注入**：`create_app(pipeline=..., llm_client=...)` 能把整条链路换成桩，
   因此 20 项验收测试不碰索引、模型、网络或 Key。
3. **启动即自检**：`api.strict_startup=true`（默认）时，缺索引/模板等必需文件
   直接拒绝启动并列出缺什么，不等第一个请求才失败。
4. **默认不开跨域**：`api.cors_origins` 为空列表，本机自用最安全；
   步骤 13 前端若分离部署再填具体来源，不要用通配符。
5. **一问一答**：按首期范围不提供会话记忆，请求体不含 `thread_id`。

**实测**（真实 HTTP 服务 + 桩客户端）：
`/api/health` → `status=ok, llm_mode=stub, errors=[]`；
`/api/meta` → 三个版本号均为 `0.1.0`；
`/api/ask` 无关查询 → 200 + `refused=true` + `audit.attempts=0`（未调用 LLM）。

**依赖提示**：starlette 1.10 搭配 httpx 0.29 运行验收测试时会打印一条
`StarletteDeprecationWarning`（建议改用 httpx2）。这是测试客户端的弃用提示，
**不影响功能**，当前 20 项测试全部通过；需要消除时再安装 `httpx2`。

## 步骤 13：对话式前端页面用法

```bash
# 启动后端（桩客户端，零费用）；页面由后端同源托管
.venv\Scripts\python.exe -m src.api.server --stub

# 浏览器打开
http://127.0.0.1:8000/

# 验收测试（纯静态检查 + TestClient，不启动浏览器）
.venv\Scripts\python.exe -m unittest tests.test_web_page -v
```

**形态**：单文件 `src/web/index.html`，HTML + CSS + 原生 JS 全在一个文件里，
由 `GET /` 同源返回。**无 npm、无构建、无 CDN、无外部字体**，
整体复制项目文件夹到另一台电脑（任意目录名）即可运行；同源托管也意味着
当前关闭 CORS 的配置正好合适。

**页面区块**：

| 区块 | 作用 |
|---|---|
| 查询区 | 问题输入、角色、返回条数、含废止版本 / 含外院参考开关 |
| 拒答提示 | 醒目标识「资料库中未找到相关规定」，与正常答案分开呈现 |
| 重试耗尽决策框 | 云端调用 3 次仍失败时出现，显示失败原因并提供「再试一次 / 换个问法」两个按钮 |
| 答案区 | 左侧**可编辑 Markdown 文本框**，右侧实时预览；导出前人工确认 |
| 质量折叠区 | 忠实度、保留/剔除论断数、剔除原因、出处；**不混入正文** |
| 导出按钮 | 占位且禁用，步骤 14 接入 |

**安全与渲染**：

- 内置极简 Markdown 渲染器只支持本项目答案固定会用到的结构
  （`##` 标题、`-` 列表、缩进子项、`---` 分割线、行内代码、粗体），
  因为答案由程序按 `claims` 重排生成，结构完全可控，无需引入完整解析库。
- **所有后端文本先 `escapeHtml` 转义再拼 HTML**；即使模型返回里出现
  `<script>` 也只会显示成普通文字，不会被浏览器执行（XSS 防护）。
  测试显式检查页面不含 `eval(` / `document.write` / 任何外链。
- 一问一答，不带 `thread_id`、不用 localStorage，不保存会话历史。

**实测**：`GET /` 返回 200 与完整 HTML；`/api/meta` 返回 `web` 配置；
23 项页面测试通过，全量 **309 项 OK**。

## 步骤 14：Word 导出用法

页面操作：查询 → 核对答案 → 左侧文本框可直接修改 → 勾选「我已核对答案与出处」
→ 点击「导出 Word 到 output/」。**答案一改动，勾选自动失效**，必须重新核对。

```bash
# 直接调接口（不经页面也必须带 confirmed=true）
curl -X POST http://127.0.0.1:8000/api/export -H "Content-Type: application/json" \
  -d '{"markdown":"...","confirmed":true,"query":"..."}'

# 验收测试（临时目录生成 .docx，不污染项目 output/）
.venv\Scripts\python.exe -m unittest tests.test_word_exporter tests.test_api_export -v
```

**三项决策**：

1. **只删出处行**：按 `^\s*-\s*出处：` / `^\s*-\s*依据：` 固定标记与
   「## 未通过引用核验（已剔除）」节过滤；事实、归纳提示、并列冲突、
   免责声明以及**人工补写的任何内容**一律保留。
2. **前后端双校验**：前端勾选才启用按钮；后端 `POST /api/export` 再次检查
   `confirmed`，`false` 返回 422，绕过页面直接调接口也跳不过确认。
3. **只保存到 `output/`**：接口返回 JSON 元数据（相对路径、字节数、省略行数），
   **不返回文件流、不触发浏览器下载**；请到项目 `output/` 目录手动取用。
   响应只给 `output/xxx.docx` 相对路径，不暴露绝对磁盘路径。

**导出内容来源**：前端编辑后的 `answer-edit` 文本框，不是后端原始
`answer_markdown`——这是轻量人工审核（HITL）能真正生效的前提。

## 步骤 21：查看源文件（原件副本）

页面操作：查询后展开「质量信息」，每条出处旁有「查看源文件」按钮 →
点击 → 服务端把原件复制到 `output/source_copies/D-0406.docx` → 返回相对路径提示，
到该项目目录手动取用。**前端永远不会拿到源文件的绝对磁盘路径。**

```bash
# 直接调接口：只传 doc_id，绝不传路径
curl -X POST http://127.0.0.1:8000/api/source -H "Content-Type: application/json" \
  -d '{"doc_id":"D-0406"}'

# 验收测试：临时目录覆盖 4 类攻击，不污染项目 output/
.venv\Scripts\python.exe -m unittest tests.test_source_copy -v
```

**为什么用"复制副本"而非"给路径/下载"**：不暴露 `data/documents/` 的真实目录结构，
同时沿用 Word 导出的"只给相对路径、手动取用"模式。但真正的攻击面不是"用户看到路径"，
而是"用户能否指定复制任意文件"——因此安全逻辑全部在服务端 `src/api/source_copy.py`：

| 校验 | 作用 |
|---|---|
| 只收 `doc_id`，拒收任何路径字段 | 从根上消除任意文件读取；前端正则 `^D-\d{4}-C\d+$` 提取编号 |
| `doc_id` 格式 + 台账白名单 | 必须在 `document_ledger.csv` 登记且唯一，否则拒绝 |
| 解析后路径必须落在 `data/documents/` 内 | 防台账被篡改后用 `../` 跳出目录 |
| 格式硬编码仅 `.docx` / `.pdf` | 安全红线写死在代码，故意不放进 config，防改配置放宽 |
| 角色可见性复核 | 复用检索层 `_role_can_see` 语义，当前角色不可见即拒绝 |
| 副本名只由 `doc_id` 生成 | 不用原始文件名，杜绝二次路径注入 |
| 审计只写元数据 | `output/source_copy_audit.jsonl` 记 doc_id/角色/字节/SHA-256 前 12 位，不写源路径与正文 |

**隔离区文件天然挡在外面**：含真实患者 HIS 截图的 `医嘱查对流程.docx` 被隔离在
`data/patient/_quarantined_docx/`、不在台账 13 份现行文档内，白名单查询这一步即拒绝——
这也是"白名单必须是台账，绝不能是 data 目录下所有文件"的原因，代码注释与测试均已写死。

任一校验失败一律 fail-closed 抛错（HTTP 400/500，只回异常类型与可读提示，不回显内部路径）。

**AIGC 标识与审计**（与交付方式无关的合规项，已保留）：
Word 页脚写入「本内容由 AI 辅助生成，经人工核对；非医嘱，需结合临床判断」，
`core_properties.comments` 写隐式标识；`output/export_audit.jsonl`
追加式记录时间戳、版本号、文件名、字节数、省略行数、query 哈希，
**不写导出正文**。

**实测**（真实 HTTP 服务）：`confirmed=true` → 200，生成 37,676 字节 .docx，
省略 1 行引用，正文含事实与免责声明、不含出处行，AIGC 页脚正确；
`confirmed=false` → 422。

## 步骤 22：登录认证（通路 A 身份门禁地基）

**这一步解决什么问题**：步骤 15 的角色是"服务端全局固定一个"，谁打开页面都是同一个
"护理部主任"——无法区分调用人，因此"主任能查病人数据、护士不能"根本无从谈起。
本步补上登录认证，为后续的病人数据查询（通路 A）建立身份门禁。**制度问答仍然免登录**，
因为 13 份制度对所有角色都可见，不涉及敏感数据。

**首次上线：生成账号（只运行一次）**：

```bash
.venv\Scripts\python.exe scripts/init_accounts.py
```

生成 4 个预置账号，密码只在终端显示一次（**立即保存分发，丢失只能重置**）：

| 用户名 | 角色 | 病人数据权限 |
|---|---|---|
| `director` | 护理部主任 | 可查 |
| `secretary` | 护理部干事 | 可查 |
| `headnurse` | 护士长 | 不可查 |
| `nurse` | 临床护士 | 不可查 |

产物：`config/accounts.json`（密码 PBKDF2 加盐哈希，绝不存明文）、
`config/.env` 追加 `AUTH_SECRET`（令牌签名密钥）。**两者都被 gitignore 排除，不进版本库。**

**安全设计**（`src/api/auth.py`，纯标准库，无新依赖）：

| 机制 | 实现 | 防什么 |
|---|---|---|
| 密码哈希 | PBKDF2-HMAC-SHA256 + 每账号独立随机盐，210000 次迭代 | 账号文件泄露也无法直接读出密码 |
| 常量时间比较 | `hmac.compare_digest` 校验密码与令牌签名 | 时序攻击推断哈希前缀 |
| 令牌签名 | HMAC-SHA256，负载含 sub/role/iat/exp，密钥取自 `AUTH_SECRET` | 篡改角色或身份即签名失败 |
| 令牌有效期 | 8 小时；前端只存会话存储（关闭标签页失效） | 令牌被截获后长期滥用、长期落盘 |
| 角色来自服务端 | 账号文件签发，前端无法自选；数据权限只给主任/干事 | 改前端提权 |
| 失败不降级 | 账号文件缺失/损坏、密钥缺失、令牌非法一律抛错或判未登录 | 静默放行 |

**实测**（真实 HTTP 服务，桩模式）：主任登录 200 且 `can_read_data=true` →
访问 `/api/data/status` 返回 200；护士登录 → 同端点 403「当前角色无权访问病人数据」；
错密码 → 401「用户名或密码错误」；无令牌 → 401；`/api/ask` 免登录照常返回答案。
全量 513 项测试通过（认证模块 15 项 + 门禁 API 6 项等）。

**当前边界**：病人数据查询与表格生成（阶段 2/3）尚未开发，数据区目前只显示锁定状态；
`/api/data/status` 的 `available=false` 如实标注这一事实。等真实患者 Excel 到位后，
按"数据导入 → 查询筛选 → 出表格 → 门禁接入"顺序完成。

## 步骤 15：权限控制用法（服务端固定角色）

**这一步解决什么问题**：步骤 8 的 `role_allowed()` 在角色为空时**全部放行**。
如果角色由前端下拉框提交，任何人只要不选角色（或直接调 API 不传 `role`），
就能绕过 `visible_roles` 看到本不该看到的文档。因此角色改为**服务端固定**。

| 项 | 落地 |
|---|---|
| 角色来源 | `config/.env` 的 `CURRENT_ROLE` 优先；未填则用 `config.yaml` 的 `permissions.default_role`（当前为「护理部主任」） |
| 允许集合 | 护理部主任 / 护理部干事 / 护士长 / 临床护士，四个角色，写在 `config.yaml` |
| 前端 | 删除 `<select id="role">`，改为只读 `id="current-role"`，从 `/api/meta` 读取并显示角色与来源 |
| 请求体 | `AskRequest` 不再有 `role` 字段；旧前端若仍传 `role`，pydantic 直接忽略 |
| 响应 | `/api/ask` 返回 `role_used`；`/api/health` 与 `/api/meta` 返回 `current_role`、`role_source` |
| 失败策略 | 角色为空、空白或不在允许集合 → `ValueError`，**服务拒绝启动**，绝不降级成「无角色」 |

**切换角色**（只能改本机配置，页面改不了）：

```bash
# 编辑 config/.env，加入一行；留空则回落到 config.yaml 默认值
CURRENT_ROLE=护士长

# 验收测试（不联网、不需要 Key）
.venv\Scripts\python.exe -m unittest tests.test_permissions -v
```

**范围边界**：本步只做「文档可见权限」（`visible_roles`）。
「患者数据范围权限」（如护士长只看本科室）依赖通路 A 的结构化数据计算，
按用户决策**留到通路 A 实施**，本步不搭空架子；`/api/meta` 用
`patient_data_scope_control: "deferred_to_track_a"` 显式标记。

**实测**（真实索引 + 真实 HTTP 服务，桩客户端零费用）：

- 同一查询下，护理部主任可见 `D-0088`、`D-0201`；临床护士只见 `D-0088`
  （`D-0201` 的 `visible_roles` 不含临床护士），过滤确实生效。
- `/api/health`：`role = 护理部主任`，`source = config_default`；
  `/api/meta`：四个允许角色齐全；页面无角色下拉框。
- 请求体故意塞入 `"role": "临床护士"` → `/api/ask` 返回 `role_used = 护理部主任`，
  客户端无法越权；`faithfulness = 1.0`，拒答/导出等原有行为未受影响。

**遗留约束**：`config/.env` 不入库。整体迁移到新电脑时若未一并带走 `.env`，
角色会静默回落到 `config.yaml` 的默认值（当前权限更高）。
`/api/health` 的 `role_source` 与页面显示已能提示这一点，但**迁移后应主动核对角色**。

## 步骤 16：批量评测与模拟基线用法

**一句话结论**：这一步把评测**自动化链路**跑通了，但产出的数字是
**模拟基线（非正式基线）**，不能当成系统质量结论。正式基线仍需真实护理制度
文档与真实云端生成结果。

```bash
# 跑批量评测（零真实云端调用、零费用）
.venv\Scripts\python.exe -m tests.run_eval

# 只评检索层，跳过生成链路探针
.venv\Scripts\python.exe -m tests.run_eval --no-generation

# 指定报告路径
.venv\Scripts\python.exe -m tests.run_eval --output output/my_baseline.json

# 验收测试（注入假检索器，不加载索引/模型、不联网）
.venv\Scripts\python.exe -m unittest tests.test_run_eval tests.test_eval -v
```

**题目集**：`tests/questions.json` 从 30 题扩到 50 题。
1–30 仍是 `patient_data` 轨；新增 31–50 为 `document_rag` 轨
（semantic 6 / exact 5 / conflict 3 / no_answer 4 / outdated 2）。
题目带 `eval_options`（检索开关白名单）、`checks`、`forbidden_doc_ids`
三个可选字段，用来验证版本、外院、权限、冲突提示等程序性边界。

**运行器做了什么**：

1. 只执行 20 道制度题；30 道患者数据题因**通路 A 结构化计算尚未实施**，
   显式跳过、不计分，绝不造桩答案凑分数。
2. 同一批题跑两遍：启用 / 跳过本地 Rerank，输出命中率与**排序类指标**
   （top1 命中率、MRR、平均名次、逐题名次变化）。
3. 生成侧用 `EvidenceStub`（从本次实际检索证据取连续原文构造答案），
   验证引用一致性校验与正文重排链路；**零真实云端调用、零 API 费用**。
   原 `StubLLM` 固定引用 `D-0088-C007`，实测会导致每题引用对不上而全部
   触发 fail-closed 假拒答，因此本步不采用它做基线。
4. 程序性检查：废止版不外泄、外院参考不混入、角色可见性、冲突并列提示、
   滞后提示不误报、指定 doc_id 不出现。

**实测结果**（教学虚构文档，2026-12-09）：

| 指标 | 启用 Rerank | 跳过 Rerank | 说明 |
|---|---|---|---|
| 条款级命中率 | 0.9167 | 0.9167 | 差值 0，符合「只改顺序不新增内容」的边界 |
| top1 命中率 | 0.8333 | 0.6667 | 排序收益开始显现 |
| MRR | 0.8611 | 0.7431 | **+0.118**，2 题名次提升、0 题下降 |
| 命中题平均名次 | 1.1818 | 1.6364 | 越小越好 |

其他：无答案识别率 **0.25**（修复前基线，4 道库外题只拒答 1 道；步骤 17 已提升到 **1.0**）、
冲突并列呈现率 1.0、六项程序性检查全部通过、生成链路探针 18/18 通过引用校验。

**三个不能当真的地方**：

1. 5 份文档全是教学虚构内容，且 4 份 Word **正文完全同质**；条款级命中率
   可测，但文档级排序质量、真实制度覆盖度都测不了。
2. 相似度阈值固定 0.5，对中文短句偏松。库外问题「绩效奖金」0.5102、
   「化疗药物外渗」0.5476 都越过阈值没被拒答——**无答案识别率 0.25 是
   系统真实缺口，不是评测脚本出错**。
3. 生成侧是确定性桩，`faithfulness` 恒为 1.0，只证明引用校验链路可用，
   **不代表真实模型忠实度**；`answer_keyword_coverage` 为 `None`（未测）。

**另发现一个工程约束（已在步骤 17 修复）**：检索阶段原先先按 `top_k=5`
截断，Rerank 只能在这 5 条内改顺序；步骤 17 已改为「召回 10 条、重排后截 5 条」，
并把重排模型改为进程级缓存。

**报告**：写到 `output/eval_baseline_<时间戳>.json`，含 `limitations`
全文与逐题明细；`output/` 不入库。

## 步骤 17：工程优化、迁移运维与真实资料接入

### 一键启动

| 操作 | 命令 | 说明 |
|---|---|---|
| 双击 / 默认 | `scripts\start.bat` | **桩模式**：零真实云端调用、零费用；答案由本次检索证据动态构造，仅用于验证链路，不代表模型质量 |
| 真实模型 | `scripts\start.bat --real` | 需先在 `config/.env` 填入真实 `DEEPSEEK_API_KEY` 与 `AUTH_SECRET`，会产生 API 费用 |
| 打开页面 | 浏览器访问 `http://127.0.0.1:8000/` | 端口由 `config.yaml` 的 `api.port` 控制 |

脚本会先检查 `.venv` 是否存在，缺失时给出创建命令并停下，不会静默失败。

### 本步修好的两个缺口

1. **复合拒答判据**（`src/retrieval/refusal.py`）：实测合法查询最高相似度
   0.598–0.767、库外查询 0.257–0.583，单一标量阈值 0.5 分不开。
   现改为三分区——`>= 0.59` 直接放行；`< 0.35` 直接拒答（连 BM25 都不跑）；
   中间带必须同时满足「BM25 命中数 >= 10」且「BM25 最高分 >= 7.0」才以
   关键词强证据放行（3.0/4 是步骤 18 教学文档时代的旧值，真实语料重标定后已收紧）。
   相对分差因模拟文档正文同质几乎全为 0，无区分度，
   故**未纳入判据**。参数在 `config.yaml` 的 `retrieval.refusal`，换真实文档后须重新标定。
   回归结果：无答案识别率 **0.25 → 1.0**，合法查询未被新增误伤。
2. **召回与重排编排**（`src/retrieval/pipeline.py`）：原先先截 5 条再重排，
   重排模型无法把第 6–10 名提上来。现统一为「召回 `recall_k=10` →
   Rerank → 截到 `top_k=5`」，API 与批量评测共用 `resolve_k()` 保证口径一致；
   0.57GB 重排模型改为进程级缓存，不再每次请求重新加载。
   Rerank 排序收益维持 **MRR +0.118**。

另：题 42 在证据窗口 5 条时历史版本被重排挤出、冲突提示不触发，
已显式设 `top_k=8`；这印证了「证据窗口宽度会影响多版本冲突检测」。

### 收尾时补修的三处一致性问题

1. **`--stub` 改用证据感知桩**（`src/generation/evidence_stub.py`）。收尾 HTTP
   冒烟时发现：`StubLLM` 固定引用 `D-0088-C007`，而「召回 10 → 重排 → 截 5」
   常把该 chunk 挤出证据窗口，两条论断被全部剔除后触发 fail-closed 拒答。
   实测 15 道可生成制度题中 **11 道（73%）被误拒答**，新桩为 **0 道**。
   `EvidenceAwareStub` 从 Prompt 的第 1 条证据块动态取 `chunk_id` 与连续原文，
   因此任何通过检索的查询都能走通全链路；解析不到证据时返回空 claims，
   仍由生成层拒答，绝不编造引用。
   > 解析上有两个坑已用回归测试锁住：Prompt 模板**首行本身写着「【资料片段】」**，
   > 不能用该标记切上下文；真实 chunk 正文 29/29 含换行，取词必须
   > 跳过空行且**不 strip**（strip 会破坏「quote 是原文连续子串」校验）。
2. **桩客户端统一识别**（`is_stub_client()`）。原先用 `isinstance(x, StubLLM)`
   硬判定，新增桩后审计日志会把桩调用误记成真实云端调用。现改为类属性
   `is_stub` 标记，`StubLLM` / `EvidenceStub` / `EvidenceAwareStub` 三者统一；
   `/api/health`、`/api/meta` 的 `llm_mode` 也以同一判定为准。
3. **判据信号与拒答文案**。原先 `zone` 只在返回体顶层、没进 `stats`，
   排障看不出落在哪个判据区；且 `refusal_text` 硬写「最高相似度 X **低于**阈值 Y」，
   在中间带拒答时会输出数值上不成立的结论（实测 `0.5086 低于阈值 0.5`）。
   现把 `zone` / `refuse` 并入 `stats["refusal_signals"]` 并在拒答返回体同步暴露，
   文案改为只陈述数值、不做隐含比较判断。

**真实 HTTP 冒烟**（`strict=True` 启动，动态端口）：`llm_mode=stub`、
合法查询 `refused=false / claims=1 / faithfulness=1.0 / audit.stub=true`、
库外查询 `refused=true`（判据区 `weak`）、Word 导出成功且只删 1 行出处。

### 整目录迁移到另一台电脑

| 类别 | 内容 |
|---|---|
| **必须带走** | `config/.env`（含 `DEID_SALT`、`CURRENT_ROLE`、`DEEPSEEK_API_KEY`）、`config/config.yaml`、`metadata/document_ledger.csv`、`data/documents/`、`data/processed/`、`data/index/`、`src/`、`tests/`、`config/prompts/` |
| **建议带走** | `output/`（历史导出 Word、审计日志、评测基线报告）、`data/models/`（约 0.66GB 本地模型缓存，不带则首次启动重新下载） |
| **不要带走** | `.venv/`（新机器重建）、`.git/`（可选）、`__pycache__/` |

新机器操作顺序：

```bash
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
.venv\Scripts\python.exe health_check.py
.venv\Scripts\python.exe -m unittest discover -s tests
scripts\start.bat
```

⚠️ **迁移后第一件事**：打开 `/api/health` 核对 `current_role` 与 `role_source`。
`config/.env` 不入库，若没带走，`CURRENT_ROLE` 会回落到 `config.yaml` 的
默认值（当前为**权限最高**的护理部主任），文档可见范围会悄悄变大。

**DEID_SALT 备份**：它是 `config/.env` 里 64 位十六进制字符串，用带盐 HMAC
把住院号映射成匿名 ID。盐一旦变更或丢失，所有历史匿名 ID 都无法重算，
跨批次数据也无法关联。请抄录到离线介质或密码管理器；**不要**提交 Git、
不要发邮件、不要截图存网盘。迁移后用 `health_check.py` 确认能读到即可
（脚本只报「是否配置」，不打印盐值）。

### 常见故障排查

| 症状 | 原因 | 处理 |
|---|---|---|
| 启动即报「启动自检未通过」 | 缺索引 / 台账 / Prompt 模板 / 页面 | 按报错列出的文件补齐；排查时可临时加 `--no-strict` |
| 查询返回 503「云端 API 未配置」 | 用了真实模式但 Key 仍是占位符 | 填 `DEEPSEEK_API_KEY`，或改用默认 `scripts\start.bat` 桩模式 |
| 页面显示「版本信息获取失败」 | 服务未启动 / 端口被占用 | 确认 8000 端口；必要时改 `config.yaml` 的 `api.port` |
| 答案只有一条、且以「（证据桩）」开头 | 桩模式用首条证据原文构造合规 JSON | 正常现象；它只验证引用校验→正文重排链路，要真实答案须填 Key 并用 `--real` |
| 桩模式下合法问题也全部拒答 | 曾因 `StubLLM` 固定引用 `D-0088-C007`、而该 chunk 不在本次证据中，被逐条剔除后 fail-closed | 步骤 17 已改用 `EvidenceAwareStub`；若重现，检查 `--stub` 是否被改回固定引用桩 |
| 换电脑后角色变成护理部主任 | `.env` 未带走 | 重新设置 `CURRENT_ROLE`，核对 `/api/health` |
| 换真实文档后几乎全部拒答 / 全部放行 | 复合判据参数按教学虚构文档标定 | 重跑 `tests.run_eval`，重新标定 `retrieval.refusal.*` |
| 「高危患者的 Braden 评分阈值」等压疮题被拒答 | **正确行为，非 bug**：教学压疮文档 `D-0088` 早已移出索引，库内 13 份现行制度里没有任何压疮/Braden 文档；实际召回的是 DVT 文档（无关）。题库第 45 题已标注 `should_refuse=true` | 不要放宽判据——放行会让模型拿 DVT 文档编造 Braden 答案（幻觉）。如需该类问题可答，须先导入本院真实压疮制度并重建索引、重标定 |
| 索引读不到 | `data/index/` 未带走或中文路径问题 | 按下方命令链重建索引 |
| 首次启动很慢 | 本地模型缓存未带走 | 等待下载完成，或复制 `data/models/` |

### 真实制度文档接入流程（步骤 18 已导入两批，共 13 份）

**当前实际状态**：`data/documents/` 已导入 13 份真实文档 / 212 chunk——
- 批次 1：同一制度族的 2 个版本（1 份 v1 废止 / 1 份 v2 现行），用于验证版本冲突并列呈现。
- 批次 2：11 份，各占独立制度族，覆盖绩效、设备报警设置、护士长职责、垂直管理、
  岗位管理、技术操作规范、病例讨论、重点环节应急等院内制度类别。
  具体标题、原始文件名与校验值只记在本地台账（不入库），此处不逐条列出。
  台账 13 行：12 份现行 + 1 份废止。5 份教学文档移到 `data/_teaching_samples/`，
  非制度文件移到 `data/_non_rag/`，两者均已被 `.gitignore` 排除。

**批次 2 合规处置（重要）**：
1. `医嘱查对流程.docx` 的 6 张配图实为 HIS 系统截图，含真实患者姓名、床号、
   医嘱号与执行护士（山东省千佛山医院，2022-10）。判定为**通路 A 患者数据**，
   已整体隔离到 `data/patient/_quarantined_docx/`，**永不入索引、不上云**。
   解析器只读段落与表格、从不 OCR 图片，故这批图片原本也不产生检索文本。
2. `护士长手册.docx` 正文（病房护士长职责九条）本就在文字层，19 张图只是翻拍；
   删去 2 行噪音（Word 菜单栏误入文字、个人感想）生成 `_清洗版`，原件备份。
3. `护理垂直管理.docx` 正文为 OCR 乱码，按用户逐项确认的校对稿修正 18 处
   （含政策引文年份 2016-2020、三级体系、绩效维度等）生成 `_校正版`，原件备份。
   **该校正版含推测成分，政策引文须人工对照官方文件复核。**
4. 3 份外院抬头文档（峰峰总医院城市医疗集团 2 份、山东第一医科大学第一附属医院
   1 份）按用户拍板视为本院制度正常入库；后者与前者的山东省千佛山医院为同一机构
   两个名称，已确认。

**接入时发现并修复的缺陷**：
1. 切分脚本用 `glob("*.json")` 读全部解析产物，教学文档移走后其旧 JSON 残留，
   导致首次重切分产出 7 份 / 119 chunk（含已删除文档）。已清理残留后重做，
   最终为 2 份 / 90 chunk。**后续批量导入时务必先清空 `data/processed/parsed/`。**
2. 3 个验收测试的 `setUpModule` 会用虚构文档覆盖真实 `data/documents/`，
   本次因原件只读才侥幸未覆盖。已改造 `tests/fixtures/sample_env.py`，
   全部在临时目录生成，真实文档零触碰。

**判据重标定结论**：旧 BM25 复合判据在真实语料上，20 道库外题仅拒答 8 道
（40%），通用词触发"关键词救援"是主因。实测 Rerank cross-encoder 分数
区分度显著更高（正例中位数 +1.764，负例中位数 -3.058），故新增
`rerank.refusal`（`enabled=true`, `min_score=-1.7`），在 Rerank 后做二次拒答。
端到端复测 40 条实测 **95%**（TP19/FN1/TN19/FP1）；随后把前置 BM25 门槛
从 `3.0/4` 调严到 `7.0/10`，堵住"护士招聘面试流程"这类靠通用词绕过 Rerank
的漏洞（前置负例拒答率 35%→85%，正例 20/20 全保留）。两层防线：
前置判据快速拦截 + Rerank 二次拒答兜底。

**批次 2 跨批重标定**：13 份文档 / 212 chunk 上另取 40 条样本（20 正 + 20 负），
正例 rerank 中位数 **+4.069**（最小 +0.552，较批次 1 的 +1.764 显著上移），
负例中位数 −2.015。批次 2 单看最优阈值 0.2（97.5%），但会误拒批次 1 的
「复核时间」题（−0.708）。跨批验证后取 **−1.0**：保留批次 1 正例 15/15、
批次 2 正例 20/20，批次 2 负例拒答 18/20（95%）。两道边界负例
（护士招聘面试流程 0.107 / 血液透析血管通路 0.848）在 −1.0 下误放行，
属已选阈值的已知代价，评测报告如实标注，不通过挑题粉饰。
题库同步扩至 69 题（1–30 通路 A、31–49 DVT、50–64 新文档、65–69 库外负例）；
原第 45 题「绩效奖金怎么计算」因导入绩效方案后从库外变库内，已删除。

**后续批次流程**（与新文档导入相同）：

1. **放文件**：把 `.docx` 或**带文字层的** `.pdf` 放进 `data/documents/`；
   外院资料放 `data/documents/外院参考/`。扫描件 PDF 无文字层会显式报错，
   需先 OCR 或换电子版。
2. **登台账**：在 `metadata/document_ledger.csv` 补齐 14 字段。
   `family_id` 把同一制度的不同版本归到一族；同一族**最多 1 份「现行」**；
   外院参考必须写 `source`；`visible_roles` 用分号分隔；
   `review_date` 填最近复核日期（季度滞后提示依赖它）。
3. **预检（只读）**：
   `.venv\Scripts\python.exe scripts\check_ingest.py`
   检查台账契约、文件是否登记、同族版本冲突、并打印 SHA-256 供回填 `checksum`。
   该脚本**不写任何文件**；有 ERROR 时退出码为 1，须先修正。
4. **重建链路**（按顺序，全部本地、不联网）：
   ```bash
   .venv\Scripts\python.exe -m src.ingest.document_parser
   .venv\Scripts\python.exe -m src.ingest.chunker
   .venv\Scripts\python.exe -m src.retrieval.build_index
   .venv\Scripts\python.exe -m tests.run_eval
   ```
5. **重新标定**：`retrieval.refusal.high_similarity`、`bm25_min_score`、
   `recall_k` 目前基于教学虚构文档标定，真实文档分布不同，必须重跑评测后调整。
6. **换题目**：现有 31–50 题基于虚构文档，导入真实制度后应重写 `expected_source`
   与标准答案，否则分数无意义。
7. **正式基线**：配置真实 `DEEPSEEK_API_KEY` 后，用 `start.bat --real`
   做端到端真实生成评测；在此之前所有报告都是模拟基线。

## 目录结构

```
config/      配置（含 nursing_terms.txt 术语词典、prompts/ 外置模板）
data/
  patient/   通路A：患者数据，只在本地
  documents/ 通路B：制度文档原件（含外院参考/ 子目录）
  processed/ 清洗后中间产物
    parsed/  步骤5 输出的 <doc_id>.json
    chunks/ 步骤6 输出的 chunks.json
  index/     步骤7 双索引（faiss.index / chunk_ids.json / bm25_corpus.json / index_meta.json）
  models/    本地模型缓存：BGE Embedding 约 90MB + Rerank 约 0.57GB（不入库）
metadata/    制度元数据台账：真实台账不入库，只放脱敏模板 document_ledger.example.csv
src/         源代码（generation/ 步骤 10–11 生成层；api/ 步骤 12 后端 + 步骤 15 permissions.py；web/ 步骤 13 单文件页面）
tests/       评测脚本、69 题黄金测试集、批量运行器 run_eval.py、验收测试
output/      导出的 Word + 调用/导出审计日志 + 评测基线报告（均不入库）
```

## 安全红线

1. `data/patient/` 中的任何数据不得上传云端
2. 真实 API 密钥不得提交到版本库
3. 制度文档原件、解析产物、chunk、双索引与模型缓存均不得入库（`.gitignore` 已排除）
4. 制度文档的版本状态以元数据台账为准，检索默认只返回现行版
5. 解析层不得改写正文数值；任何"看似没内容"的文档必须显式报错而非静默跳过
6. 检索证据不足时必须拒答，不得调用云端模型凭通用知识补全
7. 任何发往云端的文本必须先通过数据出口硬校验；问题或证据命中禁送模式即抛错，不得降级为告警
8. 步骤 10 只组装 Prompt 不发送；`should_call_llm=True` 不等于已经调用
9. 云端调用前必须过生成准入闸；模型正文不得直接使用，只采用逐条校验后的 claims 重排
10. API 响应不得回显堆栈、内部路径或密钥；业务拒答用 200 + `refused=true`，不伪装成系统错误
11. 角色只能由服务端固定，前端不得提交或自选；角色为空/非法时拒绝启动，绝不以空角色放行全部文档
12. 评测报告必须标注「模拟基线 / 非正式基线」；不得用桩答案构造的分数冒充真实质量结论，未执行的题目要显式跳过而非补 0 分
13. 桩客户端必须在审计里标 `stub=true`，不得冒充真实云端调用；拒答文案只陈述实测数值，不得输出与判据不符的比较结论
14. 测试一律在临时目录生成模拟文档与产物，**严禁读写 `data/documents/` 与真实台账**；导入真实文档后，任何测试都不得用虚构内容覆盖原件
15. `data/_teaching_samples/` 与 `data/_non_rag/` 已加入 `.gitignore`，内部文档（含视频）不得入库
16. 含真实患者标识符的文档（如 HIS 系统截图）一律视为通路 A，隔离到
    `data/patient/_quarantined_docx/`，**不得解析、不得入索引、不得上云**；
    解析器不 OCR 图片，勿以"删图留字"绕过该红线
17. OCR 校正版制度文档必须在台账与 README 标注"含推测成分、待人工复核"；
    政策引文年份与措辞须对照官方文件核对后方可作为正式依据

详细决策见 `护理部RAG项目规划.md`。

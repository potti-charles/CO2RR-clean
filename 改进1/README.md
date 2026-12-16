# 改进1：DeepSeek-first 文献 Markdown 入库

本目录是独立实现，不修改 `CO2RR-clean` 或 `改进/` 里的任何源文件。输入是“文献 + SI”转成的 Markdown（标题层级、表格/图块、锚点、SI 都保留），输出是 chunk、标签、事实和可检索索引。

核心取舍：

- 入库是一次性成本，所以语义工作交给 DeepSeek API（默认 `deepseek-flash`）。
- 代码只做确定性的事：解析 Markdown、给 block 编号、校验覆盖、校验 quote、写入文件、建 SQLite/FTS5 索引。
- LLM 只做判断，不生成 chunk 原文、不生成字符偏移、不写代码。chunk 的内容由代码按 block_id 还原。
- 当前不依赖任何 embedding / 领域微调模型 / reranker，也没有接入现有 RAG 问答流程。

## 目录

```text
改进1/
├── README.md
├── requirements.txt
├── .env.example
├── prompts/
│   ├── document_profile.txt     # 判断论文的 evidence streams 和论文类型
│   └── section_extract.txt      # 真正的 chunk + label + facts 提示词
├── kb/
│   ├── cli.py                   # ingest / index / search
│   ├── config.py                # .env 和 Settings
│   ├── llm.py                   # DeepSeek API 调用、重试、JSON 解析
│   ├── markdown_parser.py       # Markdown → 章节树 + 原子 block
│   ├── pipeline.py              # profile → section 提取 → 校验 → 保存
│   ├── index.py                 # SQLite + FTS5 + facet/facts
│   ├── search.py                # 最小检索调试
│   └── prompts.py               # 提示词渲染和版本哈希
└── out/                         # 运行时生成（首轮测试后会创建）
    ├── docs/<doc_id>.json       # 每篇成功文档的完整结果
    ├── failures/<doc_id>.json   # 失败文档及 traceback
    ├── issues.jsonl             # 合并后的 issue 报告
    ├── manifest.json            # ingest 统计
    ├── chunks.jsonl             # index 生成的扁平 chunk
    ├── index.sqlite             # SQLite + FTS5
    └── index_manifest.json
```

## 运行

使用项目现有虚拟环境；`改进1` 本身不新增第三方依赖（只用 Python 3.10+ 标准库）。

API key 直接复用 `C:\Users\61888\Desktop\CO2RR-clean\.env` 里的 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL`。也可以复制 `.env.example` 为 `改进1/.env`。环境变量优先于 `.env`。默认模型是 `deepseek-flash`。

```powershell
cd C:\Users\61888\Desktop\CO2RR-clean\改进1

# 先处理 1 篇看结果（建议首测这样做）
..\.venv\Scripts\python.exe -m kb ingest --input "..\改进\out" --out out --limit 1

# 全量入库
..\.venv\Scripts\python.exe -m kb ingest --input "..\改进\out" --out out

# 从 out/docs 构建索引（不调用 API）
..\.venv\Scripts\python.exe -m kb index --out out

# 最小检索调试（不是最终 RAG 查询器）
..\.venv\Scripts\python.exe -m kb search "Cu(111) CO dimerization barrier" --out out --top 8
..\.venv\Scripts\python.exe -m kb search "MEA ethylene selectivity" --out out --stream experimental
..\.venv\Scripts\python.exe -m kb search "Cu(111)" --out out --facet "method.functional=PBE"
```

`--input` 可以是单个 `.md` 或目录（递归查找 `.md`）。常用参数：

- `--limit N`：本次最多处理 N 篇；
- `--force`：忽略已有成功结果强制重跑；
- `--max-chars-per-call`：每个 section 请求的 block 总字符数上限，默认 30000；
- `--model`、`--base-url`、`--timeout`、`--max-tokens` 可覆盖默认配置。

## 处理流程

1. **确定性解析**  
   `markdown_parser.py` 把 Markdown 拆成：
   - 标题树和 `section_path`；
   - 段落、列表、独立表格；
   - 由 `<a id="...">` 开始的图/表块（anchor + 标题 + 图注/表注 + 文字替代/表格说明 + 表格行）；
   - 每个 block 有稳定 `block_id`（`b1`、`b2`...）。  
   一个 anchor 块整体作为一个 block，LLM 不能把它拆成两个 chunk。

2. **`document_profile` 调用（每篇 1 次）**  
   输入是标题、章节标题和每节约 400 字预览。DeepSeek 返回 `paper_type`、`streams`（`experimental` / `computational` / `review`，可多选）、置信度、features、issues。  
   这一步专门用于识别“只有 DFT、没有实验”的论文，避免后面强制套实验模板。如果遇到当前结构没覆盖的论文，issues 会带 `UNCOVERED_STRUCTURE`。

3. **`section_extract` 调用（每个章节批次 1 次）**  
   输入是 `section_path`、当前 blocks 和整个 `section_extract.txt` 提示词。DeepSeek 一次返回：
   - `chunks`：每个 chunk 是连续的 block_id 列表 + stream + aspect + title；
   - `about` / `mentions`：主要对象和顺带提到的实体；
   - `facets`：见下文；
   - `model` / `method`：计算论文的模型和方法字段；
   - `evidence_level`；
   - `facts`：数值/条件/主张 + 必须逐字出现的 `quote`；
   - `issues`。  
   
   prompt 里明确支持 `experimental`、`computational`、`research` 中的 background、混合论文的 `bridge`，以及 `review`。它要求所有 blocks 必须按顺序且恰好覆盖一次。

4. **代码校验**
   - block 覆盖：flatten 后的 block_id 必须严格等于输入 block_id 顺序，否则重试一次（把错误回传给 DeepSeek）；再失败就写 failures，不保存半成品；
   - stream 必须是该论文允许的值；
   - `facts.quote` 必须能在对应 chunk 原文中找到（NFKC + 空白归一化；找不到就丢弃该 fact 并写 `QUOTE_NOT_FOUND` issue）；
   - JSON 解析失败、输出截断、API 失败都会进 failure 文件，不会静默当成功。

5. **写出**  
   - `out/docs/<doc_id>.json`：完整 profile、sections（含原 section 文本）、chunks、issues、meta；
   - `out/failures/<doc_id>.json`：错误和 traceback；
   - `out/issues.jsonl`：所有成功/失败文档的 issue 汇总；
   - `out/manifest.json`：本次运行统计、版本、失败列表。

## 标签与输出结构

每个 chunk 基本结构：

```json
{
  "chunk_id": "P07::ch0004",
  "doc_id": "P07",
  "section_id": "s4",
  "section_path": ["Results and discussion", "Reaction pathway"],
  "section_heading": "Reaction pathway",
  "order_index": 3,
  "block_ids": ["b2", "b3"],
  "stream": "computational",
  "aspect": "reaction_pathway",
  "title": "Cu(211) 上 CO 二聚的能垒",
  "text": "原始 chunk 原文（代码拼接，不改写）",
  "about": ["Cu(211)"],
  "mentions": [],
  "facets": {
    "material_family": ["Cu基"],
    "metal_center": ["Cu"],
    "product": ["C2+"],
    "bottleneck": ["C-C偶联"],
    "method_computational": ["DFT"]
  },
  "model": {
    "facet": "Cu(211)",
    "adsorbates": ["*CO"],
    "other": ""
  },
  "method": {
    "code": "VASP",
    "functional": "PBE",
    "dispersion": "D3",
    "solvation": "implicit"
  },
  "evidence_level": "this_work_computational",
  "uncertain": false,
  "facts": [
    {
      "kind": "computational",
      "name": "E_a",
      "value": 0.72,
      "unit": "eV",
      "subject": "*CO + *CO on Cu(211)",
      "conditions": "PBE-D3, 1/4 ML, implicit solvent",
      "quote": "本 chunk 中逐字出现的原文片段"
    }
  ]
}
```

受控 facet 包括材料家族、金属中心、组成、活性位尺度、形貌、调控策略、产物、电解液、器件、操作窗口、CO₂ 来源、机理/瓶颈、实验方法、计算方法、模拟环境、描述符、应用尺度、综述主线、衍生方式、反应边界。完整取值在 `prompts/section_extract.txt`。

`experimental` 论文主要填 `performance` / `synthesis` / `characterization` / `mechanism_experimental` 等 aspect 和实验 facet；`computational` 论文主要填 `computational_method`、`model_setup`、`electronic_structure`、`adsorption`、`reaction_pathway`、`descriptor_scaling`、`method_sensitivity` 等 aspect，以及 `model` / `method` 字段。`review` / background 单独标注，不会混成 primary data。

## 索引设计

`index` 命令不调用 API，只读取 `out/docs/*.json`。SQLite 表：

- `documents`：论文级元数据和 profile；
- `sections`：父级小节（保留 section_path 和原文，用于后续父级扩展）；
- `chunks`：子级证据单元（原文、标签、facts、block_ids）；
- `facet_values`：把每个 chunk 的 `about`、`mentions`、facet、model/method 展开成 `(chunk_id, field, value)`，用于过滤；
- `facts`：数值事实，保留 `value_num`、`value_text`、单位、主体、条件、quote；
- `issues`：入库异常；
- `chunks_fts`：FTS5 全文索引，字段 `title`（论文标题 + chunk 标题 + 章节路径）、`body`（chunk 原文）、`labels`（标签值拼接）。

检索设计（后续接 RAG 时使用；当前 `search` 只实现了最简版本）：

```text
用户问题
  → DeepSeek 解析：stream/aspect、about、facet 过滤、数值约束、关键词（当前未实现）
  → 高置信度 facet 硬过滤 + 不稳定字段软加权
  → FTS5 BM25（title/labels/body）
  → facts SQL（value_num、unit、subject、conditions）
  → 合并去重，取 top-k
  → 按 doc_id + section_id 回查 sections 做父级/相邻扩展
  → 交给生成模型；引用 chunk_id / doc_id / section_path / quote
```

当前 `search` 只做 FTS5 + `--stream` + `--facet` 过滤，用于检查入库结果；查询理解和最终 RAG 集成明确不在本目录范围内。

FTS5 的 tokenizer 是 `unicode61 remove_diacritics 2`。英文/化学式检索是主场景；中文 query 若 FTS 没命中，`search` 会退回 `LIKE`。这只是一个调试索引，不是完整检索系统。

## 提示词迭代

`prompt_version()` 会自动对提示词内容和模型名做哈希，并写入 `pipeline_version`。所以：

- 改 `prompts/*.txt` 后 `pipeline_version` 会变化，原有缓存失效；重跑 `ingest` 会重新处理文档；
- 只改代码、不改提示词时，用 `--force` 重跑；
- 运行失败或模型返回 issue 时，先看 `out/issues.jsonl` / `out/failures/*.json` / `out/docs/*.json`；
- 需要“DeepSeek 发现新结构就通知我”的闭环时，看 issue 的 `code`：
  - `UNCOVERED_STRUCTURE`：profile 发现未覆盖的论文结构（例如一开始没有 DFT 模板）；
  - `UNKNOWN_FACET_VALUE`：标签词不在受控值中；
  - `UNCOVERED_ASPECT`：现有 aspect 无法归类；
  - `QUOTE_NOT_FOUND` / `QUOTE_MISSING`：模型抽取的事实无法在原文定位；
  - `LOW_CONFIDENCE`、`MIXED_STREAM`；
  - 失败文档还会进入 `DOC_FAILED`。

处理方式是：改 `prompts/section_extract.txt` 或 `document_profile.txt`；必要时改 `markdown_parser.py` / `pipeline.py`；重跑并观察 issue 数量是否下降。`pipeline_version` 会记录 prompt/model 版本，`manifest.json` 会记录统计。

## 已知边界

- `document_profile` 只看章节标题和每节约 400 字预览；极少数结构异常论文可能需要人工看 profile issue。
- 一个 block 必须整体进入一个 chunk；超长单 block（特别大的 SI 表格）可能单独成 chunk，必要时调 `--max-chars-per-call` 或后续增加表格行级切分。
- 表格/图块按生成的 Markdown 约定识别：`<a id="...">` + 后续 `**图/表...**`、`**图注/表注**`、`**文字替代/表格说明**`、表格行。格式明显不同的 Markdown 会退回普通段落。
- 失败/异常不会自动修改提示词或代码；模型只提议，人决定。
- 当前没有 embedding、没有向量库、没有 rerank，也没有接现有 `co2rr_knowledge_query.py`。

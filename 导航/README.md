# 导航：指导性摘要索引 + 章节树追问

本目录把已经讨论确定的三阶段检索落地为可运行的 Python 包：

```text
明确 label 粗筛（接口已留，标签体系/自动标注待做）
        ↓
指导性摘要初检（关键词/FTS，检索每篇论文的指导性摘要）
        ↓
用户追问（锁定论文 → 章节树节点浓缩 → 原子 block/表格/图注 → 有引文的回答）
```

**语义工作全部走 DeepSeek API**：写指导性摘要、写章节节点浓缩、扩展查询词、选章节节点、组织追问回答。代码只做确定性工作：解析 Markdown、建章节树、切 block、校验 JSON、写入文件、FTS/SQLite、label 过滤、预算裁剪、引文核对和缓存。默认模型沿用 `改进1` 配置的 **deepseek-flash**。

## 原版 App 检索 vs 当前导航（不要混淆）

> 本 README 讲的是**新导航**；当前 `app.py` 仍然调用的是**原版** [co2rr_knowledge_query.py](../co2rr_knowledge_query.py)，不是本目录。`导航` 尚未接入 app。仓库里同时有三样看起来像“检索”的东西：

| 名称 | 代码/入口 | 状态与定位 |
|---|---|---|
| **原版 App 检索** | `app.py` → `co2rr_knowledge_query.py` 的 Ask Knowledge Base / Single Paper Q&A | 目前 app 实际运行的检索；不是导航 |
| **改进1 最小 search** | [改进1/kb/search.py](../改进1/kb/search.py) / `python -m kb search` | 调试用；FTS5/BM25 + stream/facet 过滤 + LIKE 兜底；无真实 `改进1/out` 产物；不作为主检索入口 |
| **导航** | `导航/nav/` / `python -m nav ...` / `导航/out/index.sqlite` | 新方案：指导性摘要初检 + 章节树追问；只做了一篇真实 API 小试，未接 app |

### 算法上的区别

| 维度 | 原版 App 检索（`co2rr_knowledge_query.py`） | 当前导航（`导航/`） |
|---|---|---|
| 全库文本召回 | `TfidfVectorizer` 稀疏 TF-IDF（`knowledge_base` 每篇的 abstract/experimental/results/conclusion + linked records），cosine；再用规则加分（产物 +3、元素 +2、有 conclusion +0.5）取 top 5 | 每篇论文的指导性摘要 + keywords 字段，FTS5/BM25；可选 label 硬过滤（label 体系待做） |
| 查询理解 | 代码硬编码词表 `detect_query_intent`：产物/元素/结构/推荐/比较/趋势/排名/合成/表征类型；再拼接英文关键词 | DeepSeek `query_keywords` 把中文问题扩展成中英文检索词；初检不靠规则意图表 |
| 结构化数值 | pandas 按产物/元素/结构过滤 `outputs/structured_records.csv`，按 `fe_pct` 降序 top 20；排名题会清空文献结果 | 导航初检/追问不做全局数值排名；精确数值/排名问题未解决（见下一节） |
| 单篇追问 | 每节按 1800 字 / 250 重叠硬切 chunk；每次查询现场 fit TF-IDF，cosine + 硬编码 section boost（experimental +0.35、mechanism→results +0.25 等），top 7；没有章节树 | 复用解析器得到章节树；节点有浓缩 gist + keywords；DeepSeek 路由到 1—3 个节点，再回原子 block/表格/图注；答案带 `block_id`/`section_path` 引文并核对 quote |
| 图片 | `figure_index.json` 规则打分（category +5、element +3、structure +2 等） | 主文图表作为章节树里的原子 block；没有原版那种 figure_index 规则检索 |
| 首屏输出 | 数据表 + 文献摘要 + 图注拼进一个 prompt → LLM 回答 | 先返回每篇指导性摘要；用户点开论文后再追问 |
| App 状态 | 已接入 `app.py` 的两个 Tab | 未接入 app；只写了对接方案 |

原版的 TF-IDF 是稀疏词频向量，不是 embedding；原版没有真正的语义模型或 reranker。它的强项是规则透明、排行榜类问题强制走结构化表；弱项是固定关键词表脆弱、单篇 chunk 硬切、没有方法导向摘要和章节树。**不要把原版误认为导航，也不要把导航的初检当成原版的 TF-IDF。**

## 待解决（open）：精确数值 / 排名问题走哪条路

此前讨论里曾把“哪种催化剂 FE 最高 / 给出条件和排名”归给“原版结构化检索/数据库”。这**不是定案**，仍需作为独立问题解决。先记录：

- 导航的指导性摘要和章节树用于“找论文、看方法/讨论/追问细节”，不负责跨论文权威排名；指导性摘要里的数字可能不全，也不能当排序依据。
- 可选数据源：
  - 原版 App 的 `outputs/structured_records.csv` + `retrieve_records`：已接 app 的现成分支，按产物/元素/结构过滤、`fe_pct` 降序；但字段和去重口径有限，是否作为权威待定。
  - [数据库/README.md](../数据库/README.md) 的 `co2rr_db` `measurements`/`conditions` + `evidence`：新增的结构化权威层，字段和 tier 更完整；但目前只有 2 篇测试论文，跨 section 重复、样品别名未归并、缺 DOI/year、旧库 block 与新版 parser 不一致，且未接入主检索。
  - 从导航摘要/追问答案里直接抽数字排序：不建议作为权威；摘要只能当线索，排序必须回到测量表。
- 要解决才能算实现：
  1. 明确问题口径：“最高”的范围是全库 / 当前筛选条件 / 指定产物和指标；要带 FE、电流密度、电位、电解液等条件，不能只把不同条件下的 FE 混排；
  2. 决定权威数据库（旧 CSV 还是新 `数据库`）并统一单位/电位参比/条件、tier、去重、样品别名；
  3. 设计路由：数值/排名问题如何绕过或先经过导航初检、哪些交给结构化查询；答案要带测量记录、条件和引文；
  4. 处理库覆盖与不确定：库里没有就说没有，不是全领域最高；不能把少量样本的“最高”当全局结论。
- 未解决前的行为约定：遇到“FE 最高/排名”类问题，不凭指导性摘要编排序；可以返回相关论文作为线索，但全局统计必须明确标为待解决/未接入，或由原版现有分支单独回答并注明口径。原版分支只是现状，不是最终决定。

## 和前面的对接

- **输入**：直接用 `改进/out` 产出的主文 Markdown（优先 staged run 的 `units/main.md`）。不重新 PDF→Markdown，不改 `改进/`。
- **章节树/block ID**：复用 `../改进1/kb/markdown_parser.py` 的 `parse_markdown`（H1 为标题，H2+ 建章节，图/表 anchor 块、段落、表格等原子 block）。这里额外补了显式的 `parent_id` / `children`，并把 改进1 的 section 内局部 `bN` 变成全局唯一的 `<section_id>::bN`。
- **DeepSeek 调用/.env**：复用 `../改进1/kb/config.py` 的 `load_settings` 和 `../改进1/kb/llm.py` 的 `DeepSeekClient`（默认 `deepseek-flash`；读取 `改进1/.env` 或项目根 `.env` 的 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL`）。
- **不修改也不删除** 改进、改进1、指导性摘要生成里的任何文件；本目录只写自己的 `导航/out/`。
- **和 改进1 的索引分开**：本目录有自己的 `out/index.sqlite`；改进1 的 chunk/facts 索引不动。等它有了稳定的 `out/docs` 后，章节树/摘要可以再互相引用，目前不强行耦合。

## 主文与 SI

- 只处理主文。`extract_main_text` 会识别 SI、参考文献、致谢、图片复核等标题；若输入是合订 Markdown（例如 `document.raw.md` / `document.reviewed.md`），只在内存里截到主文，不修改源文件。SI Markdown 文件会被拒绝。
- 只主文还意味着：主文里“详见 SI”的话不会去 SI 找依据；摘要没写到的细节留到“主文证据不足”的回答。
- 输入发现规则（`nav/textseg.py`）：
  - 显式 `.md`：使用它，`doc_id` 取 `--doc-id` / `run_manifest.json` 的 doc_id / 文件名；
  - 含 `run_manifest.json` 的 run 目录：优先 `units/main.md`，没有才用 manifest 的 `outputs.raw_markdown`，doc_id 来自 manifest；
  - 含 `units/main.md` 的目录：用该文件；
  - 其他目录：只取顶层主文 `.md`，跳过 `document.raw.md`、`document.reviewed.md`、`figure_reviews.md`、SI 名文件和派生目录；不递归乱扫。

## 目录

```text
导航/
├── README.md
├── requirements.txt               # 无额外依赖，用 CO2RR-clean/.venv 即可
├── prompts/                       # DeepSeek 提示词（可编辑，改后 prompt_version 自动变化）
│   ├── guidance_summary.txt       # 整篇主文 → 指导性摘要
│   ├── section_brief.txt          # 章节节点 → gist + keywords
│   ├── part_notes.txt             # 超长主文分段阅读笔记
│   ├── guidance_merge.txt         # 分段笔记 → 最终指导性摘要
│   ├── query_keywords.txt         # 用户问题 → 中英文检索关键词
│   ├── route_sections.txt         # 追问 → 章节树节点路由
│   └── answer_followup.txt        # 证据块 → 带引文的追问回答
└── nav/
    ├── bridge.py                  # 复用 改进1/kb（parser、settings、DeepSeekClient）
    ├── textseg.py                 # 输入解析/主文截断/doc_id
    ├── tree.py                    # 章节树、父子关系、全局 block_id
    ├── build.py                   # LLM 摘要/节点浓缩（含长文 map-reduce）
    ├── index.py                   # SQLite + FTS5（指导性摘要索引）+ label 过滤
    ├── query.py                   # 初检、查询扩展、章节树追问、引文核对
    ├── llm.py                     # 缓存封装 + JSON 解析调用
    ├── cli.py / __main__.py       # python -m nav
    └── tests/test_nav.py          # 离线 FakeClient 单测
```

## 运行

依赖 Python 3.10+，不需要额外安装包（SQLite 的 FTS5 已在当前 `.venv` 可用）。从 `导航/` 运行：

```powershell
cd C:\Users\61888\Desktop\CO2RR-clean\导航

# 先拿一篇已转换的主文试 build
..\.venv\Scripts\python.exe -m nav build `
  --input "..\改进\out\分单元复核测试" --limit 1

# 看生成的指导性摘要 + 章节树/节点浓缩
..\.venv\Scripts\python.exe -m nav outline --doc-id 1-s2.0-S0042207X24000630-main

# 初检（DeepSeek 扩关键词 → 指导性摘要 FTS/BM25）
..\.venv\Scripts\python.exe -m nav search "怎么用铜基催化剂产生多碳产物" --top 5

# 用户点开某篇后追问（DeepSeek 走章节树 → 原文 block → 引文）
..\.venv\Scripts\python.exe -m nav follow "这个催化剂为什么提高 C2H4 选择性？" `
  --doc-id 1-s2.0-S0042207X24000630-main

# 重建索引（不调用 API）
..\.venv\Scripts\python.exe -m nav index

# 没配置 key 时初检可先不扩展，仅用原始关键词
..\.venv\Scripts\python.exe -m nav search "copper C2+ tandem" --no-expand
```

也可给 `--input` 多个路径（重复 `--input`）、用 `--model deepseek-flash` / `--base-url` 覆盖；API key 在 `CO2RR-clean/.env` 或 `改进1/.env` 的 `DEEPSEEK_API_KEY`。如果 key 缺失/调用失败，build 会把该篇写到 `out/failures/<doc_id>.json` 并在末尾返回非零；已成功的文档不受影响。

### build 做什么

1. 读取主文、截到主文结束，计算 `source_sha256`/`main_sha256`。
2. 复用 改进1 parser 建章节树和原子 block。
3. 调 DeepSeek 一次（主文 ≤ `--max-chars`，默认 260000 字符）生成一篇**指导性摘要** JSON：
   `problem`、`approach`、`key_results`、`discussion`、`boundary`、`keywords`。
   - 不设固定字数/比例；要求写具体研究思路、关键结果与条件、作者解释/讨论和边界。
   - Experimental 的常规配方/仪器细节不逐条抽；正文讨论中的解释、对照、机理和限制按需保留。
   - 主文超长时自动按章节/block 切成多个阅读窗口，分别用 `part_notes` 抽笔记，再用 `guidance_merge` 合并。
4. 对每个有直接正文的章节节点调 DeepSeek，生成 `gist`（1—3 句）和 `keywords`。没有直接正文的容器节点（例如空的 "2. Experimental section"）不单独生成，只靠子节点摘要显示。
5. 写 `out/docs/<doc_id>.json`，并重建 `out/index.sqlite`。

**缓存与重跑**：LLM 每次调用按 `model + prompt + max_tokens + json_mode` 的 SHA-256 存在 `out/cache/llm/`；同一输入再次 build 时若 source 哈希、model、prompt_version 都没变会 skip。改了提示词/模型自动重新调用；`--force` 强制重建。失败文件写 `out/failures/`，不改其他文档。

## out 文件

```text
导航/out/
├── docs/<doc_id>.json           # 一篇论文的完整导航数据：meta / guidance / tree.nodes / blocks
├── cache/llm/...json            # 按调用哈希缓存
├── labels/<doc_id>.json         # 可选：你之后产出的明确 label（不自动生成）
├── index.sqlite                 # 指导性摘要 FTS5 索引（docs/docs_fts/nodes/blocks）
├── index_manifest.json
├── manifest.json                # 最近一次 build 的 built/skipped/failed/index 统计
└── failures/<doc_id>.json
```

`docs/<doc_id>.json` 的关键结构：

```json
{
  "schema_version": "nav-1",
  "meta": {"doc_id": "paper-id", "title": "...", "source_sha256": "...", "main_sha256": "...",
           "model": "deepseek-flash", "prompt_version": "...", "stopped_at_heading": "Supporting Information"},
  "guidance": {"problem": "...", "approach": "...", "key_results": "...", "discussion": "...",
               "boundary": "...", "keywords": ["..."]},
  "tree": {"nodes": [{"node_id": "s2", "parent_id": null, "children": ["s3"],
                       "heading": "2. Results and discussion", "level": 2,
                       "path": ["2. Results and discussion"], "block_ids": ["s2::b1"],
                       "gist": "...", "keywords": ["..."]}]},
  "blocks": [{"block_id": "s2::b1", "node_id": "s2", "kind": "paragraph", "text": "原文..."}]
}
```

## 初步检索：指导性摘要（简单、不复杂）

- 入口是 `nav.index.search_guidance(out_dir, terms, top=5, label_filters=None)`。
- 只查 `docs_fts`（title + 指导性摘要全文 + keywords）的指导性摘要索引，**不把章节树/全文 chunk 混进初检**。
- `nav search` 默认调 DeepSeek `query_keywords` 把中文问题扩成中英文关键词（如 铜基 → Cu-based/copper-based，多碳 → C2+/multi-carbon/C2 products），然后 FTS5 BM25；无命中时用 LIKE 兜底。`--no-expand` 可跳过 LLM。
- **label 是最先的硬筛**：`nav search ... --label target_product=C2+ --label catalyst=Cu-based` 只保留同时满足这些明确 label 的论文。label 来自可选 sidecar `out/labels/<doc_id>.json`，形如：
  ```json
  {"target_product": ["C2+"], "catalyst": ["Cu-based"], "research_type": ["experimental"]}
  ```
  当前**不自动生成 label**（按讨论：标签体系还没做）；没有 sidecar 时不要传 `--label`，否则所有文档都会因缺标签被筛掉。传入后要运行一次 `python -m nav index` 再搜。
- 没有多路召回、复杂查询规划、facet 权重、多阶段重排或按方法族强制分组；这是初检，够用为先。

## 用户追问：章节树路由

- `nav.query.follow_up(out_dir, doc_id, query, client=...)` 只在选中的论文内工作。
- 用 `route_sections` 把**所有有正文的章节节点**（完整 `section_path` + gist + keywords）交给 DeepSeek，选出 1—3 个最可能含答案的 `node_id`；也不强行限制一条路径。
- 取这些节点下的原子 blocks（有 paragraph/table/figure 等），用 `answer_followup` 让 DeepSeek 仅依据这些原文块回答，返回 JSON：
  `answer`、`citations: [{block_id, quote}]`、`missing`。
- 代码核对 `block_id` 必须来自本次选中的块，且 `quote` 去掉空白后必须逐字出现在对应原文（`quote_ok`）；不行会写入 `warnings`，不改原文。返回还包含 `selected_nodes`、`evidence_blocks`、`route_reason`，用于显示“为什么选这节”。
- 若所选子树超过 `--max-evidence-chars`（默认 48000），用查询扩展词做确定性的块级裁剪（并记 `evidence_trimmed_to_budget`），不会把整篇几百 KB 全塞进回答上下文。
- 这里没有另建“问题—方法单元”平行索引；章节树就是节点索引结构。

## 和 app 对接（先写在这里，本版本不改 app.py）

目前未动 `app.py`。`app.py` 现有 "Ask Knowledge Base"（`answer_query_stream`，走旧 knowledge_base）和 "Single Paper Q&A"（`selected_paper_index` + `answer_single_paper_stream`）。**不要直接把导航结果塞给这两个旧 handler**；它们的数据源不是导航的 `docs/<doc_id>.json`。建议新增独立的 "导航" Tab（或先作为独立小面板），持有两个 UI 状态：`current_doc_id = None/某篇` 和 `chat_history`。

```python
from pathlib import Path
from nav.bridge import load_nav_settings, make_deepseek_client
from nav.llm import CachedChatClient
from nav.query import initial_search, follow_up

OUT = Path(r"C:\Users\61888\Desktop\CO2RR-clean\导航\out")
settings = load_nav_settings()                       # 默认 deepseek-flash
client = CachedChatClient(
    make_deepseek_client(settings), OUT / "cache" / "llm", model=settings.model
)

# 1) 用户没有选中论文：初检只返回指导性摘要卡片
if current_doc_id is None:
    # label_filters 来自你已经做好的 label 硬筛；没有 label 体系时传 []
    payload = initial_search(OUT, user_text, client=client, top=5, label_filters=[])
    for hit in payload["results"]:
        render_card(hit["doc_id"], hit["title"], hit["guidance"])   # 问题/思路方法/结果/讨论/边界/关键词

# 2) 用户点了某张卡（或指定 doc_id）：后续问题走章节树追问
else:
    result = follow_up(OUT, current_doc_id, user_text, client=client)
    render_answer(result["answer"])
    for cit in result["citations"]:
        render_source(cit["block_id"], cit["section_path"], cit["quote"], cit["quote_ok"])
    # result["selected_nodes"] 可折叠显示“命中的章节和 gist”
    # result["missing"] == True / warnings 时显示“主文证据不足/待核对”
```

建议的 Gradio 接法（不改变现有 Tab 行为）：

1. 新 Tab：`nav_query_input` + `nav_search_btn` → 调用 `nav_search`（内部调 `initial_search`），把 `payload["results"]` 渲染为标题 + doc_id + `guidance` 的卡片列表；另用 `gr.Radio` 显示可选论文，选中后写入 `gr.State` 的 `nav_doc_id`，并用同一份 `guidance` 渲染首屏。
2. 追问区：`nav_follow_input` + `nav_follow_btn` → 若 `nav_doc_id` 为空就提示先选论文；否则调 `follow_up(out, nav_doc_id, text, client=client)`，追加到新的 `gr.Chatbot`，把 `citations`（block_id / section_path / quote / quote_ok）和 `selected_nodes` 放进证据折叠区。可以复用现有 `add_message` 的两步写法（先显示用户消息，再生成）。
3. "换一篇/清空"按钮把 `nav_doc_id` 置回 None；label 过滤（将来做好后）在 `nav_search` 里通过 `label_filters` 传入，不要把 label 权重塞给 FTS。
4. 旧 "Single Paper Q&A" 暂时保留原样；以后若合并，需要让两边共用同一个 canonical `doc_id`（本轮只读 `改进/run_manifest.json` 的 doc_id 与 `导航/out/docs/<doc_id>.json`，未统一旧库主键）。

对接注意：

- 初检和追问是两个模式：**没有 current_doc_id 时只能初检**；点击论文卡后才把 `current_doc_id` 带入 `follow_up`。用户要换论文就清空并回初检。
- 查询扩展/章节路由/回答都需要 API；初检可先 `client=None` 只用关键词（关键词匹配对中文问题的召回会差一些）。
- `follow_up` 的第一次调用选章节，第二次调用写回答；一次追问通常消耗两次 DeepSeek 调用。`max_nodes`、`max_evidence_chars` 可按 UI 预算调小（超预算时还会多一次查询扩展用于块级裁剪）。
- 展示 `guidance` 时就是“首屏答案”：不要把它变成一段摘要；按 problem/approach/key_results/discussion/boundary 分区可读。引用展示必须用 `citations` 的 `block_id` 和 `section_path`，并能回原文章节块；`quote_ok == False` 不要当逐字引文展示。
- `app.py` 里现有"数据库问答/设计"路由不必改；把本导航作为新的入口，状态里保留 `doc_id` 即可。本 README 的接入是设计说明，尚未修改 app。UI 的 `gr.State` 建议直接用上面的 `nav_doc_id`，不要复用来历不同的 `selected_paper_index`。

## 测试与已知边界

```powershell
cd C:\Users\61888\Desktop\CO2RR-clean\导航
..\.venv\Scripts\python.exe -m unittest nav.tests.test_nav -v
```

离线测试用 FakeClient 覆盖：主文/SI 截断、章节树父子关系与全局 block ID、manifest/units 输入发现、build+节点浓缩、指导性摘要 FTS 初检、label 硬过滤、章节树追问与引文逐字核对、超长文分段笔记→合并（9 tests OK）。

2026-12-18 另用环境变量注入有效 key 做了真实 API 小试（key 不写入仓库）：`build --input "...\分单元复核测试" --limit 1` 成功写出 1 篇（11 nodes / 23 blocks）、`nav search "怎么用铜基催化剂产生多碳产物"` 命中该篇、`nav follow "Cu2Co1 在什么条件下达到 70% 的 C2H4 FE？"` 经章节树返回 `−1.0 V vs. RHE` 等原文引文，`quote_ok` 全部通过、无 warnings。实际产物在 `导航/out/`（gitignore）。注意 deepseek-flash 的 reasoning tokens 也占 `max_tokens`：查询/路由初始 1024 会 `finish_reason=length`，已把默认提高到 4096，`llm.call_json` 遇到 `LLMTruncatedError` 自动用 8192 重试一次。**项目根 `.env` 里的旧 key 仍返回 HTTP 401，需用有效 key 覆盖 `DEEPSEEK_API_KEY`（或更新 .env）。**

边界（尚未做或明确不做）：

- label 的词表、自动标注和人审还没有（只留了 `out/labels/<doc_id>.json` 接口与 `--label` 过滤）。
- 没有改 app、没有 HTTP 服务、没有批量并行调度（当前顺序 build，逐篇隔离失败/缓存）。
- 不改上游 Markdown 的 OCR 错误；损坏主文仍会照原样送模型，必要时在上游修。
- 输入的 `--input` 目录不要放多个互不相关的测试转换稿同名冲突；目前会报 doc_id 冲突而不是自动改名。
- 长文 fallback 的阅读窗口按 block/字符切，可能切断句子；这是为了保证不静默丢主文，最终 prompt/质量还要真实 API 小试确认。
- 查询扩展是 LLM 生成的关键词，可能带入同义词噪声；初检只把关键词用于 FTS 匹配，不会把扩展词当成用户约束做硬过滤。
- 章节路由质量依赖 build 时生成的节点浓缩；没有节点浓缩的文档仍可尝试路由，但只能靠标题/路径，效果会差，建议重跑 build。

# CO2RR-clean 新框架：架构梳理与打通方案

> 审阅范围：桌面 `CO2RR-clean` 下的 `改进/`、`改进1/`、`数据库/`、`索引/` 四个新目录。根目录旧 `app.py`、`co2rr_knowledge_query.py`、`build_*` 等脚本不在本方案内。
> 结论先说：这四块不是四个互相竞争的问答系统，而是 **一个 Markdown 底座 + 一个文本检索层 + 一个结构化数据层 + 一个综述外挂**。现在缺的主要不是模型能力，而是一层很薄的 **统一文档身份、构建编排、检索合流**。建议新增 `co2rr_core/`，不要重写四个子目录，也不要把三个 SQLite 硬合并成一个。

## 1. 我读到的架构

```text
研究论文 PDF + SI
        │
        ▼
改进/co2rr_md           一篇论文一次多模态 DeepSeek 调用
        │               输出 out/<主文stem>.md（主文 + SI 的原文、图注、表格、图内数据）
        │
        ├───────────────────────────────────────┐
        ▼                                       ▼
改进1/kb                                 数据库/co2rr_db
文本 / 语义检索层                          结构化数据 / 证据层
Markdown → section → blocks               Markdown → blocks → LLM 分支抽取
→ chunks + facets + facts                 → standardize + validate
→ out/docs/*.json → index.sqlite           → samples / condition_sets / measurements /
   (chunks, facet_values, facts, FTS5)        computational_records / claims / source_blocks
   chunk_id = doc_id::ch0004                 → annotation.json + SQLite + evidence 包

综述 PDF
        │
        ▼
索引/review_kb.convert_reviews（复用 改进/co2rr_md，只换综述 prompt，保留 References）
        │
        ▼
索引/review_kb.build（读 数据库 SQLite 的研究论文元数据快照 + 综述 Markdown）
        │
        ▼
索引/out/index.sqlite（review_cards / review_paper_links / review_blocks / review_references）
        │
        └── attach_review_knowledge(doc_ids / dois, query) ──▶ 作为二手知识附加到主检索结果
```

### 各层的权威范围

| 层 | 入口/产物 | 应该由它回答什么 | 不应由它回答什么 |
|---|---|---|---|
| `改进/co2rr_md` | [pipeline.py](<C:/Users/61888/Desktop/CO2RR-clean/改进/co2rr_md/pipeline.py#L98-L124>)；`改进/out/**/<stem>.md` | 原文的 Markdown 转写：正文、SI、表格、图注、图内数据；是所有新层的唯一原文底座 | 不做结构化数据结论 |
| `改进1/kb` | [README.md](<C:/Users/61888/Desktop/CO2RR-clean/改进1/README.md#L72-L109>)；`out/docs/<doc_id>.json`、`out/index.sqlite` | 文本/语义/方法/机理/文献线索检索，chunk 级标签与事实定位 | 不做权威数值比较、排名；`facts` 不是标准化测量表 |
| `数据库/co2rr_db` | [README.md](<C:/Users/61888/Desktop/CO2RR-clean/数据库/README.md#L103-L125>)；`out/**/test.sqlite` | 样品×条件×产物×指标的测量、计算记录、claim、角色、tier、冲突、回源证据 | 不负责大规模文本/语义召回 |
| `索引/review_kb` | [README.md](<C:/Users/61888/Desktop/CO2RR-clean/索引/README.md#L95-L129>)；`索引/out/**/index.sqlite` | 综述知识卡；“综述如何讨论某篇库内研究论文”的二手上下文 | 不进入研究论文测量库，不参与数值比较和排名 |

## 2. 现在已经接好的部分

不要推倒重来，已有四处真实联动：

1. **同一份 Markdown 解析器**：数据库的 [context.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/context.py#L40-L105>) 动态加载 `改进1/kb/markdown_parser.py`，并只额外做了全局 block ID（`s1:b1`）。改进1 与数据库的 section ID、block 顺序来自同一实现。
2. **综述层复用数据层的 LLM / quote / 解析器**：[compat.py](<C:/Users/61888/Desktop/CO2RR-clean/索引/review_kb/compat.py#L1-L25>) 直接 import `co2rr_db`；[config.py](<C:/Users/61888/Desktop/CO2RR-clean/索引/review_kb/config.py#L12-L36>) 支持 `CO2RR_DATA_LAYER_DIR` / `CO2RR_IMPROVEMENT1_DIR` / `CO2RR_IMPROVEMENT_DIR`。
3. **综述转换复用 改进/co2rr_md**：[convert.py](<C:/Users/61888/Desktop/CO2RR-clean/索引/review_kb/convert.py#L16-L25>) 只替换 prompt，保留 References。
4. **综述层已经能读数据库并附加**：[library.py](<C:/Users/61888/Desktop/CO2RR-clean/索引/review_kb/library.py#L77-L147>) 从数据库 SQLite 的 `documents/source_blocks` 导入研究论文快照；[search.py](<C:/Users/61888/Desktop/CO2RR-clean/索引/review_kb/search.py#L366-L416>) 的 `attach_review_knowledge()` 是给主检索调用的附加接口。

也就是说，**代码依赖已经通了，数据契约和运行时还没有通**。

## 3. 真正没通的四个断点

### 断点 A：一篇论文没有统一的“身份证”

- `改进` 用主文 PDF 的文件名 stem 落 Markdown（[pipeline.py](<C:/Users/61888/Desktop/CO2RR-clean/改进/co2rr_md/pipeline.py#L117-L119>)），没有元数据 sidecar、manifest 或 doc_id 字段。
- `改进1` 从 Markdown 文件名重新生成 doc_id；遇到同名文件会加相对路径哈希/序号（[pipeline.py](<C:/Users/61888/Desktop/CO2RR-clean/改进1/kb/pipeline.py#L515-L540>)）。
- `数据库` 又独立从文件名生成默认 doc_id，只做同样的字符清洗，不处理重名（[cli.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/cli.py#L120-L123>)、[cli.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/cli.py#L135-L137>)）。
- `索引` 的研究论文 ID 取自数据库快照，综述 ID 取自综述 Markdown 文件名。

当前两篇测试论文的 ID 恰好一致（`d0nj01265c`、`1-s2.0-S0042207X24000630-main`），但这是“碰巧”，不是约束。全量入库一旦出现同名 PDF，改进1 和数据库会产生两套 ID，综述链接就会挂不上。

另外，实测 `数据库/out/test_tiers/test.sqlite` 的 `documents.doi` 两篇都是空串；综述层的 `research_documents.doi` 因此也是空。`索引` 里 `review_paper_links=0` 有一部分原因是测试库只有两篇不相关论文（见[测试记录](<C:/Users/61888/Desktop/CO2RR-clean/索引/测试记录.md#L60-L67>)），但 DOI 不落库会让以后 DOI 精确链接继续失灵。

### 断点 B：路径、哈希、版本没有统一账本

- `数据库` 的 `documents.source_path` 现在是 `..\改进\out\docx_si\...` 这样的相对路径（只在 `数据库/` 作为 cwd 时有效），不是可移植的绝对路径或相对项目根路径。
- `改进1` 的 `meta.input_sha256` 对 Markdown **原始字节**取哈希；数据库的 `documents.source_sha256` 对解码后的**文本**取哈希（[extract.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/extract.py#L612-L613>)）。现有 UTF-8 无 BOM 文本上二者碰巧一致，有 BOM/换行差异就会不一致。
- `markdown_parser.py` 没有 parser 版本进入产物；解析规则一改，改进1 的 chunk 边界和数据库的 `source_blocks` 可能全部错位，但现有产物不会自动标脏。
- `改进` 的 `finish_reason=length` 只打印警告、不落盘（[pipeline.py](<C:/Users/61888/Desktop/CO2RR-clean/改进/co2rr_md/pipeline.py#L120-L122>)），截断的 Markdown 也能被下游当成功输入。
- 综述 build 只按源文件 Markdown 哈希跳过，改了模型/prompt 要手动 `--force`；改进1 会自动按 prompt/model 版本失效缓存；数据库按 prompt 文本/模型/max_tokens 失效调用缓存。三套失效规则不统一。
- 截至审阅时，`改进1/` 下还没有 `out/` 产物；数据库只有两篇测试论文的 SQLite；综述层只有一篇 RSC 综述的测试库（2 篇不相关研究快照、7 张卡、0 条 links）。所以“全链路跑通”目前只到单模块验证，不是端到端已通。

### 断点 C：改进1 的 chunk 和数据库的测量记录没有现成的交叉键

- 改进1 的 `block_ids_json` 存的是**小节局部 ID**，例如 `["b2","b3"]`，必须和 `section_id` 合起来才是全局唯一。
- 数据库的 `source_blocks.block_id` 已经是全局 `sX:bY`，例如 `s3:b2`（[context.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/context.py#L81-L105>)）。
- 所以桥接键只能是 `(doc_id, f"{section_id}:{local_block_id}")`，或者额外物化一列 `global_block_id`。直接拿 `doc_id + b2` 会跨 20 个小节撞车。
- **还有一个具体的接口缺口**：`改进1` 的 `search_index()` 当前 SELECT 只取了 `chunk_id/doc_id/section_id/section_path/stream/aspect/title/text/labels/facts`，**没有取 `block_ids_json`**（见 [search.py](<C:/Users/61888/Desktop/CO2RR-clean/改进1/kb/search.py#L52-L56>) 和 [search.py](<C:/Users/61888/Desktop/CO2RR-clean/改进1/kb/search.py#L95-L102>)）。所以直接拿它现在的返回值是拿不到 block_ids 的。最小改法是给 SELECT 加 `c.block_ids_json` 并在结果里 JSON 解码成 `block_ids`；不改原模块则让 `co2rr_core` 用命中的 `chunk_id` 回查 `chunks.block_ids_json`。
- 两层的“事实”也有重叠：改进1 的 `facts` 是带 quote 的宽口径事实，数据库的 `measurement/computational_record` 是标准化记录。必须明确后者是数值权威，前者用于检索和叙述；否则同一数值会被两个来源重复引用、口径不一。

### 断点 D：没有运行时主编排器

现在只有各层的调试入口：

- 改进1 的 `search_index()` 只返回 chunk 命中（[search.py](<C:/Users/61888/Desktop/CO2RR-clean/改进1/kb/search.py#L34-L102>)），不查数据库、不附综述。
- 数据库的 `search_measurements()` 是标量过滤（metric/product/origin/record_role/数值范围/facet，见 [store.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/store.py#L525-L583>)），不是自然语言/语义召回；`build_context_package()` / `render_evidence_package()` 能把记录+quote+上下文组装成回答证据包（[retrieval.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/retrieval.py#L70-L97>)）。
- 综述的 `query.combined_search()` 是用标题/摘要做的**演示**检索，README 明确说生产主检索不要用它；生产只应调用 `attach_review_knowledge()`。
- 没有统一结果 schema、没有候选论文去重、没有“文本命中 → 数据库测量 → 证据包 → 综述知识”的合并与引用编号。

## 4. 推荐方案：不合并库，加一层 `co2rr_core` 薄协调层

### 4.1 三个 SQLite 各守其职

| 库 | 角色 | 查询用途 |
|---|---|---|
| `改进1/out/index.sqlite` | 文本/语义召回、facet/stream 过滤、facts 线索 | 找“哪篇、哪节、哪块”及相关方法/机理文本 |
| `数据库/out/.../test.sqlite` | 研究论文结构化数值与证据权威 | 精确数值、条件、样品、计算记录、比较、tier、回源 quote |
| `索引/out/index.sqlite` | 综述知识卡 + 综述→研究论文 links | 仅在已有研究论文命中/主检索结果上附二手观点 |

不建议把三个 schema 物理合并：它们的更新节奏、权威范围和责任目录都不同，硬合并会把四个独立模块重新耦死。协调层只做身份、适配、合并、缓存，不复制业务逻辑。

### 4.2 新增目录建议

```text
CO2RR-clean/
└── co2rr_core/                 # 新建，薄层
    ├── paths.py               # 统一 sys.path / 绝对路径 / 各库位置
    ├── catalog.py             # 文档身份 + 阶段状态 + 版本/哈希登记
    ├── build.py               # 分阶段批量构建（断点续跑、失效重跑）
    ├── retrieve.py            # 三个库的适配器与证据合流
    └── cli.py                 # python -m co2rr_core build / ask / status
```

`paths.py` 可以照 `review_kb` 的做法把 `改进/`、`改进1/`、`数据库/`、`索引/` 加入 `sys.path`，但所有输入输出路径显式传绝对路径，不再依赖“在哪个目录启动”。

### 4.3 先定两个核心 ID 契约

**文档身份：`doc_id` 只分配一次，四层都传同一个值。**

- 最小改动方案：沿用 `改进` 输出 Markdown 的 stem 作为 canonical `doc_id`（先保持现有两篇测试 ID 不变），在 `改进` 写出时生成 sidecar/manifest；后续数据库 `extract --doc-id <同一个 doc_id>` 显式传入；改进1 的 `make_doc_ids()` 优先读取 manifest 的 doc_id，重名时不再自己另起一套。
- 目标方案：`doc_id = normalize(DOI)`，无 DOI 时用 `规范化文件 stem + "-" + 源文件内容哈希前 8 位`；另外保留 `aliases` 表（旧文件名 stem、原 PDF stem、旧 doc_id）。DOI 统一小写、去 `https://doi.org/` 前缀后同时写入 `改进` manifest、数据库 `documents.doi`、改进1 `documents` 扩展列、综述快照，作为第二查找键。
- 建议新建 `co2rr_core/catalog.sqlite`（或项目根 `runtime/catalog.sqlite`）作为唯一账本：

```text
documents(
  doc_id PK, kind research|review, doi, title, year,
  source_pdf, si_json, markdown_path, markdown_sha256,
  md_model, md_prompt_version, md_finish_reason,
  kb_doc_path, kb_indexed_at, kb_version,
  db_ingested_at, db_version,
  review_indexed_at, review_version,
  status, updated_at
)
aliases(alias, doc_id)
stage_runs(doc_id, stage, input_hash, pipeline_version, status, issue_counts, output, ts)
```

**证据定位：`block_id = s{section}:b{local}`。**

- 推荐在改进1 的每个 chunk 里新增 `global_block_ids`（或直接存 `sN:bM`），同时保留旧 `block_ids` 兼容；数据库 `source_blocks` 已经是该格式。
- 协调层从改进1 命中计算全局块集合 `hit_blocks`，再与数据库 `measurement/computational_record/claim.evidence[].block_id` 求交，就能把“文本召回命中”解析成“具体测量/计算记录”。
- 更省重复扫描的做法是在 catalog 里物化交叉表 `block_evidence(doc_id, block_id, measurement_id, record_id, claim_id, chunk_id)`：生成时从数据库 payload 的 `evidence[].block_id` 与改进1 `chunks(section_id, block_ids_json)` 各扫一遍。初期规模小，也可查询时按 doc_id 内存扫描，不必先建表。
- 引用只用稳定键：`doc_id + section_path + block_id + quote`，可选加 `measurement_id/record_id`；不要用 `chunk_id=doc_id::ch0004` 做跨层外键，因为重新切分/重编号后 chunk 序号会变。

### 4.4 构建链：一条命令分段跑，状态由 catalog 决定

1. **研究论文转换**：改进输出到统一下游目录（如 `runtime/research_md/<doc_id>.md`），catalog 记 PDF 哈希、SI 清单、模型、prompt 版本、`finish_reason`、输出哈希。`finish_reason=length` 记 `needs_retry`，不标记为成功。数据库抽取需要 `doi/year` 时，由 catalog 显式传入 `--doi/--year`，不再只靠 `extract_doi(markdown)`。
2. **改进1**：对同一下游 Markdown 目录调用 `kb.pipeline.ingest(...)`，再 `kb.index.build_index(kb_out)`。核心源码 API 见 [pipeline.py](<C:/Users/61888/Desktop/CO2RR-clean/改进1/kb/pipeline.py#L628-L706>) 与 [index.py](<C:/Users/61888/Desktop/CO2RR-clean/改进1/kb/index.py#L175-L388>)。
3. **数据库**：CLI 目前一次只接受一篇 Markdown（[cli.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/cli.py#L126-L190>)），批量循环放在 `co2rr_core/build.py`。每篇显式 `--doc-id <canonical>`，输出 `annotation.json`、`blocks.json`，通过 `--db <research.sqlite>` 入库；仅当 `errors=0`（或人工显式 `--allow-errors` 标记）才置完成。程序化也可直接调 `extract_document(...)` 后 `store.save_document(...)`，但不要绕开它的校验分支。
4. **综述转换**：`review_kb convert-reviews`（或 [convert.py](<C:/Users/61888/Desktop/CO2RR-clean/索引/review_kb/convert.py#L42-L161>)）只处理综述 PDF。
5. **综述索引**：`review_kb build --reviews <review_md> --library-db <数据库 sqlite> --out <索引 sqlite>`，导入的研究论文快照来自数据库的 `documents/source_blocks`；数据库新增论文后，至少要重新导入快照（`review_kb import-library`，或带 `--library-db` 重建）。不要当“数据库增量更新后综述 links 会自动刷新”——links 是保存时按当时快照算的，新进库的研究论文可能没有链接。此时需要重新处理受影响的综述或至少重建对应 links。

**失效规则建议**：

| 变化 | 需要重跑 |
|---|---|
| PDF/SI 或 Markdown 哈希变化 | 改进之后的**全部**：改进1 ingest+index、数据库 extract+ingest、综述快照/links |
| `markdown_parser.py` 变化 | 改进1、数据库（block/section 边界全部重算）；综述块与 links |
| 改进1 prompt/model | 仅改进1；数据库文本索引的 chunk_id 可能变化，需要刷新交叉表 |
| 数据库抽取 prompt/model | 仅数据库 + 综述快照/links |
| 综述抽取 prompt/model | 综述 build 需 `--force`（现有哈希缓存不会自动发现） |

### 4.5 查询链：先文本召回，再取结构化证据，最后挂综述

```python
# 0) 两个/三个连接各开各的：改进1 search_index 内部自己开关连接
kb_hits = kb.search.search_index(
    kb_out, query, top=20, stream=maybe_stream, facets=trusted_facets
)  # -> [{chunk_id, doc_id, section_id, block_ids/facts, score, ...}]

# 1) 把 chunk 命中归并到论文，并把局部 block id 变成全局证据键。
#    注意：search_index() 现在不返回 block_ids；先由 core 用 chunk_id 回查
#    kb index 的 chunks.block_ids_json（或给 search_index 的 SELECT 补 c.block_ids_json）。
block_map = co2rr_core.retrieve.chunk_block_ids(
    kb_db, [h["chunk_id"] for h in kb_hits]
)  # chunk_id -> ["b2", "b3", ...]（小节局部 ID）
doc_ids = unique(hit["doc_id"] for hit in kb_hits)
hit_blocks = {
    f"{h['section_id']}:{b}"
    for h in kb_hits for b in block_map[h["chunk_id"]]
}  # -> {"s12:b2", "s12:b3", ...} 与数据库 source_blocks 统一

# 2) 结构化：权威数值只走 数据库
db = co2rr_db.store.connect(research_db)
# 2a) 精确查询：search_measurements(metric=..., product=..., ...)
# 2b) 或：从 hit_blocks 反查该 doc 的 measurement/record/claim (交叉表或扫 payload)
# 2c) 把选中的 ID 变成有 quote/上下文的证据包
pkg = co2rr_db.retrieval.build_context_package(
    db, doc_id, measurement_ids=[...], computational_record_ids=[...],
    tier=None,          # 注意：默认 tier="core" 只是展示层；计算题可能 core 为空
    window=2,
)
text = co2rr_db.retrieval.render_evidence_package(pkg)

# 3) 综述：只把主检索命中的 canonical doc_id/DOI 交给附加接口
rv = review_kb.store.connect(review_db)
knowledge = review_kb.search.attach_review_knowledge(
    rv, doc_ids=doc_ids, dois=matched_dois, query=query,
    max_cards=3, max_links=6,
)
review_text = review_kb.query.render_review_knowledge(knowledge)
```

合流时必须遵守：

- **数值问题**（“Cu 上乙烯 FE 最高多少”“某势垒多大”“200 h 稳定性条件？”）答案数字只能来自数据库的 `measurements` / `computational_records` / `claims` + quote；改进1 的 `facts` 只作召回线索或补充叙述，不能拿来直接排名。综述数字一律不进主表。
- **机理/方法/背景问题**（“为什么 C-C 偶联难”“PBE-D3 用了什么溶剂模型”）以改进1 的 chunk 命中为主，再到数据库回查对应 `source_blocks` 的上下文与条件；数据库无对应记录时仍可作为叙述性证据，但标明层级。
- **数据库默认 `tier="core"` 是展示过滤器，不是全量**：`assign_tiers` 中计算记录只有被主 claim 支持才 core（[tiers.py](<C:/Users/61888/Desktop/CO2RR-clean/数据库/co2rr_db/tiers.py#L83-L99>)），纯计算测试论文默认证据包只剩 main claim。数值/势垒类查询必须按命中的 record IDs 取，或用 `supporting/detail`；不能用“core 空”判断库中无数据。若直接序列化 `get_evidence_package()`，注意返回的 `"document"` 是整篇 `doc.to_dict()`，含全量记录，会绕过 tier 过滤；给模型的内容应使用渲染后的 `render_evidence_package()` 或只挑过滤后的字段。
- **综述只做最后的附加段**：主检索用改进1 的 `search_index()`；`review_kb.query.combined_search()` 只是演示（标题/摘要快照检索），不要把它当生产入口。综述返回的 `cards` 与 `links` 要单独标注“二手/综述观点”，不参与数值排序、主次判定或结论冲突统计。
- 同一证据可能同时从改进1 chunk 和数据库 evidence 命中：用 `(doc_id, block_id)` 去重，在回答证据列表里保留来源层标签 `kb_chunk` / `structured_record` / `review_link`，并给统一引用号，例如 `[S1] = doc_id / section_path / block_id / quote`。

### 4.6 最小综合结果 schema（建议）

```json
{
  "query": "...",
  "route": {"intent": "numeric|narrative|mixed", "filters": {}},
  "research_evidence": [
    {
      "doc_id": "...", "title": "...", "doi": "...",
      "section_path": ["Results and discussion", "..."],
      "block_ids": ["s12:b3"], "chunk_ids": ["...::ch0007"],
      "measurement_ids": ["..."], "record_ids": ["..."],
      "text": "原文 block 或渲染证据",
      "quote": "...", "tier": "core|supporting|detail",
      "source_layer": "structured|kb_only"
    }
  ],
  "review_knowledge": {
    "cards": [], "links": [],
    "disclaimer": "secondary review commentary; excluded from numeric ranking"
  },
  "answer_context": "render_evidence_package(...) + 单独的 review 段",
  "citations": [{"id": "S1", "doc_id": "...", "block_id": "s12:b3"}]
}
```

## 5. 落地顺序（每一阶段都能单独验收）

### Phase 0：先冻结契约（不需要 API）

- 写 `co2rr_core/catalog.py` 的 doc_id 规则与表结构；写跨层适配器：`to_global_block_ids(section_id, block_ids)`。
- 把数据库当前 `source_path` 改为绝对路径或相对项目根；由 catalog 统一记录同一份 `markdown_sha256`。
- 把 parser 源文件哈希或 `PARSER_VERSION` 写进改进1 的 doc meta 与数据库 run meta。
- 验收（可离线做）：两篇现有测试 Markdown 经同一 parser 后，数据库 `source_blocks.block_id` 集合 == 改进1 预期全局键集合；两篇 canonical doc_id 在三处一致；无相对路径依赖。

### Phase 1：让研究论文三件套真正跑通（用现有两篇）

- 用已有 `改进/out` 的两个 Markdown 跑 `改进1 ingest + index`（目前缺 `改进1/out`）；确认 `documents=2`。
- 用 catalog 的 canonical doc_id 将数据库两篇重新入库或核对现有库；补 DOI/year（若元数据可得）。
- 给 `search_index()` 补回 `block_ids`（或写 core 的 `chunk_block_ids()` 回查），这是文本命中能否桥到数据库证据的必需条件。
- 验收查询：`search_index` 命中 `fe_pct`/乙烯相关 chunk 的 `doc_id`，由 `section_id + block_ids` 拼成全局 `sN:bM`，能在数据库 `evidence` 找到同块测量；取一条 measurement 用 `build_context_package` 渲染出 quote+上下文，再用同一 `doc_id` 调 `attach_review_knowledge` 不报错（综述库暂空/0 links 也算接口通）。
- 不要用默认 `tier=core` 验证计算论文数值查询；用显式 `record_ids` 或 `supporting`。

### Phase 2：批量构建编排

- `python -m co2rr_core build research --input ...`：转换→改进1→数据库，按 catalog 状态跳过已成功的阶段；截断/校验失败记录 `needs_retry` 并返回非零。
- `python -m co2rr_core build review --input ... --library-db ...`：综述转换/建索引/刷新数据库元数据快照。
- 验收：重复运行不重复烧 API；只改某一个阶段 prompt 时只重跑该阶段与其下游；打印/保存每阶段 issue 汇总。

### Phase 3：查询/回答入口

- `python -m co2rr_core ask "..."` 或 `retrieve(query, filters)`：实现 4.5 的合流；先做一个确定性路由（数值字段映射到数据库 metric/product；其余走改进1 FTS），再考虑用 LLM 做 query→filters 解析和最终生成。
- 验收：对已有实验论文查询“乙烯 FE 最高值+条件+出处”只引用数据库记录；查询“C-C 偶联机理/溶剂化方法”能带出改进1 chunk + 数据库上下文；综述卡片永远在单独段；引用的 block、quote、measurement_id 在库中可回查。
- 之后再用 gold set 评估召回/精确率；不要先上 embedding/rerank/图谱。

## 6. 目前实测状态（防止把“代码在”误当“已打通”）

- 数据库：两篇真实论文抽取入库的测试库 `数据库/out/test_tiers/test.sqlite` 存在；两篇 DOI 为空；`source_path` 是相对路径。改进 prompt 新加的 `**图内数据**` 因 API key 401 尚未重转验证（见[数据库测试记录](<C:/Users/61888/Desktop/CO2RR-clean/数据库/测试记录.md#L143-L147>)）。
- 改进1：目录下还没有 `out/`；README 说 out 首轮测试后才创建。也就是说文本检索索引尚未在本机真正产出，这是打通时第一件该补的实证。
- 综述层：只有 1 篇 RSC 综述的真实测试库 `索引/out/oa_review_test/index.sqlite`（7 张卡）；研究快照只有 2 篇不相关论文，links=0；且该综述 References 无 DOI、正文 DOI 未记录，见[索引测试记录](<C:/Users/61888/Desktop/CO2RR-clean/索引/测试记录.md#L45-L67>)。这不能证明 links 逻辑通了。
- 所以下一步不是继续加层，而是：**先统一 doc_id / block_id / hash 契约，再补 `改进1/out` 的真实构建，然后用 `co2rr_core` 把三条读取 API 串成一次查询，并用现有两篇论文验收。**

## 7. 一句话回答“怎么打通”

在四个目录之上加 `co2rr_core`：用 `catalog` 固定 `doc_id`（+ DOI 别名）和阶段状态；构建时按 `改进 → 改进1 / 数据库 → 综述快照` 的顺序传同一个 doc_id、同一份 Markdown 哈希，并把 `改进1` 的 `section_id + block_ids` 转成数据库的 `sN:bM`；查询时用 `改进1.search_index()` 负责召回、`数据库` 的 `build_context_package()/render_evidence_package()` 负责权威数值与证据、`review_kb.attach_review_knowledge()` 负责最后的综述二手附加。三个 SQLite 保持分离，只在协调层按上述键合流。

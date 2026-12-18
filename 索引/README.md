# CO2RR 综述知识层

目标：**研究论文是检索主体，综述是检索结果上的二手知识。**

本目录只构建综述知识层，不重做研究论文抽取，也不改根目录的旧检索代码。实现上复用：

- `改进1/kb/markdown_parser.py`：综述 Markdown 的 section/block 切分；
- `数据库/co2rr_db` 的 LLM 客户端、quote 校验和 SQLite 论文元数据；
- `改进/co2rr_md` 的 PDF 扫描、PDF/DOCX 打包和 DeepSeek 调用。

## 为什么需要单独的综述转换提示词

`改进/prompts/paper_to_markdown.txt` 会删除正文引用标记和 References，这是研究论文入库时
减少噪声的设计。但综述若没有 References，就无法把综述的论述精确回链到库内研究论文。

因此本目录新增：

- `prompts/review_to_markdown.txt`：综述专用转换提示词，保留正文引用标记和主文
  `## References`；
- `review_kb convert-reviews`：复用 `改进/co2rr_md` 的转换实现，只替换提示词。

研究论文仍然走原来的 `改进` 流程，原有提示词和代码不改。

## 目录

```text
索引/
├── prompts/
│   ├── system.txt
│   ├── section_card.txt
│   ├── overview_card.txt
│   └── review_to_markdown.txt
├── review_kb/
│   ├── cli.py
│   ├── config.py
│   ├── compat.py
│   ├── llm.py
│   ├── prompts.py
│   ├── markdown.py
│   ├── library.py
│   ├── store.py
│   ├── search.py
│   ├── extract.py
│   ├── query.py
│   └── convert.py
├── tests/
│   ├── fixtures/review_sample.md
│   └── test_review_kb.py
├── out/                  # 运行时生成
└── 测试记录.md
```

## 运行环境

使用项目现有虚拟环境；本目录的知识层代码只用 Python 标准库。综述 PDF 转换复用
`改进` 的依赖（PyMuPDF、Pillow、python-docx、openpyxl 等）。

API Key 可以放在 `索引/.env`，也可以复用 `CO2RR-clean/.env` 或 `数据库/.env`。
默认模型为 `deepseek-flash`。转换和建索引会调用 API；查询、附加和统计不调用 API。

## 三步使用

以下命令在 `索引/` 目录执行。

### 1. 综述 PDF → 保留 References 的 Markdown（调用 API）

```powershell
..\.venv\Scripts\python.exe -m review_kb convert-reviews `
  --input "..\..\OA_review\10.1039_d3ey00227f.pdf" `
  --out out\review_md
```

输入可以是单篇综述 PDF，也可以是只放综述/perspective 主文 PDF 的目录；桌面
`OA_review/` 里的 100 篇就是这一用途。命令默认使用
`prompts/review_to_markdown.txt`，会在正文保留 `[12]`、`[1–3]`、
`(Smith et al., 2020)` 等引用标记，并在正文之后输出 `## References`。
研究论文转换仍使用 `改进` 的原提示词。

### 2. 构建综述知识索引（调用 API）

```powershell
..\.venv\Scripts\python.exe -m review_kb build `
  --reviews out\review_md `
  --library-db ..\数据库\out\test_tiers\test.sqlite `
  --out out\index.sqlite
```

- `--reviews`：第 1 步生成或已有的综述 Markdown；目录中只能放综述/perspective。
- `--library-db`：现有 `数据库/co2rr_db` 生成的 SQLite。只从里面读取研究论文标题、
  DOI 和摘要预览作为快照，不重新抽取研究数据。
- 同一篇综述源文件未变化时默认跳过；改了提示词或模型后用 `--force` 重新处理。
- 常用参数：`--max-cards`（默认 12）、`--max-candidates`（默认 12）、
  `--max-chars-per-call`（默认 30000）、`--max-links`（默认 100）。

### 3. 检索时附加综述知识（不调用 API）

```powershell
..\.venv\Scripts\python.exe -m review_kb query `
  --db out\index.sqlite `
  --text "tandem Cu-Co catalysts ethylene"

..\.venv\Scripts\python.exe -m review_kb attach `
  --db out\index.sqlite --doc-id P1 --query "ethylene selectivity"

..\.venv\Scripts\python.exe -m review_kb review-search `
  --db out\index.sqlite --text "C-C coupling"

..\.venv\Scripts\python.exe -m review_kb stats --db out\index.sqlite
```

`query` 是演示入口：它用研究论文快照的标题/摘要做轻量检索，然后把综述知识附在结果
后面。生产环境的研究论文检索应继续使用 `数据库/` 的主检索流程，只需在拿到命中的
`doc_id` 后调用附加接口：

```python
from review_kb.store import connect
from review_kb.search import attach_review_knowledge

connection = connect("out/index.sqlite")
knowledge = attach_review_knowledge(
    connection,
    doc_ids=retrieved_doc_ids,   # 主检索返回的研究论文 ID
    query=user_question,
    max_cards=3,
    max_links=6,
)
# knowledge["cards"]：综述知识卡
# knowledge["links"]：综述对具体研究论文的讨论上下文
```

## 索引结构

```text
research_documents       研究论文元数据快照（doc_id/title/doi/摘要预览）
research_documents_fts   研究论文标题/摘要 FTS5
review_documents         综述元数据
review_blocks            综述原始 block（sN:bM，供 quote 回查）
review_cards             综述总览卡/主题卡
review_cards_fts         综述知识卡 FTS5
review_paper_links       综述 → 库内研究论文的关联（quote + 理由）
review_references        从综述 References 解析出的条目与 DOI
review_issues            抽取/校验过程记录
```

### 处理流程

1. 复用 `改进1` 解析 Markdown，给每个 block 加全局 ID（`sN:bM`）。
2. 从现有研究论文 SQLite 导入标题/DOI/摘要快照；只保留非综述论文。
3. 对综述正文按 section 分批：
   - 程序从正文引用标记和 References 里解析出候选库内论文；
   - 同时用 FTS5 从研究快照中找候选；
   - LLM 判断哪些候选被该小节**实质讨论**，并输出小节知识卡；
   - 程序校验 `doc_id` 必须在候选里、`block_id` 必须存在、`quote` 必须逐字来自原文。
4. 从 Abstract/Conclusion/Outlook 等 block 生成一张综述总览卡。
5. 删除致谢、资助、作者贡献等无关 section，不把纯背景写进主题卡。
6. 检索时 `attach_review_knowledge` 按论文 ID/DOI 取 links，再按查询召回 cards。

## 边界

- 综述知识是**二手知识**，单独输出，不进入研究论文的测量、数值比较和排名。
- 不做全量 claim 图谱，不预存“支持/反对”边；有需要时在回答阶段并列展示不同综述。
- `review_paper_links` 只连到研究论文快照中存在的论文；综述引用但不在库内的论文不建链接。
- 综述转换对数字引用体系可直接解析 `[n] → References DOI → 库内论文`；作者-年份体系
  和没有 DOI 的条目会退回候选 FTS + LLM 匹配，因此可能漏掉部分论文链接。
- 缺少 DOI/标题的参考文献当前只保留原文条目，不自动补全；见下方“暂缓功能”。
- 目前程序化校验只保证 block、quote、候选 doc_id 和引用条目等确定性约束；知识卡的
  语义准确性仍由 LLM 负责，未建立全量语义验证或 gold set。
- 本目录不修改根目录 `co2rr_knowledge_query.py`、`app.py`，也不修改 `改进`、
  `改进1` 和 `数据库` 的现有代码。

## 暂缓功能

### OpenAlex / Crossref 参考文献元数据补全

状态：**先搁置，不实现**。

当前综述转换只保留 PDF 中实际出现的参考文献内容，不编造 DOI 或标题。因此像测试中
的 RSC 综述（参考文献只有作者/期刊/年份/页码，没有 DOI 和文章标题）会出现：

- `review_references` 有 71 条记录，但 `doi` 为空；
- 无法走 `[n] → References DOI → 库内研究论文` 的精确匹配；
- `review_paper_links` 可能为空，只能依赖候选 FTS + LLM 匹配。

后续如果要做，可在 `索引` 层读取 `OA_review/metadata/*.json` 的
`referenced_works`，或通过 OpenAlex/Crossref 查询参考文献的 DOI/标题，补全后再生
成引用候选并匹配库内研究论文。当前版本**没有任何 OpenAlex/Crossref 网络调用**，该
功能未实现、未测试。

## 测试（无 API）

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试使用合成研究论文库和合成综述，不调用 DeepSeek；综述 PDF 转换用注入的假函数
验证写文件流程。另做过 1 篇 `OA_review` 真实综述的 DeepSeek 端到端测试，结果和
未覆盖项见 `测试记录.md`。

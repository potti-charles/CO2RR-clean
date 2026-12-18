# CO2RR 数据层（数据库）

本目录是独立的 CO2RR 文献数据层：定义标注规范、受控词表、抽取提示词、标准化/校验程序、SQLite 存储和证据包组装。

它**不修改**根目录旧脚本，也不修改 `改进/`；只复用 `改进` 产出的 Markdown 和 `改进1/kb/markdown_parser.py` 的解析结果，不重复实现章节/段落/表格拆分。

## 目录

```text
数据库/
├── 标注规范.md              # v1 标注规范（先读这个）
├── README.md
├── requirements.txt         # Python 3.10+，无第三方依赖
├── .env.example
├── prompts/
│   ├── system.txt
│   ├── document_profile.txt        # 文章类型、streams、主焦点、领域标签
│   ├── experimental_extract.txt    # 实验：样品/制备/条件/性能/稳定性
│   ├── computational_extract.txt   # 计算：DFT/模型/方法/结果
│   └── review_extract.txt          # 综述：只抽 claim，不抽主测量
└── co2rr_db/
    ├── constants.py         # 受控词表、指标、参比电位、问题代码
    ├── models.py            # Document/Sample/ConditionSet/Measurement/...
    ├── standardize.py       # 单位、电位参比、派生 j_partial
    ├── validate.py          # 角色/来源/证据/缺失/主次/冲突校验
    ├── store.py             # SQLite schema、保存、搜索、证据包读取
    ├── retrieval.py         # 回源展开 + 回答用证据包渲染
    ├── context.py           # 复用 改进1 解析器，建立 block 与图表引用关系
    ├── extract.py           # profile → 分支抽取 → 合并 → 标准化 → 校验
    ├── prompts.py           # 提示词加载和版本哈希
    ├── llm.py               # OpenAI 兼容接口（urllib，无第三方库）
    └── cli.py               # extract / validate / ingest / evidence / search
```

## 先读规范

完整的数据定义、角色、缺失、冲突、单位、电位参比、图文上下文和质检规则见 [标注规范.md](标注规范.md)。

核心模型：

```text
文档 document
├── 样品 sample（组成/制备/电极/表征）
├── 条件集 condition_set（装置/电解液/进料/电位/温度）
├── 测量 measurement（样品 × 条件 × 产物 × 指标 × 数值）
├── 计算记录 computational_record（模型 × 方法 × 条件 × 结果）
├── 主张 claim（主张 → 支持证据）
├── 证据 evidence（quote + block_id + 图表锚点）
└── issues / conflicts
```

## 环境

仅使用 Python 3.10+ 标准库。API 配置可复用父目录 `CO2RR-clean/.env`，也可复制本目录 `.env.example` 为 `.env`：

```text
DEEPSEEK_API_KEY=...
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_TIMEOUT=900
DEEPSEEK_MAX_TOKENS=16384
```

若 `改进1` 不在默认位置，可设置：

```text
CO2RR_IMPROVEMENT1_DIR=..\改进1
```

## 使用流程

实际测试结果和发现的问题见 [测试记录.md](测试记录.md)。以下命令工作目录为 `数据库/`：

```powershell
# 1. 从一份 Markdown（改进/改进1 的风格）抽取 annotation JSON
python -m co2rr_db extract `
  --input ..\改进\out\电化学CO2RR测试\s41467-025-66140-w.md `
  --doc-id s41467-025-66140-w `
  --out out\annotation.json `
  --blocks-out out\blocks.json `
  --db out\index.sqlite

# 2. 只校验已有 annotation JSON（可选 --blocks 做 quote 回查）
python -m co2rr_db validate --input out\annotation.json --blocks out\blocks.json --out out\normalized.json

# 3. 校验后写入数据库（有 error 默认拒绝；--allow-errors 可强制记录）
python -m co2rr_db ingest --input out\annotation.json --blocks out\blocks.json --db out\index.sqlite

# 4. 把某条/某篇测量记录还原成回答用证据包（含证据 block 和上下文 block）
python -m co2rr_db evidence --db out\index.sqlite --doc-id s41467-025-66140-w --out out\evidence.txt
python -m co2rr_db evidence --db out\index.sqlite --doc-id s41467-025-66140-w --measurement-ids "id1,id2" --json
python -m co2rr_db evidence --db out\index.sqlite --doc-id d0nj01265c --record-ids "record_id_1,record_id_2"
python -m co2rr_db evidence --db out\index.sqlite --doc-id s41467-025-66140-w --tier detail --out out\details.txt

# 5. 按结构化字段搜索
python -m co2rr_db search --db out\index.sqlite --metric fe_pct --product 乙烯 --record-role primary --limit 20
```

`extract` 默认把每次模型调用缓存到 `<output目录>/cache/`（prompt、模型、输入变化时自动失效），并集中校验全部 section 后再写 output；有 error 级 issue 时默认不写 `--db`，可加 `--allow-errors` 强制记录。`--cache-dir` 可改缓存目录，`--force` 忽略已有缓存。

`evidence` 默认只返回 `tier=core` 的记录和主 claim，避免把图内细节、对照样品、完整曲线和 SI 数据一次性塞给回答模型；追问时用 `--tier supporting` / `--tier detail` / `--tier all`，或者显式传 `--measurement-ids` / `--record-ids`。

## 程序分工

### 复用，不重复

- Markdown 章节、段落、表格、图块拆分：调用 `改进1/kb/markdown_parser.py`。
- `context.py` 只新增：给 block 加全局 ID、建立 `正文链接 (#anchor) ↔ 图表锚点` 的引用上下文、拼 Methods 条件上下文。
- 抽取以“证据包”为单位，每个 section/batch 调用一次；不是整篇塞进一个 prompt。

### AI 负责语义，代码负责确定性约束

- 单位换算、电位参比换算、`j_partial = j_total × FE / 100`、缺失原因、冲突检测、证据 quote 回查、引用对象存在性全部由程序完成。
- 提示词只要求模型给出 `value_original/unit_original`、相对原文的 quote、block_id、缺失和角色，不要求模型自己换算。
- 原始值保留在 `value_original/unit_original`，规范值在 `value/unit`。

### 关键区分

- 实验论文与纯 DFT 论文走不同分支：`streams=["experimental"]` / `["computational"]` / 两者；纯计算论文不要求实验字段。
- 综述走 `review_extract`，只存 claims；综述性能数字不进入主测量库。
- 样品、产物、记录都有角色：`target/control/benchmark`、`main/coproduction/trace`、`primary/supporting/comparison/cited`。
- 证据 `verified_against` 区分 `original_pdf/original_table` 与 `model_markdown`；只校验到 AI 生成的 Markdown 会报 warning，不假装回查了论文。
- 同一 样品+条件+产物+指标 出现不同数值时，保留双方并写入 `conflicts`，不平均。
- 图/表里的数值只取文字/表格/图注/SI 明确给出的；图上坐标估读不当作精确数据。
- 记录有 `tier`（core / supporting / detail）：全量入库，但默认只展示 core；Tafel/Cdl/ECSA/Nyquist、对照、SI 图等放到支撑/细节层，按需展开。

## 数据库

SQLite 由 `store.py` 创建，主要表：

```text
documents, samples, condition_sets, measurements,
computational_records, claims, source_blocks, issues, conflicts, runs
source_blocks_fts（FTS5，若 SQLite 未启用则自动跳过）
```

每条 measurement 保留 JSON payload（完整证据、角色、条件引用、缺失原因）以及便于过滤的标量列（doc_id、sample_id、condition_id、product、metric、value_num、unit、record_role、origin、is_main）。

## 当前状态与后续

- 已完成：标注规范、提示词、模型、标准化、校验、SQLite 存储、证据包检索、CLI；已在桌面文献的 1 篇实验论文和 1 篇纯计算论文上完成真实 API 抽取、校验、入库和证据包测试（0 error；结果见测试记录）。
- 2026-12-17 修复：`改进` prompt 增加 `**图内数据**` 转写要求（主文和 SI 图都适用）；数据层新增 `tier` 分层，`evidence` 默认只返回 core，细节用 `--tier` 或显式 ID 展开。图内数据修复后的 `改进` 重转因 API key 返回 401 尚未完成验证。
- 待完成：同一催化剂不同写法/多小节重复测量尚未合并；gold set 召回率与精确率评估尚未建立；证据目前只校验到 AI 生成的 Markdown。
- 下一步：用 20–30 篇人工双标建立 gold set，评估召回率和精确率；再做样本实体归并与跨 section 去重；最后把 `evidence` 输出接入问答层。
- **注意**：当前设计以 Markdown 里的图注、表格、`**文字替代**` 和 `**图内数据**` 为主，不把页面图像再送入抽取阶段；图内数值需要 `改进` 阶段先转写进 Markdown。`改进` 已更新提示词要求输出 `**图内数据**`（主文和 SI 图都适用）；无法辨认或只能从曲线估读的数值仍需要人工核对。

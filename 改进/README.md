# CO2RR 文献转 Markdown（DeepSeek-first 版）

把一篇 CO2RR 文献的**主文 PDF 和 SI**交给多模态 DeepSeek，**一篇文献只调用一次模型**，直接返回完整 Markdown。章节层级、参考文献删除、图表识别与文字替代、图表位置和 SI 整合都由模型完成；程序只负责把整篇论文打包成模型能接收的内容并保存结果。

本次基础测试和已知问题记录见 [测试记录](测试记录.md)。

保留的目录分层：

```text
改进/
├── co2rr_md.py
├── co2rr_md/
│   ├── config.py       API / .env / 页面 DPI 等配置
│   ├── extract.py      扫描主文和 SI、提取文本/表格/图片、配对
│   ├── llm.py          单次多模态 API 调用
│   └── pipeline.py     命令行入口与批量处理
├── prompts/
│   └── paper_to_markdown.txt
├── requirements.txt
├── .env.example
└── README.md
```

## 工作方式

```text
主文 PDF：逐页提取文本层并渲染成图像
SI PDF：逐页提取文本层并渲染成图像
SI DOCX：提取文本、表格和内嵌图片
SI XLSX/XLS：转成 Markdown 表格
SI TXT：原文
SI ZIP：文件清单
        ↓
按“主文 → SI 文件”顺序拼成一条多模态消息
        ↓
一次 DeepSeek flash 调用
        ↓
保存模型返回的 Markdown
```

程序不解析章节、不判断图表编号、不安排图表位置、不校验模型输出。这些内容都在 `prompts/paper_to_markdown.txt` 中明确交给模型处理。旧版逐页 OCR 脚本不参与这个流程。

## 模型要求

**必须使用支持图像输入（多模态）的模型。** 程序会把 PDF 页面（同时附上该页文本层）和内嵌图片作为 `image_url`（JPEG base64）/文本发给模型。默认模型：

```text
deepseek-flash
```

如果使用的模型不接收图片，图表和页面内容会被忽略，调用会失败或结果不可用。请在 `README` 的这一前提下配置。

默认读取的配置：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 无 | 必填 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容地址，程序会追加 `/chat/completions` |
| `DEEPSEEK_MODEL` | `deepseek-flash` | 支持图片输入的模型 |
| `DEEPSEEK_MAX_TOKENS` | `393216` | 单次输出上限，按模型实际上限调整（`deepseek-flash` 当前上限为 393216） |
| `CO2RR_MD_PAGE_DPI` | `130` | PDF 页面渲染 DPI，降低可减少 token |
| `DEEPSEEK_TIMEOUT` | `1800` | 单次请求超时秒数 |

配置方式：

1. 在本目录复制 `.env.example` 为 `.env` 并填写 `DEEPSEEK_API_KEY`；
2. 或复用父目录 `CO2RR-clean\.env` 中的 `DEEPSEEK_API_KEY`。

程序查找 `.env` 的顺序：当前工作目录、`改进` 目录、父目录；已存在的环境变量优先。

## 安装

建议 Python 3.10+：

```powershell
cd C:\Users\61888\Desktop\CO2RR-clean\改进
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

或者为已有虚拟环境补装：

```powershell
cd C:\Users\61888\Desktop\CO2RR-clean
.\.venv\Scripts\python.exe -m pip install -r 改进\requirements.txt
```

## 输入目录约定

```text
输入目录/
├── 主文1.pdf
├── 主文2.pdf
└── SI/
    ├── 1-s2.0-xxxx-mmc1.docx
    ├── 1-s2.0-xxxx-mmc2.pdf
    ├── 其他补充数据.xlsx / .xls / .txt / .zip
    └── s41467-xxxx-si/        （Nature 等按篇分的子目录）
```

SI 文件靠文件名/子目录名包含主文标识来配对。例如：

- `...-main.pdf` 和 `...-mmc1.docx`；
- `d5ta10008a.pdf` 和 `d5ta10008a1_suppl.pdf`；
- `s41467-025-66673-0.pdf` 和 `s41467-025-66673-0-si/` 下的文件。

配对不上的 SI 会打印警告并跳过。可用 `--si-dir` 指定 SI 目录。

如果某篇主文没有匹配到任何 SI，程序会在发给模型的消息中明确说明“本次未提供 SI”，并要求模型不要生成补充信息章节、SI 锚点或 SI 内部链接。

## 运行

```powershell
cd C:\Users\61888\Desktop\CO2RR-clean\改进
.\.venv\Scripts\python.exe co2rr_md.py `
  --input "C:\Users\61888\Desktop\CO2RRC2+文献" `
  --out "out"
```

先确认第一篇：

```powershell
.\.venv\Scripts\python.exe co2rr_md.py `
  --input "C:\Users\61888\Desktop\CO2RRC2+文献" `
  --out "out" `
  --limit 1
```

可选参数：

- `--si-dir PATH`：手动指定 SI 目录；
- `--limit N`：只处理前 N 篇；
- `--model`、`--base-url`：覆盖模型和接口地址；
- `--page-dpi`：覆盖 PDF 页面 DPI；
- `--max-tokens`：覆盖输出上限。

输出为 `out/<主文名>.md`。如果 `finish_reason=length`，终端会提示输出可能被截断。

## 提示词

全部规则在 `prompts/paper_to_markdown.txt`，包括：

- 章节排版；
- 删除参考文献、致谢、作者贡献、利益冲突、基金和页眉页脚；
- 删除正文引用标记；
- 图表识别、Markdown 表格重建和文字替代；
- 图表放在正文首次引用/讨论它的段落之后；
- 图表锚点与正文内部链接；
- 主文与 SI 合并、S 编号、SI 图表链接。

改 prompt 后不需要改代码。

## 已知限制

- **一篇文献一次调用**：主文和全部 SI 必须装进模型输入，回答必须装进模型输出。论文很长或 SI 很大时，可能超过上下文或输出上限，表现为 API 报错或 `finish_reason=length`。可以降低 `--page-dpi`、调整 `--max-tokens`，或先跳过部分 SI 再处理。
- PDF 页面同时发送文本层和页面图像：文本层帮助核对化学式、数值和单位，页面图像用于图表识别与版式重建。扫描页没有文本层时，只能由多模态模型从图像读取。
- 图表位置、章节结构、参考文献清理由模型一次生成，**程序不做事后结构校验**。如果模型漏图或放错位置，需要重新生成或手动修改后入库。
- 模型收到的页面图像会在服务端被缩放到约 1300×1300 像素等效尺寸；图内很小的数据标签（如多条拟合直线的数值）可能被误读。当前 prompt 要求不抄录未在正文/图注/文本层中出现的图内小字数值，只描述趋势；涉及关键数值时仍建议人工核对原图。
- XLSX/XLS 全部内容会作为表格文本发进去；特别大的数据文件可能显著增加 token。
- ZIP 只发送目录清单，不展开内部文件内容。
- SI 配对依赖文件名；命名异常的文件会打印警告，需手动整理。
- 已用桌面参考目录中的论文和配套 SI 做过基础 API 测试（含 DOCX SI、PDF SI 以及全部 SI 格式的离线提取）；尚未做 197 篇全量转换。

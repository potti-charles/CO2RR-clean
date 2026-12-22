"""导航：指导性摘要索引 + 章节树追问。

依赖上游 ``pdf_to_md`` 产出的主文 Markdown，复用 ``chunk_tree/kb`` 的章节树解析器、
DeepSeek OpenAI-compatible 客户端和环境配置。本包只新增自己的输出，不修改
上游文件。
"""

__version__ = "0.1.0"

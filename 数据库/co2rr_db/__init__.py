"""CO2RR 数据层：数据模型、标准化、校验、存储与抽取流程。"""

from .constants import PIPELINE_VERSION, SCHEMA_VERSION, SPEC_VERSION

__version__ = PIPELINE_VERSION

__all__ = ["__version__", "SCHEMA_VERSION", "SPEC_VERSION", "PIPELINE_VERSION"]

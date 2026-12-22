"""受控词表、角色、指标和标准化常量。

这里的所有词表都是数据契约的一部分；修改后需要同步修改 prompts 和规范文档，
并更新 SPEC_VERSION / PIPELINE_VERSION。
"""

from __future__ import annotations

SCHEMA_VERSION = "0.1.0"
SPEC_VERSION = "1.0"
PIPELINE_VERSION = "0.1.0"
SEMANTIC_VERSION = "0.1.0"  # 语义归并/复核层版本（AI 提议 + 独立 AI 复核）

# ---------------------------------------------------------------------------
# 角色、来源、状态
# ---------------------------------------------------------------------------

ARTICLE_TYPES = ("research", "review", "perspective", "other")
STREAMS = ("experimental", "computational", "review")
MAIN_FOCUS_VALUES = (
    "material",
    "product",
    "electrolyte",
    "device",
    "bottleneck",
    "method",
    "application",
    "review_mainline",
    "other",
)

ORIGINS = (
    "this_work_experimental",
    "this_work_computational",
    "control",
    "benchmark",
    "cited",
    "review",
)

SAMPLE_ROLES = ("target", "control", "benchmark", "support", "mentioned")
PRODUCT_ROLES = ("main", "coproduction", "trace", "mentioned")
RECORD_ROLES = ("primary", "supporting", "comparison", "cited")
CONFIDENCE_LEVELS = ("high", "medium", "low")
CLAIM_TYPES = (
    "mechanism",
    "performance",
    "structure_activity",
    "condition_effect",
    "method",
    "other",
)

CONDITION_SCOPES = ("measurement", "figure", "sample", "experiment", "document")
PROVENANCE_VALUES = ("explicit", "inherited", "assumed", "derived")
MISSING_REASONS = (
    "NOT_REPORTED",
    "NOT_APPLICABLE",
    "UNCLEAR",
    "UNREADABLE",
)
EVIDENCE_LEVELS = ("exact", "estimated_from_figure")
VERIFICATION_LEVELS = (
    "original_pdf",
    "original_table",
    "model_markdown",
    "unverified",
)

TIERS = ("core", "supporting", "detail")

# 用户默认核心视图优先展示的指标；其余指标默认放到支撑/细节层，细问再展开。
CORE_METRICS = (
    "fe_pct",
    "total_fe_pct",
    "selectivity_pct",
    "partial_current_density_mA_cm2",
    "total_current_density_mA_cm2",
    "overpotential_mV",
    "potential_V_vs_RHE",
    "cell_voltage_V",
    "stability_h",
    "retention_pct",
    "energy_efficiency_pct",
    "carbon_efficiency_pct",
)

# ---------------------------------------------------------------------------
# 领域分类受控词表
# 来源：CO2RR_review_classification_angles_v2.xlsx 与 chunk_tree/prompts/section_extract.txt
# ---------------------------------------------------------------------------

FACET_VOCAB: dict[str, tuple[str, ...]] = {
    "material_family": (
        "Cu基",
        "非Cu金属",
        "合金/双金属/高熵",
        "氧化物/氧化物衍生",
        "硫化物/硫族",
        "碳基/无金属",
        "MOF",
        "COF",
        "MXene/MBene",
        "分子/卟啉/酞菁",
        "二维材料",
        "其他",
    ),
    "metal_center": (
        "Cu",
        "Bi",
        "Sn",
        "Ag",
        "Fe",
        "Co",
        "Ni",
        "Zn",
        "In",
        "Pd",
        "Au",
        "Pt",
        "稀土",
        "多金属",
        "其他",
    ),
    "composition": ("单金属", "合金/双金属", "高熵", "其他"),
    "active_site": (
        "单原子/单位点",
        "双原子/原子对",
        "纳米团簇",
        "纳米颗粒",
        "体相/集合位点",
        "无金属位点",
        "其他",
    ),
    "morphology": (
        "0D/1D/2D/3D",
        "纳米结构",
        "多孔/中空/核壳",
        "晶面/相/非晶",
        "异质结/界面",
        "限域",
        "其他",
    ),
    "regulation": (
        "掺杂",
        "合金化",
        "缺陷",
        "晶面",
        "应变",
        "界面/异质结",
        "载体",
        "配体",
        "配位",
        "氧化态",
        "重构",
        "微环境",
        "串联",
        "限域",
        "脉冲",
        "其他",
    ),
    "product": (
        "C1",
        "C2+",
        "C3+",
        "CO",
        "甲酸/甲酸盐",
        "甲烷",
        "甲醇",
        "乙烯",
        "乙醇",
        "乙酸/乙酸盐",
        "合成气",
        "尿素/C-N",
        "固体碳",
        "燃料/化学品",
        "其他",
    ),
    "electrolyte": (
        "酸性",
        "中性",
        "碱性",
        "纯水",
        "水相/非水",
        "离子液体",
        "熔盐",
        "固态电解质",
        "碳酸氢盐/碳酸盐",
        "支持电解质",
        "低支持电解质",
        "阳离子/阴离子",
        "局部pH",
        "水活度",
        "其他",
    ),
    "device": (
        "H-cell/间歇/双室",
        "flow cell",
        "GDE",
        "MEA/零间隙",
        "膜/离聚物",
        "SOEC/电堆",
        "熔盐",
        "光电化学池",
        "混合",
        "其他",
    ),
    "operating_window": (
        "低温",
        "高温",
        "高压",
        "脉冲/间歇",
        "电流/电位",
        "流速/停留时间",
        "热管理",
        "其他",
    ),
    "co2_feed": (
        "纯CO2",
        "低浓度",
        "烟气",
        "捕集",
        "DAC",
        "CO2/O2",
        "杂质",
        "碳酸氢盐/碳酸盐",
        "沼气",
        "其他",
    ),
    "bottleneck": (
        "CO2活化",
        "C-C偶联",
        "中间体",
        "选择性",
        "HER竞争",
        "稳定性/失活",
        "碳效率/碳酸盐",
        "传质/淹水",
        "能效",
        "放大",
        "其他",
    ),
    "method_experimental": (
        "原位/operando",
        "光谱/显微",
        "同位素",
        "DEMS",
        "TEA/LCA",
        "工业化基准",
        "其他",
    ),
    "method_computational": (
        "DFT",
        "DFT+U",
        "混合泛函",
        "AIMD",
        "MLIP",
        "kMC",
        "微动力学",
        "连续介质",
        "ML/AI",
        "其他",
    ),
    "simulation_environment": (
        "真空",
        "隐式溶剂",
        "显式水",
        "离子",
        "电双层",
        "其他",
    ),
    "descriptor": (
        "d带中心",
        "Bader电荷",
        "DOS",
        "COHP",
        "配位数",
        "应变",
        "其他",
    ),
    "application": (
        "实验室→中试→工业",
        "串联/级联",
        "CO2/H2O共电解",
        "阳极升级",
        "C-N/C-S/C-P",
        "捕集-转化",
        "电池",
        "生物质",
        "其他",
    ),
    "review_mainline": (
        "材料导向",
        "策略导向",
        "产物导向",
        "机理-方法导向",
        "电解液-器件导向",
        "应用-系统导向",
        "总论/多反应",
    ),
    "derivation": ("MOF-derived", "生物质-derived", "其他衍生", "非衍生"),
    "reaction_boundary": (
        "CO2RR",
        "HER",
        "OER",
        "NRR",
        "CORR",
        "SOEC",
        "PEC",
        "多反应",
        "其他",
    ),
}

SAMPLE_FACET_FIELDS = (
    "material_family",
    "metal_center",
    "composition",
    "active_site",
    "morphology",
    "regulation",
    "derivation",
)

# ---------------------------------------------------------------------------
# 指标定义：规范单位、合法范围
# ---------------------------------------------------------------------------

METRIC_SPECS: dict[str, dict[str, object]] = {
    "fe_pct": {"unit": "%", "min": 0.0, "max": 100.0},
    "total_fe_pct": {"unit": "%", "min": 0.0, "max": 100.0},
    "selectivity_pct": {"unit": "%", "min": 0.0, "max": 100.0},
    "partial_current_density_mA_cm2": {"unit": "mA/cm2", "min": None, "max": None},
    "total_current_density_mA_cm2": {"unit": "mA/cm2", "min": None, "max": None},
    "yield": {"unit": None, "min": 0.0, "max": None},
    "formation_rate": {"unit": None, "min": 0.0, "max": None},
    "overpotential_mV": {"unit": "mV", "min": 0.0, "max": None},
    "onset_potential_V_vs_RHE": {"unit": "V", "min": None, "max": None},
    "potential_V_vs_RHE": {"unit": "V", "min": None, "max": None},
    "cell_voltage_V": {"unit": "V", "min": 0.0, "max": None},
    "tafel_slope_mV_dec": {"unit": "mV/dec", "min": 0.0, "max": None},
    "mass_activity": {"unit": None, "min": 0.0, "max": None},
    "tof_s-1": {"unit": "s^-1", "min": 0.0, "max": None},
    "ecsa_cm2": {"unit": "cm2", "min": 0.0, "max": None},
    "stability_h": {"unit": "h", "min": 0.0, "max": None},
    "retention_pct": {"unit": "%", "min": 0.0, "max": 100.0},
    "energy_efficiency_pct": {"unit": "%", "min": 0.0, "max": 100.0},
    "carbon_efficiency_pct": {"unit": "%", "min": 0.0, "max": 100.0},
    # 2026-12-18 语义归并补充：此前这些量大量落在 other（Cdl/Rct/CO2 吸附量）
    # 或 descriptor_value（计算记录）。词表是 AI 归并结果沉淀，不是前置白名单；
    # 语义归类由 AI 提议 + 独立 AI 复核，程序只校验枚举/单位/范围。
    "double_layer_capacitance_mF_cm2": {"unit": "mF/cm2", "min": 0.0, "max": None},
    "charge_transfer_resistance_ohm_cm2": {"unit": "ohm*cm2", "min": 0.0, "max": None},
    "co2_adsorption_mmol_g": {"unit": "mmol/g", "min": 0.0, "max": None},
    "adsorption_energy_eV": {"unit": "eV", "min": None, "max": None},
    "reaction_free_energy_eV": {"unit": "eV", "min": None, "max": None},
    "activation_barrier_eV": {"unit": "eV", "min": 0.0, "max": None},
    "limiting_potential_V": {"unit": "V", "min": None, "max": None},
    "orbital_energy_eV": {"unit": "eV", "min": None, "max": None},
    # 计算论文原文以 Hartree (Ha) 报告的量（AI 提议 + 独立复核后沉淀）：
    "cumulative_gibbs_free_energy_Ha": {
        "unit": "Ha",
        "min": None,
        "max": None,
        "desc": "沿反应路径以 CO2=0 为参考的累积相对吉布斯自由能 ΔG（Ha）",
    },
    "single_species_gibbs_free_energy_Ha": {
        "unit": "Ha",
        "min": None,
        "max": None,
        "desc": "单个物种/中间体的吉布斯自由能绝对值（Ha），不是反应能垒",
    },
    "orbital_energy_Ha": {
        "unit": "Ha",
        "min": None,
        "max": None,
        "desc": "中间体的 HOMO 或 LUMO 轨道能级（Ha），HOMO/LUMO 由 basis_key 区分；不是能隙",
    },
    "descriptor_value": {"unit": None, "min": None, "max": None},
    "other": {"unit": None, "min": None, "max": None},
}

# ---------------------------------------------------------------------------
# 电位参比：标准电位（V vs SHE，25 °C）
# 仅用于明确给出参比电极类型的换算；不确定时不换算。
# ---------------------------------------------------------------------------

REFERENCE_POTENTIALS_VS_SHE: dict[str, float] = {
    "SHE": 0.0,
    "NHE": 0.0,
    "SCE": 0.241,
    "Ag/AgCl(sat. KCl)": 0.197,
    "Ag/AgCl(3 M KCl)": 0.210,
    "Ag/AgCl(1 M KCl)": 0.235,
    "Hg/HgO(1 M KOH)": 0.098,
    "Hg/Hg2SO4(sat. K2SO4)": 0.640,
}

NERNST_SLOPE_V_PER_PH_25C = 0.05916

# ---------------------------------------------------------------------------
# 问题代码（便于程序、人工和检索统一）
# ---------------------------------------------------------------------------

ISSUE_CODES = (
    "E_DOC_ID_MISSING",
    "E_INVALID_ARTICLE_TYPE",
    "E_INVALID_STREAM",
    "E_REVIEW_MAINLINE_MISSING",
    "E_INVALID_REVIEW_MAINLINE",
    "E_INVALID_MAIN_FOCUS",
    "E_UNKNOWN_FACET_FIELD",
    "E_UNKNOWN_FACET_VALUE",
    "E_DUPLICATE_SAMPLE_ID",
    "E_DUPLICATE_CONDITION_ID",
    "E_DUPLICATE_MEASUREMENT_ID",
    "E_UNKNOWN_SAMPLE",
    "E_UNKNOWN_CONDITION",
    "E_UNKNOWN_METRIC",
    "E_INVALID_METRIC_VALUE",
    "E_INVALID_UNIT",
    "E_EVIDENCE_MISSING",
    "E_QUOTE_MISSING",
    "E_QUOTE_NOT_FOUND",
    "E_INVALID_EVIDENCE_LEVEL",
    "E_INVALID_VERIFICATION",
    "E_INVALID_ROLE",
    "E_INVALID_ORIGIN",
    "E_INVALID_MISSING_REASON",
    "E_MISSING_REASON",
    "E_REVIEW_PRIMARY_MEASUREMENT",
    "E_DERIVED_FROM_UNKNOWN",
    "E_MAIN_ENTITY_UNKNOWN",
    "E_CLAIM_SUPPORT_UNKNOWN",
    "W_PRIMARY_MODEL_MARKDOWN_ONLY",
    "W_MAIN_EVIDENCE_MISSING",
    "W_CONFLICT",
    "W_AMBIGUOUS_MAIN",
    "W_UNKNOWN_BLOCK",
    "W_POTENTIAL_NOT_CONVERTED",
    "W_UNIT_NOT_CONVERTED",
    "W_UNIT_UNKNOWN",
    "W_CONDITION_INHERITED",
    "W_MISSING_CONDITION",
    "W_MISSING_SAMPLE",
    "W_MISSING_FIELD",
    "W_DERIVED_MEASUREMENT",
    "W_BLOCK_REASSIGNED",
    "E_PROVENANCE_INVALID",
    "W_METRIC_RECLASSIFIED",
    "W_QUANTITY_PROPOSED",
    "W_SEMANTIC_MERGE_APPLIED",
)

ISSUE_CODES_SET = frozenset(ISSUE_CODES)

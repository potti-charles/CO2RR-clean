"""The nine review-reading lenses agreed in discussion.

These are prompts/evaluation lenses, not a mandatory per-unit classification.
A unit may have zero, one or several of them. Only the semantic AI assigns them.
"""

from __future__ import annotations

ASPECTS: dict[str, str] = {
    "timeline": "研究方向的时间轴、阶段演进与研究思路的转折",
    "conclusion": "结论性总结、共识判断、适用条件与边界",
    "method_standard": "方法规范、测量与报告标准、操作建议、对照要求",
    "evidence_critique": "证据评判、纠偏、争议、过度推论与不确定性",
    "integration": "跨尺度、跨领域整合与转化、统一解释框架",
    "agenda": "议程设定、路线图、未来方向、立场倡导",
    "reference_learning": "系统参考、教程、概念/术语澄清、分类体系",
    "history": "历史谱系、起源考证、学术传承、人物与纪念策展",
    "method_limits": "技术/方法选型、能力边界、局限与伪影",
}

ASPECT_ORDER: tuple[str, ...] = tuple(ASPECTS)


def aspect_guide() -> str:
    """Return the nine lenses in a compact prompt-friendly form."""

    return "\n".join(f"- {key}: {label}" for key, label in ASPECTS.items())


def aspect_labels(aspects: list[str] | tuple[str, ...]) -> list[str]:
    return [ASPECTS.get(item, item) for item in aspects]


__all__ = ["ASPECTS", "ASPECT_ORDER", "aspect_guide", "aspect_labels"]

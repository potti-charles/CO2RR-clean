"""确定性标准化：单位、电位参比、派生值。

模型只负责给出原始数值与原始单位；这里只做可解释的算术换算。
"""

from __future__ import annotations

import math
import re
from typing import Any

from .constants import (
    METRIC_SPECS,
    MISSING_REASONS,
    NERNST_SLOPE_V_PER_PH_25C,
    PROVENANCE_VALUES,
)
from .models import ConditionSet, Document, Issue, Measurement
from .tiers import assign_tiers


def _unit_key(unit: str) -> str:
    text = (unit or "").strip().lower()
    text = text.replace("µ", "u").replace("μ", "u")
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("ω", "ohm")  # Ω 小写后的希腊字母统一成 ASCII
    text = text.replace("°", "")
    text = text.replace(" ", "").replace("^", "").replace("·", "")
    text = text.replace("⁻", "-").replace("¹", "1").replace("²", "2")
    return text


_PERCENT = {"%", "percent", "pct", "百分比"}
_FRACTION = {"fraction", "ratio", "比例"}
_MA_CM2 = {"ma/cm2", "macm-2", "macm2"}
_A_CM2 = {"a/cm2", "acm-2", "acm2"}
_UA_CM2 = {"ua/cm2", "uacm-2", "uacm2"}
_MA_M2 = {"ma/m2", "mam-2", "mam2"}
_A_M2 = {"a/m2", "am-2", "am2"}
_MV_DEC = {"mv/dec", "mvdec-1", "mvdecade-1", "mvdecade"}
_V_DEC = {"v/dec", "vdec-1", "vdecade-1", "vdecade"}
_MF_CM2 = {"mf/cm2", "mfcm-2", "mfcm2", "uf/cm2x1000"}
_OHM_CM2 = {"ohm*cm2", "ohmcm2", "ohmcm-2", "ohm·cm2", "ohmcm²", "ωcm2"}
_MMOL_G = {"mmol/g", "mmolg-1", "mmolg", "mmol/gcat"}
_EV = {"ev", "electronvolt", "electronvolts"}
_BARS = {"bar": 1.0, "atm": 1.01325, "kpa": 0.01, "mpa": 10.0, "hpa": 0.001, "psi": 0.0689476}
_HOURS = {
    "h": 1.0,
    "hr": 1.0,
    "hrs": 1.0,
    "hour": 1.0,
    "hours": 1.0,
    "min": 1.0 / 60.0,
    "minute": 1.0 / 60.0,
    "minutes": 1.0 / 60.0,
    "s": 1.0 / 3600.0,
    "sec": 1.0 / 3600.0,
    "second": 1.0 / 3600.0,
    "seconds": 1.0 / 3600.0,
    "d": 24.0,
    "day": 24.0,
    "days": 24.0,
}


def convert_unit(value: float, unit: str, target: str) -> tuple[float | None, str, str | None]:
    """把 value(unit) 转为 target。

    返回 (converted, unit_used, error)。error 非空表示没有换算成功，
    调用方应保留原值，不要悄悄换单位。
    """
    if value is None:
        return None, unit, "value is None"
    if not math.isfinite(float(value)):
        return None, unit, f"invalid numeric value: {value!r}"
    u = _unit_key(unit)
    t = _unit_key(target)
    if not u:
        return None, unit, "unit missing"
    if u == t:
        return float(value), target, None

    if t in _PERCENT:
        if u in _PERCENT:
            return float(value), target, None
        if u in _FRACTION:
            return float(value) * 100.0, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t == "ma/cm2":
        if u in _MA_CM2:
            return float(value), target, None
        if u in _A_CM2:
            return float(value) * 1000.0, target, None
        if u in _UA_CM2:
            return float(value) / 1000.0, target, None
        if u in _MA_M2:
            return float(value) * 0.0001, target, None
        if u in _A_M2:
            return float(value) * 0.1, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t == "v":
        if u in {"v", "volt", "volts"}:
            return float(value), target, None
        if u in {"vvsrhe", "vvs.rhe", "vrhe", "v/rhe", "voltsvsrhe"}:
            return float(value), target, None
        if u in {"mv", "millivolt", "millivolts"}:
            return float(value) / 1000.0, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t == "mv":
        if u in {"mv", "millivolt", "millivolts"}:
            return float(value), target, None
        if u in {"v", "volt", "volts"}:
            return float(value) * 1000.0, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t in _MV_DEC:
        if u in _MV_DEC:
            return float(value), target, None
        if u in _V_DEC:
            return float(value) * 1000.0, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t in _MF_CM2:
        if u in _MF_CM2:
            return float(value), target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t in _OHM_CM2:
        if u in _OHM_CM2:
            return float(value), target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t in _MMOL_G:
        if u in _MMOL_G:
            return float(value), target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t in _EV:
        if u in _EV:
            return float(value), target, None
        if u in {"kj/mol", "kjmol-1"}:
            return float(value) / 96.485, target, None
        if u in {"kcal/mol", "kcalmol-1"}:
            return float(value) * 0.0433641, target, None
        if u in {"ha", "hartree", "hartrees"}:
            return float(value) * 27.2114, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t == "bar":
        if u in _BARS:
            return float(value) * _BARS[u], target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t == "h":
        if u in _HOURS:
            return float(value) * _HOURS[u], target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t == "cm2":
        if u in {"cm2"}:
            return float(value), target, None
        if u in {"m2"}:
            return float(value) * 10000.0, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    if t == "s-1":
        if u in {"s-1", "1/s"}:
            return float(value), target, None
        if u in {"min-1", "1/min"}:
            return float(value) / 60.0, target, None
        if u in {"h-1", "1/h"}:
            return float(value) / 3600.0, target, None
        return None, unit, f"cannot convert {unit!r} to {target!r}"

    return None, unit, f"no conversion rule for {unit!r} -> {target!r}"


def _reference_potential(reference: str) -> tuple[float | None, str | None]:
    """返回参比电极相对 SHE 的电位，以及需要记录的假设。"""
    raw = (reference or "").strip()
    if not raw:
        return None, "reference electrode missing"
    compact = re.sub(r"[\s_]+", "", raw).lower()
    if "rhe" in compact:
        return 0.0, "reference is RHE; no conversion needed"
    if "ag/agcl" in compact or "agcl" in compact:
        if "sat" in compact or "饱和" in compact:
            return 0.197, "Ag/AgCl(sat. KCl)=0.197 V vs SHE at 25 °C"
        if "3m" in compact or "3mol" in compact:
            return 0.210, "Ag/AgCl(3 M KCl)=0.210 V vs SHE at 25 °C"
        if "1m" in compact or "1mol" in compact:
            return 0.235, "Ag/AgCl(1 M KCl)=0.235 V vs SHE at 25 °C"
        return None, "Ag/AgCl filling solution not specified"
    if "sce" in compact or "甘汞" in compact or "calomel" in compact:
        return 0.241, "SCE=0.241 V vs SHE at 25 °C"
    if "hg/hgo" in compact or "hgo" in compact or "氧化汞" in compact:
        return 0.098, "Hg/HgO(1 M KOH)=0.098 V vs SHE at 25 °C (assumed 1 M KOH)"
    if "hg2so4" in compact or "hgso4" in compact or "硫酸亚汞" in compact:
        return 0.640, "Hg/Hg2SO4(sat. K2SO4)=0.640 V vs SHE at 25 °C"
    if "she" in compact or "nhe" in compact:
        return 0.0, f"{raw} treated as SHE/NHE"
    return None, f"unknown reference electrode: {raw!r}"


def convert_potential_to_rhe(
    value: float | None,
    reference: str,
    ph: float | None,
    temperature_c: float | None = None,
) -> tuple[float | None, list[str], str | None]:
    """E_applied vs RHE = E_applied + E_ref_vs_SHE + slope(T) * pH."""
    if value is None:
        return None, [], "potential value missing"
    ref_vs_she, note = _reference_potential(reference)
    if note:
        if note.startswith("reference is RHE"):
            return float(value), [note], None
    if ref_vs_she is None:
        return None, [], note or "unknown reference electrode"
    if ph is None:
        return None, [], "pH missing; cannot convert to RHE"

    temperature_k = (temperature_c + 273.15) if temperature_c is not None else 298.15
    slope = 2.302585092994046 * 8.314462618 * temperature_k / 96485.33212
    converted = float(value) + ref_vs_she + slope * float(ph)
    notes = [
        f"E_RHE = E_applied + E_ref_vs_SHE + {slope:.5f} * pH",
        f"E_applied={value} V; reference={reference}; E_ref_vs_SHE={ref_vs_she} V; pH={ph}",
        f"temperature={temperature_k - 273.15:.2f} C; "
        "bulk pH assumed to represent the local reaction environment",
    ]
    if note:
        notes.append(note)
    return converted, notes, None


def _standardize_measurement(m: Measurement) -> list[Issue]:
    issues: list[Issue] = []
    if m.value is None and m.value_original is None:
        return issues

    if m.value_original is None and m.value is not None:
        m.value_original = m.value
        m.unit_original = m.unit

    source_value = m.value_original
    source_unit = m.unit_original or m.unit
    spec = METRIC_SPECS.get(m.metric)
    if source_value is None:
        return issues
    if spec is None:
        m.value = source_value
        m.unit = source_unit
        return issues

    target = spec.get("unit")
    if target is None:
        m.value = source_value
        m.unit = source_unit
        return issues

    converted, used_unit, error = convert_unit(source_value, source_unit, str(target))
    if error is None and converted is not None:
        m.value = converted
        m.unit = str(target)
    else:
        m.value = source_value
        m.unit = source_unit
        issues.append(
            Issue(
                code="W_UNIT_NOT_CONVERTED",
                message=error or "unit conversion failed",
                severity="warning",
                owner_type="measurement",
                owner_id=m.measurement_id,
                evidence=f"{source_value} {source_unit} -> {target}",
            )
        )
    return issues


def _standardize_condition(c: ConditionSet) -> list[Issue]:
    issues: list[Issue] = []
    if c.potential_V_RHE is None and c.potential_original_V is not None:
        converted, notes, error = convert_potential_to_rhe(
            c.potential_original_V,
            c.potential_reference,
            c.electrolyte_pH,
            c.temperature_C,
        )
        if converted is not None:
            c.potential_V_RHE = converted
            c.provenance["potential_V_RHE"] = "derived"
            c.notes.extend(notes)
        else:
            issues.append(
                Issue(
                    code="W_POTENTIAL_NOT_CONVERTED",
                    message=error or "potential conversion failed",
                    severity="warning",
                    owner_type="condition_set",
                    owner_id=c.condition_id,
                    evidence=(
                        f"{c.potential_original_V} V vs {c.potential_reference}; "
                        f"pH={c.electrolyte_pH}"
                    ),
                )
            )
    elif c.potential_V_RHE is not None and c.potential_original_V is not None:
        converted, notes, error = convert_potential_to_rhe(
            c.potential_original_V,
            c.potential_reference,
            c.electrolyte_pH,
            c.temperature_C,
        )
        if converted is not None and abs(converted - c.potential_V_RHE) > 0.02:
            issues.append(
                Issue(
                    code="W_CONFLICT",
                    message=(
                        "potential_V_RHE 与原文电位/参比/pH 换算结果不一致："
                        f"given={c.potential_V_RHE}, computed={converted:.4f}"
                    ),
                    severity="warning",
                    owner_type="condition_set",
                    owner_id=c.condition_id,
                    evidence="; ".join(notes),
                )
            )
        elif converted is not None:
            c.potential_V_RHE = converted
            c.provenance["potential_V_RHE"] = "derived"
            for note in notes:
                if note not in c.notes:
                    c.notes.append(note)

    for key, value in list(c.provenance.items()):
        if value not in PROVENANCE_VALUES:
            issues.append(
                Issue(
                    code="E_PROVENANCE_INVALID",
                    message=f"provenance[{key}]={value!r} 不在允许值中",
                    severity="error",
                    owner_type="condition_set",
                    owner_id=c.condition_id,
                )
            )
    for key, value in list(c.missing.items()):
        if value not in MISSING_REASONS:
            issues.append(
                Issue(
                    code="E_INVALID_MISSING_REASON",
                    message=f"missing[{key}]={value!r} 不在允许值中",
                    severity="error",
                    owner_type="condition_set",
                    owner_id=c.condition_id,
                )
            )
    return issues


def derive_partial_current_densities(doc: Document) -> list[Issue]:
    """确定性派生 j_partial = j_total * FE / 100。

    只基于同一篇文档、同一条件集、同一样品的 total_current_density 与 FE；
    找不到唯一 j_total 时不猜。
    """
    issues: list[Issue] = []
    totals: dict[tuple[str, str], list[Measurement]] = {}
    for measurement in doc.measurements:
        if measurement.metric != "total_current_density_mA_cm2":
            continue
        if measurement.value is None:
            continue
        totals.setdefault((measurement.sample_id, measurement.condition_id), []).append(
            measurement
        )

    existing = {
        (m.sample_id, m.condition_id, m.product)
        for m in doc.measurements
        if m.metric == "partial_current_density_mA_cm2"
    }
    added: list[Measurement] = []
    for fe in list(doc.measurements):
        if fe.metric != "fe_pct" or fe.value is None or not fe.product:
            continue
        if fe.origin not in ("this_work_experimental", "control"):
            continue
        key = (fe.sample_id, fe.condition_id, fe.product)
        if key in existing:
            continue
        candidates = totals.get((fe.sample_id, fe.condition_id), [])
        if len(candidates) != 1:
            continue
        total = candidates[0]
        j_total = total.value
        if j_total is None:
            continue
        evidence = []
        seen = set()
        for item in [*fe.evidence, *total.evidence]:
            marker = (item.block_id, item.quote)
            if marker not in seen:
                seen.add(marker)
                evidence.append(item)
        added.append(
            Measurement(
                measurement_id=f"{fe.measurement_id}::j_partial",
                sample_id=fe.sample_id,
                condition_id=fe.condition_id,
                product=fe.product,
                product_role=fe.product_role,
                metric="partial_current_density_mA_cm2",
                value=float(j_total) * float(fe.value) / 100.0,
                unit="mA/cm2",
                value_original=None,
                unit_original="",
                record_role=fe.record_role,
                origin=fe.origin,
                is_main=fe.is_main,
                basis=total.basis or fe.basis,
                normalization=fe.normalization,
                derived_from=[fe.measurement_id, total.measurement_id],
                uncertainty=dict(fe.uncertainty),
                confidence="high",
                evidence=evidence,
                missing={},
            )
        )
        existing.add(key)
    if added:
        doc.measurements.extend(added)
        issues.append(
            Issue(
                code="W_DERIVED_MEASUREMENT",
                message=f"派生 {len(added)} 条 partial_current_density 记录",
                severity="warning",
                owner_type="document",
                owner_id=doc.doc_id,
            )
        )
    return issues


def standardize_document(doc: Document) -> tuple[Document, list[Issue]]:
    """原地标准化 doc，返回 doc 和标准化过程产生的 issue。"""
    issues: list[Issue] = []
    for measurement in doc.measurements:
        issues.extend(_standardize_measurement(measurement))
    for condition in doc.condition_sets:
        issues.extend(_standardize_condition(condition))
    issues.extend(derive_partial_current_densities(doc))
    assign_tiers(doc)
    return doc, issues

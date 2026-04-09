"""
HPDC Casting – Defect Diagnosis Engine
========================================
When a defect is predicted, this module explains:
  • Which parameters are out of normal range
  • How far out they are (severity)
  • Whether they are too high or too low
  • A plain-English explanation of what likely went wrong
"""

import os
import numpy as np
import joblib

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR  = os.path.join(BASE_DIR, "model")

# ── Load normal stats once ────────────────────────────────────
try:
    NORMAL_STATS = joblib.load(os.path.join(MODEL_DIR, "normal_stats.pkl"))
except FileNotFoundError:
    NORMAL_STATS = None

# ── Human-readable names and engineering context ──────────────
PARAM_META = {
    "Status": {
        "label"     : "Machine Status",
        "unit"      : "",
        "high_msg"  : "Machine is in an abnormal operating state. Check for alarms or error codes.",
        "low_msg"   : "Machine status code is lower than normal — verify machine is in correct mode.",
        "normal_msg": "Machine status is normal.",
    },
    "Lo_V": {
        "label"     : "Low Velocity (plunger slow phase)",
        "unit"      : "m/s",
        "high_msg"  : "Slow-phase velocity too HIGH → metal entering too fast in slow phase → air entrapment risk → porosity.",
        "low_msg"   : "Slow-phase velocity too LOW → insufficient metal flow in slow phase → incomplete fill risk.",
        "normal_msg": "Low velocity is within normal range.",
    },
    "Hi_V": {
        "label"     : "High Velocity (plunger fast phase)",
        "unit"      : "m/s",
        "high_msg"  : "Fast-phase velocity too HIGH → turbulent metal flow → air bubbles trapped → porosity.",
        "low_msg"   : "Fast-phase velocity too LOW → metal may solidify before cavity fills → cold shut / misrun.",
        "normal_msg": "High velocity is within normal range.",
    },
    "V_rise": {
        "label"     : "Velocity Rise Rate",
        "unit"      : "m/s²",
        "high_msg"  : "Velocity rise too FAST → sudden acceleration causes turbulence and gas entrapment.",
        "low_msg"   : "Velocity rise too SLOW → sluggish transition from slow to fast phase → incomplete cavity fill.",
        "normal_msg": "Velocity rise rate is within normal range.",
    },
    "Intensify": {
        "label"     : "Intensification Pressure",
        "unit"      : "bar",
        "high_msg"  : "Intensification pressure too HIGH → excessive force may cause flash or die damage.",
        "low_msg"   : "Intensification pressure too LOW → shrinkage porosity — metal not compacted enough during solidification.",
        "normal_msg": "Intensification pressure is within normal range.",
    },
    "P_rise": {
        "label"     : "Pressure Rise Rate",
        "unit"      : "bar/s",
        "high_msg"  : "Pressure rise too FAST → hydraulic shock → wave reflections in metal → porosity.",
        "low_msg"   : "Pressure rise too SLOW → pressure builds too late → shrinkage not compensated → porosity.",
        "normal_msg": "Pressure rise rate is within normal range.",
    },
    "Biscuit_Thick": {
        "label"     : "Biscuit Thickness",
        "unit"      : "mm",
        "high_msg"  : "Biscuit too THICK → excess metal in sleeve → incorrect shot volume → overfill / flash.",
        "low_msg"   : "Biscuit too THIN → insufficient metal in sleeve → underfill → shrinkage porosity.",
        "normal_msg": "Biscuit thickness is within normal range.",
    },
    "Cast_pressure": {
        "label"     : "Cast Pressure",
        "unit"      : "bar",
        "high_msg"  : "Cast pressure too HIGH → die stress, possible flash or cracking.",
        "low_msg"   : "Cast pressure too LOW → insufficient packing → shrinkage voids and porosity.",
        "normal_msg": "Cast pressure is within normal range.",
    },
    "Metal_temperature": {
        "label"     : "Metal Temperature",
        "unit"      : "°C",
        "high_msg"  : "Metal temperature too HIGH → excess dissolved gas in melt → gas porosity on solidification.",
        "low_msg"   : "Metal temperature too LOW → premature solidification → cold shuts and misruns.",
        "normal_msg": "Metal temperature is within normal range.",
    },
    "prev_defect": {
        "label"     : "Previous Shot Defect",
        "unit"      : "",
        "high_msg"  : "Previous shot had a defect → process conditions not yet stable → HIGH risk of repeat defect.",
        "low_msg"   : "",
        "normal_msg": "Previous shot was clean.",
    },
}

SEVERITY_LEVELS = [
    (3.0, "CRITICAL",  "🔴"),
    (2.0, "HIGH",      "🟠"),
    (1.0, "MEDIUM",    "🟡"),
    (0.5, "LOW",       "🟢"),
]

def _severity(z_score: float):
    az = abs(z_score)
    for threshold, label, icon in SEVERITY_LEVELS:
        if az >= threshold:
            return label, icon
    return "NORMAL", "⚪"


def diagnose(data_dict: dict, features: list, model_type: str = "full") -> dict:
    """
    Analyse each feature value against the normal operating range.
    Returns a structured diagnosis with per-parameter findings.

    Parameters
    ----------
    data_dict : dict   — feature name → value (same keys as features list)
    features  : list   — list of feature names used by the model
    model_type: str    — "full" or "early"

    Returns
    -------
    dict with keys:
        root_causes   : list of the top faulty parameters (sorted by severity)
        all_findings  : list of findings for every parameter
        summary       : plain-English one-liner
        severity      : overall severity (CRITICAL / HIGH / MEDIUM / LOW)
    """
    if NORMAL_STATS is None:
        return {"error": "normal_stats.pkl not found — re-run training/train.py"}

    findings = []

    for feat in features:
        if feat not in NORMAL_STATS["mean"]:
            continue

        value  = float(data_dict.get(feat, 0))
        mean   = NORMAL_STATS["mean"][feat]
        std    = NORMAL_STATS["std"][feat]
        q05    = NORMAL_STATS["q05"][feat]
        q95    = NORMAL_STATS["q95"][feat]

        # Z-score: how many standard deviations from normal mean
        z = (value - mean) / std if std > 0 else 0.0

        direction = "HIGH" if z > 0 else "LOW"
        sev_label, sev_icon = _severity(z)

        meta = PARAM_META.get(feat, {})

        # Choose the right message
        if feat == "prev_defect":
            message = meta["high_msg"] if value == 1 else meta["normal_msg"]
        elif sev_label == "NORMAL":
            message = meta.get("normal_msg", "Within normal range.")
        elif direction == "HIGH":
            message = meta.get("high_msg", f"{feat} is above normal range.")
        else:
            message = meta.get("low_msg", f"{feat} is below normal range.")

        findings.append({
            "parameter"   : feat,
            "label"       : meta.get("label", feat),
            "unit"        : meta.get("unit", ""),
            "value"       : round(value, 3),
            "normal_mean" : round(mean, 2),
            "normal_range": f"{round(q05,1)} – {round(q95,1)}",
            "z_score"     : round(z, 2),
            "direction"   : direction,
            "severity"    : sev_label,
            "severity_icon": sev_icon,
            "is_anomaly"  : sev_label != "NORMAL",
            "message"     : message,
        })

    # Sort: anomalies first, then by abs z-score descending
    findings.sort(key=lambda x: (not x["is_anomaly"], -abs(x["z_score"])))

    root_causes = [f for f in findings if f["is_anomaly"]]

    # Overall severity = worst individual severity
    overall = "NORMAL"
    for sev, _, _ in SEVERITY_LEVELS:
        if any(abs(f["z_score"]) >= sev for f in findings):
            overall = next(l for t, l, _ in SEVERITY_LEVELS if abs(max(findings, key=lambda x: abs(x["z_score"]))["z_score"]) >= t)
            break

    # Plain-English summary
    if not root_causes:
        summary = "All parameters are within normal operating range. Defect may be due to prev_defect history or subtle combined effects."
    else:
        top = root_causes[0]
        direction_word = "above" if top["direction"] == "HIGH" else "below"
        summary = (
            f"Primary cause: {top['label']} is {direction_word} normal range "
            f"(value={top['value']}{top['unit']}, normal={top['normal_mean']}{top['unit']}). "
        )
        if len(root_causes) > 1:
            others = ", ".join(f["label"] for f in root_causes[1:3])
            summary += f"Also check: {others}."

    return {
        "model_type" : model_type,
        "root_causes": root_causes,
        "all_findings": findings,
        "summary"    : summary,
        "overall_severity": overall,
        "anomaly_count": len(root_causes),
    }

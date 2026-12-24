from __future__ import annotations

from pharmabot_features.outputs import CRITICAL_RISK, WARNING_RISK, WARNING_RUL_H


def wear_level(rul_h: float, risk: float) -> str | None:
    """Alert severity for one prediction. Overview, table and 3D view use the same limits."""
    if risk >= CRITICAL_RISK:
        return "critical"
    if risk >= WARNING_RISK or rul_h < WARNING_RUL_H:
        return "warning"
    return None

from __future__ import annotations


def wear_level(rul_h: float, risk: float) -> str | None:
    """Alert severity for one prediction. Overview, table and 3D view use the same limits."""
    if risk >= 0.5:
        return "critical"
    if risk >= 0.15 or rul_h < 336:
        return "warning"
    return None

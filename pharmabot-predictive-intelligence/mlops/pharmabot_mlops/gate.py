"""Decides whether a freshly trained model may be offered for promotion.

The gate never deploys anything. It archives models that are clearly worse than the champion
and leaves the final click to a person.
"""

from __future__ import annotations

# metric, whether lower is better, relative slack against the champion, name and format to show
RULES = {
    "prognosis": [
        ("mae_last30d_h", True, 0.02, "error in the last 30 days of life", "{:.0f} h"),
        ("risk_pr_auc", False, 0.02, "PR-AUC for failures within 7 days", "{:.3f}"),
    ],
    "anomaly": [
        ("pr_auc", False, 0.02, "PR-AUC for faults", "{:.3f}"),
        ("false_alarm_rate", True, 0.5, "false alarm rate", "{:.1%}"),
    ],
}


def passes(task: str, new: dict, champion: dict | None) -> tuple[bool, str]:
    if champion is None:
        return True, "no champion to compare with"
    for metric, lower_better, slack, name, fmt in RULES[task]:
        a, b = new[metric], champion[metric]
        worse = a > b * (1 + slack) if lower_better else a < b * (1 - slack)
        if worse:
            return False, f"{name} is {fmt.format(a)}, the champion has {fmt.format(b)}"
    return True, "at least as good as the champion on every gated metric"

"""Turn temperatures and model scores into one fault per module.

These thresholds are Studio demo settings, not a published inspection standard.
"""

from __future__ import annotations

LABELS = [
    "Cell",
    "Cell-Multi",
    "Cracking",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "Shadowing",
    "Diode",
    "Diode-Multi",
    "Vegetation",
    "Soiling",
    "Offline-Module",
    "No-Anomaly",
]


def severity_for(delta_t: float, delta_min: float = 10.0, delta_high: float = 20.0) -> str:
    if delta_t >= delta_high:
        return "high"
    if delta_t >= delta_min:
        return "medium"
    return "low"


def is_fault(probs: dict[str, float] | None, delta_t: float, delta_min: float = 10.0) -> bool:
    if delta_t >= delta_min:
        return True
    if not probs:
        return False
    return (1.0 - float(probs.get("No-Anomaly", 1.0))) >= 0.5


def best_label(probs: dict[str, float] | None) -> tuple[str | None, float | None]:
    if not probs:
        return None, None
    ranked = sorted(
        ((name, float(score)) for name, score in probs.items() if name != "No-Anomaly"),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        return None, None
    return ranked[0]

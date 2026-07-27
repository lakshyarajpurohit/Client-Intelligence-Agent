"""
Deterministic, LLM-free extraction of hard numbers from the transcript
(sleep hours, water litres, step counts, symptom-day flags).

Why this exists as a separate module instead of just asking the LLM: numbers
like "8,000 steps" or "4 litres" are either explicitly in the text or they
aren't — there is nothing to *reason about*. Handing that to an LLM adds a
hallucination surface for zero benefit. This mirrors the deterministic-policy-
engine pattern (rules for anything that has one right answer, LLM only for
genuine judgment calls) rather than routing everything through the model.

Every number this module reports can be traced back to a regex match against
the actual transcript text — there is no interpretation step to get wrong.
"""

import re
import statistics
from dataclasses import dataclass, field
from typing import List, Optional

DAY_BLOCK_RE = re.compile(r"Day\s+(\d+)\b(.*?)(?=Day\s+\d+\b|\Z)", re.IGNORECASE | re.DOTALL)

SLEEP_RE = re.compile(
    r"(?:sleep|slept)[^.\n]{0,45}?(\d+(?:\.\d+)?)\s*hours?", re.IGNORECASE
)
WATER_RE = re.compile(
    r"water[^.\n]{0,20}?(\d+(?:\.\d+)?)\s*(?:litres?|liters?|l\b)", re.IGNORECASE
)
STEPS_RE = re.compile(
    r"steps?[^.\n]{0,15}?([\d,]{3,6})|([\d,]{3,6})\s*steps?", re.IGNORECASE
)

SYMPTOM_KEYWORDS = [
    "acidity", "bloating", "bloated", "stress", "stressful", "exhaust",
    "tired", "fatigue", "low energy", "feeling low", "pressure", "sleep for days",
]


@dataclass
class DayMetrics:
    day: int
    sleep_hours: Optional[float] = None
    water_litres: Optional[float] = None
    steps: Optional[int] = None
    symptom_flagged: bool = False
    symptom_terms: List[str] = field(default_factory=list)


def _parse_steps(match: re.Match) -> Optional[int]:
    raw = match.group(1) or match.group(2)
    if not raw:
        return None
    try:
        return int(raw.replace(",", ""))
    except ValueError:
        return None


def extract_daily_metrics(transcript: str) -> List[DayMetrics]:
    """Parse each 'Day N ... ' block and pull out whatever hard numbers/symptom
    mentions are explicitly present. Anything not explicitly stated stays None
    — this function never estimates or fills gaps."""
    days: List[DayMetrics] = []

    for match in DAY_BLOCK_RE.finditer(transcript):
        day_num = int(match.group(1))
        block = match.group(2)
        block_lower = block.lower()

        metrics = DayMetrics(day=day_num)

        sleep_match = SLEEP_RE.search(block)
        if sleep_match:
            metrics.sleep_hours = float(sleep_match.group(1))

        water_match = WATER_RE.search(block)
        if water_match:
            metrics.water_litres = float(water_match.group(1))

        steps_match = STEPS_RE.search(block)
        if steps_match:
            metrics.steps = _parse_steps(steps_match)

        found_terms = [kw for kw in SYMPTOM_KEYWORDS if kw in block_lower]
        if found_terms:
            metrics.symptom_flagged = True
            metrics.symptom_terms = found_terms

        days.append(metrics)

    return days


def summarize_telemetry(daily_metrics: List[DayMetrics]) -> dict:
    """Roll up per-day metrics into the headline numbers shown on the
    dashboard. Every value here is either a real aggregate of logged data, or
    explicitly reported as missing — never a filled-in guess."""
    total_days = len(daily_metrics)

    sleep_values = [d.sleep_hours for d in daily_metrics if d.sleep_hours is not None]
    water_values = [d.water_litres for d in daily_metrics if d.water_litres is not None]
    step_values = [d.steps for d in daily_metrics if d.steps is not None]
    symptom_days = sum(1 for d in daily_metrics if d.symptom_flagged)

    return {
        "total_days": total_days,
        "avg_sleep_hours": round(statistics.mean(sleep_values), 1) if sleep_values else None,
        "sleep_days_logged": len(sleep_values),
        "peak_water_litres": max(water_values) if water_values else None,
        "water_days_logged": len(water_values),
        "peak_steps": max(step_values) if step_values else None,
        "steps_days_logged": len(step_values),
        "symptom_days": symptom_days,
        "symptom_day_fraction": f"{symptom_days}/{total_days}" if total_days else "0/0",
    }
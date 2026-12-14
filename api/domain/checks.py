"""Check results and the collector every stage uses to record them (one place, no repetition)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from api.config import Settings

Severity = Literal["blocking", "warning", "alert"]


class CheckResult(BaseModel):
    name: str
    passed: bool
    value: Any = None
    requirement: str
    severity: Severity
    message: str = ""


class StageReport(BaseModel):
    stage: Literal["image_checks", "face_checks"]
    passed: bool
    checks: list[CheckResult]

    @property
    def alerts(self) -> list[str]:
        return [c.message for c in self.checks if not c.passed and c.severity == "alert" and c.message]

    @property
    def failures(self) -> list[str]:
        return [c.message or c.name for c in self.checks if not c.passed and c.severity == "blocking"]


class CheckCollector:
    """Records checks for one stage; severity comes from the configured policy."""

    def __init__(self, stage: str, settings: Settings):
        self.stage, self.settings, self.checks = stage, settings, []

    def add(self, name: str, passed: bool, value: Any, requirement: str, message: str = "") -> bool:
        self.checks.append(CheckResult(name=name, passed=bool(passed), value=_plain(value),
                                       requirement=requirement, severity=self.settings.severity(name),
                                       message=message))
        return bool(passed)

    def range(self, name, value, lo, hi, message="") -> bool:
        return self.add(name, lo <= value <= hi, value, f"{lo} - {hi}", message)

    def at_least(self, name, value, minimum, unit="", message="") -> bool:
        return self.add(name, value >= minimum, value, f">= {minimum}{unit}", message)

    def at_most(self, name, value, maximum, unit="", message="") -> bool:
        return self.add(name, value <= maximum, value, f"<= {maximum}{unit}", message)

    @property
    def blocked(self) -> bool:
        return any(not c.passed and c.severity == "blocking" for c in self.checks)

    def report(self) -> StageReport:
        return StageReport(stage=self.stage, passed=not self.blocked, checks=self.checks)


def _plain(v):
    if isinstance(v, (float, np.floating)):
        return round(float(v), 3)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v

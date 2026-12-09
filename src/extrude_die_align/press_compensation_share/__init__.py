"""Compatibility alias for :mod:`extrude_die_align.press_share_cohort` (compensation name)."""

from __future__ import annotations

import sys

from extrude_die_align import press_share_cohort as _core

sys.modules[f"{__name__}.contracts"] = _core.contracts
sys.modules[f"{__name__}.service"] = _core.service

from extrude_die_align.press_share_cohort import (  # noqa: E402
    GroupCompensation,
    PressAnnealAlert,
    PressCompensationPublication,
    PressCompensationRegistry,
    PressShareConfig,
    PressShareCheckService,
    PressShareReport,
    PressSharePlanner,
    analyze_press_sharing,
)

PressCompensationShareService = PressShareCheckService
SharedCompensationRegistry = PressCompensationRegistry
CompensationShareReport = PressShareReport

__all__ = [
    "CompensationShareReport",
    "GroupCompensation",
    "PressAnnealAlert",
    "PressCompensationPublication",
    "PressCompensationRegistry",
    "PressCompensationShareService",
    "PressShareCheckService",
    "PressShareConfig",
    "PressSharePlanner",
    "PressShareReport",
    "SharedCompensationRegistry",
    "analyze_press_sharing",
]

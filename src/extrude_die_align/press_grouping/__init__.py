"""Compatibility alias for :mod:`extrude_die_align.press_share_cohort` (grouping naming)."""

from __future__ import annotations

import sys

from extrude_die_align import press_share_cohort as _core

sys.modules[f"{__name__}.contracts"] = _core.contracts
sys.modules[f"{__name__}.service"] = _core.service

from extrude_die_align.press_share_cohort import (  # noqa: E402
    PressShareConfig,
    PressShareCheckService,
    PressShareReport,
    PressSharePlanner,
    PressCompensationRegistry,
    analyze_press_sharing,
)

PressGroupingService = PressShareCheckService
PressGroupPlanner = PressSharePlanner
PressGroupingReport = PressShareReport
PressGroupRegistry = PressCompensationRegistry

__all__ = [
    "PressGroupPlanner",
    "PressGroupRegistry",
    "PressGroupingReport",
    "PressGroupingService",
    "PressCompensationRegistry",
    "PressShareConfig",
    "PressShareCheckService",
    "PressSharePlanner",
    "PressShareReport",
    "analyze_press_sharing",
]

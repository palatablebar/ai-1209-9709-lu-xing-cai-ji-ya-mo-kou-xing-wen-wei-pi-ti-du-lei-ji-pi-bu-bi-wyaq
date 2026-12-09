"""Compatibility alias for :mod:`extrude_die_align.press_share_cohort` (grouping name)."""

from __future__ import annotations

import sys

from extrude_die_align import press_share_cohort as _core

sys.modules[f"{__name__}.contracts"] = _core.contracts
sys.modules[f"{__name__}.service"] = _core.service

from extrude_die_align.press_share_cohort import (  # noqa: E402
    GroupCompensation,
    PressAnnealAlert,
    PressCheckReport,
    PressCompensationPublication,
    PressCompensationRegistry,
    PressEvidence,
    PressRiskEvaluator,
    PressShareConfig,
    PressShareCheckService,
    PressShareGroup,
    PressSharePlanner,
    PressSharePlan,
    PressShareReport,
    analyze_press_sharing,
)

PressShareGroupService = PressShareCheckService
PressGroupingService = PressSharePlanner
PressGroupingReport = PressShareReport
PressGroupRegistry = PressCompensationRegistry

__all__ = [
    "GroupCompensation",
    "PressAnnealAlert",
    "PressCheckReport",
    "PressCompensationPublication",
    "PressCompensationRegistry",
    "PressEvidence",
    "PressRiskEvaluator",
    "PressShareConfig",
    "PressShareCheckService",
    "PressShareGroup",
    "PressShareGroupService",
    "PressSharePlanner",
    "PressSharePlan",
    "PressShareReport",
    "PressGroupingService",
    "PressGroupingReport",
    "PressGroupRegistry",
    "analyze_press_sharing",
]

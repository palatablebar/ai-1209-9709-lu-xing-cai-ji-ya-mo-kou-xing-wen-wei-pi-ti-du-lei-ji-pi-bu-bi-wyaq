"""Compatibility alias for :mod:`extrude_die_align.press_share_cohort`.

The canonical implementation lives in ``press_share_cohort``; this package re-exports the
same contracts and services so callers using the domain term "press sharing" can import
it under ``press_sharing``.
"""

from __future__ import annotations

import sys

from extrude_die_align import press_share_cohort as _core

# Mirror the canonical submodules so ``extrude_die_align.press_sharing.service`` and
# ``extrude_die_align.press_sharing.contracts`` resolve to the real implementation.
sys.modules[f"{__name__}.contracts"] = _core.contracts
sys.modules[f"{__name__}.service"] = _core.service

from extrude_die_align.press_share_cohort import (  # noqa: E402
    GroupCompensation,
    PressAnnealAlert,
    PressAssignment,
    PressCheckReport,
    PressCompensationPublication,
    PressCompensationRegistry,
    PressEvidence,
    PressPlanGroup,
    PressRiskEvaluator,
    PressShareConfig,
    PressShareCheckService,
    PressShareGroup,
    PressSharePlanner,
    PressSharePlan,
    PressShareReport,
    PressPublicationConflict,
    alert_id_for,
    analyze_press_sharing,
    canonical_json,
    coerce_observations,
    stable_digest,
)

PressSharingService = PressShareCheckService
PressSharingRegistry = PressCompensationRegistry
PressSharingReport = PressShareReport
PressSharingPublication = PressCompensationPublication

__all__ = [
    "GroupCompensation",
    "PressAnnealAlert",
    "PressAssignment",
    "PressCheckReport",
    "PressCompensationPublication",
    "PressCompensationRegistry",
    "PressEvidence",
    "PressPlanGroup",
    "PressRiskEvaluator",
    "PressShareConfig",
    "PressShareCheckService",
    "PressShareGroup",
    "PressSharePlanner",
    "PressSharePlan",
    "PressShareReport",
    "PressPublicationConflict",
    "PressSharingPublication",
    "PressSharingRegistry",
    "PressSharingReport",
    "PressSharingService",
    "alert_id_for",
    "analyze_press_sharing",
    "canonical_json",
    "coerce_observations",
    "stable_digest",
]

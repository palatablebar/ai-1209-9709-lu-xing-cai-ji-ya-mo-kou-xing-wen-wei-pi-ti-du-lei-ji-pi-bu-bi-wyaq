"""Press-cohort compensation sharing and press-level isolation package."""

from .contracts import (
    GroupCompensation,
    PressAnnealAlert,
    PressAssignment,
    PressCheckReport,
    PressCompensationPublication,
    PressEvidence,
    PressPlanGroup,
    PressShareConfig,
    PressShareGroup,
    PressSharePlan,
    PressShareReport,
    PressPublicationConflict,
    alert_id_for,
    canonical_json,
    stable_digest,
)
from .service import (
    PressCompensationRegistry,
    PressRiskEvaluator,
    PressShareCheckService,
    PressSharePlanner,
    analyze_press_sharing,
    coerce_observations,
    judge_press_sharing,
    load_press_share_config,
)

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
    "alert_id_for",
    "analyze_press_sharing",
    "canonical_json",
    "coerce_observations",
    "judge_press_sharing",
    "load_press_share_config",
    "stable_digest",
]

# Descriptive aliases for callers that name the capability "press sharing" rather than
# "press share cohort".
PressSharingService = PressShareCheckService
PressSharingRegistry = PressCompensationRegistry
PressCohortPlanner = PressSharePlanner
PressGroupingPlanner = PressSharePlanner
PressShareService = PressShareCheckService
PressCheckService = PressShareCheckService
PressCohortService = PressShareCheckService
PressGroupingService = PressShareCheckService
PressShareOrchestrator = PressShareCheckService
PressPublication = PressCompensationPublication
PressSharingReport = PressShareReport
PressShareResult = PressShareReport
PressCheckResult = PressShareReport
PressCohortConfig = PressShareConfig
evaluate_press_sharing = analyze_press_sharing
run_press_share_check = analyze_press_sharing

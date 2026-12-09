"""Horizontal aluminum extrusion die-exit temperature alignment and micro-batch gradient accumulation."""

from extrude_die_align.billet_batch_in import BilletBatchIngestor, BilletObservation
from extrude_die_align.billet_bench_fuzz import BilletBenchFuzzService, ExtrudePipelineRunner
from extrude_die_align.die_check_audit import DieCheckAuditService
from extrude_die_align.die_shard_combiner import DieShardCombinerService
from extrude_die_align.extrude_state_wal import DieRulePolicy, ExtrudeStateWalService
from extrude_die_align.profile_temp_accum import ProfileTempAccumService
from extrude_die_align.ram_padding_zero import RamPaddingMaskService
from extrude_die_align.tearing_risk_gate import TearingRiskGateService

__version__ = "0.1.0"

__all__ = [
    "BilletBatchIngestor",
    "BilletBenchFuzzService",
    "BilletObservation",
    "DieCheckAuditService",
    "DieRulePolicy",
    "DieShardCombinerService",
    "ExtrudePipelineRunner",
    "ExtrudeStateWalService",
    "ProfileTempAccumService",
    "RamPaddingMaskService",
    "TearingRiskGateService",
    "__version__",
]

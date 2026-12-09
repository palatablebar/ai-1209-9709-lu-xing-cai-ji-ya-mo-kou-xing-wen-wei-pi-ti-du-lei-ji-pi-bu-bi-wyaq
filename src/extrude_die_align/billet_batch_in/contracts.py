from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "billet_temp_c",
    "ram_speed_mm_s",
    "container_temp_c",
    "die_bearing_temp_c",
    "extrusion_ratio",
)


@dataclass(frozen=True)
class BilletObservation:
    press_id: str
    lot_id: str
    billet_id: str
    seq_no: int
    ts_ms: int
    billet_temp_c: float
    ram_speed_mm_s: float
    container_temp_c: float
    die_bearing_temp_c: float
    extrusion_ratio: float
    exit_temp_rise_c: float
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str, str, int, int]:
        return (self.press_id, self.lot_id, self.billet_id, int(self.seq_no), int(self.is_padding))

    def raw_feature_tuple(self) -> tuple[float, ...]:
        return (
            float(self.billet_temp_c),
            float(self.ram_speed_mm_s),
            float(self.container_temp_c),
            float(self.die_bearing_temp_c),
            float(self.extrusion_ratio),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "press_id": self.press_id,
            "lot_id": self.lot_id,
            "billet_id": self.billet_id,
            "seq_no": self.seq_no,
            "ts_ms": self.ts_ms,
            "billet_temp_c": self.billet_temp_c,
            "ram_speed_mm_s": self.ram_speed_mm_s,
            "container_temp_c": self.container_temp_c,
            "die_bearing_temp_c": self.die_bearing_temp_c,
            "extrusion_ratio": self.extrusion_ratio,
            "exit_temp_rise_c": self.exit_temp_rise_c,
            "is_padding": self.is_padding,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BilletObservation:
        is_pad = bool(raw.get("is_padding", False))
        return cls(
            press_id=str(raw.get("press_id", "PAD" if is_pad else "PRESS-01")),
            lot_id=str(raw.get("lot_id", "PAD" if is_pad else "LOT-01")),
            billet_id=str(raw.get("billet_id", "PAD" if is_pad else "B-000")),
            seq_no=int(raw.get("seq_no", 0)),
            ts_ms=int(raw.get("ts_ms", 0)),
            billet_temp_c=float(raw.get("billet_temp_c", 0.0)),
            ram_speed_mm_s=float(raw.get("ram_speed_mm_s", 0.0)),
            container_temp_c=float(raw.get("container_temp_c", 0.0)),
            die_bearing_temp_c=float(raw.get("die_bearing_temp_c", 0.0)),
            extrusion_ratio=float(raw.get("extrusion_ratio", 0.0)),
            exit_temp_rise_c=float(raw.get("exit_temp_rise_c", 0.0)),
            is_padding=is_pad,
        )


@dataclass(frozen=True)
class MicroBatchSlice:
    slice_index: int
    shard_id: int
    observations: tuple[BilletObservation, ...]
    valid_slot_count: int
    padding_slot_count: int


@dataclass(frozen=True)
class WindowIngestionReport:
    batch_id: str
    accepted: tuple[BilletObservation, ...]
    micro_batches: tuple[MicroBatchSlice, ...]
    rejected_future_count: int
    rejected_expired_count: int
    total_input_count: int
    padding_added_count: int
    window_start_ms: int
    window_end_ms: int

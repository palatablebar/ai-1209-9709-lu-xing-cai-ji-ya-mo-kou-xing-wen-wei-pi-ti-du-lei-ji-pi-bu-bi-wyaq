from __future__ import annotations

import hashlib
import json
from typing import Iterable, Sequence

from .contracts import BilletObservation, MicroBatchSlice, WindowIngestionReport


class BilletBatchIngestor:
    """Ingests horizontal extrusion billet records, enforces time windows, and chunks micro-batches."""

    def assign_press_shard(self, press_id: str, num_shards: int) -> int:
        shards = max(1, int(num_shards))
        digest = hashlib.blake2b(press_id.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % shards

    def filter_time_window(
        self,
        records: Iterable[BilletObservation],
        window_start_ms: int,
        window_end_ms: int,
        allow_late_ms: int = 60000,
    ) -> tuple[list[BilletObservation], int, int]:
        if window_end_ms < window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        lower_bound = window_start_ms - max(0, int(allow_late_ms))
        accepted: list[BilletObservation] = []
        future_rejected = 0
        expired_rejected = 0
        for rec in records:
            if rec.is_padding:
                continue
            if rec.ts_ms > window_end_ms:
                future_rejected += 1
                continue
            if rec.ts_ms < lower_bound:
                expired_rejected += 1
                continue
            accepted.append(rec)
        return accepted, future_rejected, expired_rejected

    def canonical_sort(self, records: Iterable[BilletObservation]) -> list[BilletObservation]:
        return sorted(records, key=lambda rec: rec.canonical_key())

    def make_padding_slot(self, shard_id: int, slice_index: int, slot_index: int) -> BilletObservation:
        return BilletObservation(
            press_id=f"PAD-SHARD-{shard_id}",
            lot_id="PAD",
            billet_id=f"PAD-{slice_index}-{slot_index}",
            seq_no=slot_index,
            ts_ms=0,
            billet_temp_c=0.0,
            ram_speed_mm_s=0.0,
            container_temp_c=0.0,
            die_bearing_temp_c=0.0,
            extrusion_ratio=0.0,
            exit_temp_rise_c=0.0,
            is_padding=True,
        )

    def chunk_micro_batches(
        self,
        records: Sequence[BilletObservation],
        micro_batch_size: int,
        shard_id: int = 0,
        pad_to_full: bool = False,
    ) -> tuple[list[MicroBatchSlice], int]:
        size = max(1, int(micro_batch_size))
        slices: list[MicroBatchSlice] = []
        padding_added = 0
        if not records:
            if pad_to_full:
                pads = tuple(self.make_padding_slot(shard_id, 0, i) for i in range(size))
                slices.append(
                    MicroBatchSlice(
                        slice_index=0,
                        shard_id=shard_id,
                        observations=pads,
                        valid_slot_count=0,
                        padding_slot_count=size,
                    )
                )
                padding_added += size
            return slices, padding_added

        for idx, offset in enumerate(range(0, len(records), size)):
            chunk = list(records[offset : offset + size])
            pad_cnt = sum(1 for item in chunk if item.is_padding)
            valid_cnt = len(chunk) - pad_cnt
            if pad_to_full and len(chunk) < size:
                needed = size - len(chunk)
                for slot_i in range(needed):
                    chunk.append(self.make_padding_slot(shard_id, idx, slot_i))
                pad_cnt += needed
                padding_added += needed
            slices.append(
                MicroBatchSlice(
                    slice_index=idx,
                    shard_id=shard_id,
                    observations=tuple(chunk),
                    valid_slot_count=valid_cnt,
                    padding_slot_count=pad_cnt,
                )
            )
        return slices, padding_added

    def ingest_batch(
        self,
        batch_id: str,
        raw_records: Iterable[BilletObservation],
        window_start_ms: int,
        window_end_ms: int,
        allow_late_ms: int = 60000,
        micro_batch_size: int = 32,
        num_shards: int = 4,
        pad_to_full: bool = True,
        sort_canonical: bool = True,
    ) -> WindowIngestionReport:
        raw_list = list(raw_records)
        in_window, future_cnt, expired_cnt = self.filter_time_window(
            raw_list, window_start_ms, window_end_ms, allow_late_ms=allow_late_ms
        )
        ordered = self.canonical_sort(in_window) if sort_canonical else list(in_window)

        by_shard: dict[int, list[BilletObservation]] = {}
        for rec in ordered:
            sid = self.assign_press_shard(rec.press_id, num_shards)
            by_shard.setdefault(sid, []).append(rec)

        all_slices: list[MicroBatchSlice] = []
        total_pad = 0
        next_slice_idx = 0
        for sid in sorted(by_shard):
            shard_slices, pad_cnt = self.chunk_micro_batches(
                by_shard[sid], micro_batch_size, shard_id=sid, pad_to_full=pad_to_full
            )
            total_pad += pad_cnt
            for sl in shard_slices:
                all_slices.append(
                    MicroBatchSlice(
                        slice_index=next_slice_idx,
                        shard_id=sl.shard_id,
                        observations=sl.observations,
                        valid_slot_count=sl.valid_slot_count,
                        padding_slot_count=sl.padding_slot_count,
                    )
                )
                next_slice_idx += 1

        if not all_slices and pad_to_full:
            empty_slices, pad_cnt = self.chunk_micro_batches(
                [], micro_batch_size, shard_id=0, pad_to_full=True
            )
            all_slices.extend(empty_slices)
            total_pad += pad_cnt

        return WindowIngestionReport(
            batch_id=batch_id,
            accepted=tuple(ordered),
            micro_batches=tuple(all_slices),
            rejected_future_count=future_cnt,
            rejected_expired_count=expired_cnt,
            total_input_count=len(raw_list),
            padding_added_count=total_pad,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
        )

    def compute_payload_digest(
        self,
        batch_id: str,
        rule_version: str,
        window_start_ms: int,
        window_end_ms: int,
        records: Sequence[BilletObservation],
    ) -> str:
        canonical_rows = [rec.to_dict() for rec in self.canonical_sort(r for r in records if not r.is_padding)]
        blob = json.dumps(
            {
                "batch_id": batch_id,
                "rule_version": rule_version,
                "window_start_ms": window_start_ms,
                "window_end_ms": window_end_ms,
                "records": canonical_rows,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

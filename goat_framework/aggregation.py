"""Per-track aggregation state — majority vote for painted body numbers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TrackState:
    track_id: int
    number_votes: Counter = field(default_factory=Counter)
    number_observations: int = 0   # raw count (independent of confidence weight)
    first_frame: Optional[int] = None
    last_frame: Optional[int] = None
    frames_seen: int = 0
    # Best-confidence snapshot: (confidence, frame_idx, crop_bgr).
    best_snapshot: Optional[tuple[float, int, Any]] = None

    def observe_number(self, digits: str, confidence: float,
                       frame_idx: int = -1, crop=None) -> None:
        # Weight votes by confidence (scaled 1..10).
        self.number_votes[digits] += max(1, int(confidence * 10))
        self.number_observations += 1
        if crop is not None:
            if self.best_snapshot is None or confidence > self.best_snapshot[0]:
                self.best_snapshot = (confidence, frame_idx, crop.copy())

    def touch(self, frame_idx: int) -> None:
        if self.first_frame is None:
            self.first_frame = frame_idx
        self.last_frame = frame_idx
        self.frames_seen += 1

    @property
    def final_number(self) -> Optional[str]:
        if not self.number_votes:
            return None
        return self.number_votes.most_common(1)[0][0]

    @property
    def number_stability(self) -> float:
        if not self.number_votes:
            return 0.0
        total = sum(self.number_votes.values())
        winner = self.number_votes.most_common(1)[0][1]
        return winner / total if total else 0.0

    def confident_number(self, min_observations: int, min_stability: float) -> Optional[str]:
        """Return ``final_number`` only when it clears both gates."""
        num = self.final_number
        if num is None:
            return None
        if self.number_observations < min_observations:
            return None
        if self.number_stability < min_stability:
            return None
        return num


class Aggregator:
    def __init__(self) -> None:
        self.tracks: Dict[int, TrackState] = {}

    def get(self, track_id: int) -> TrackState:
        state = self.tracks.get(track_id)
        if state is None:
            state = TrackState(track_id=track_id)
            self.tracks[track_id] = state
        return state

    # ------------------------------------------------------------------ #
    def merged_by_number(
        self,
        min_frames: int = 3,
        absorb_unnamed: bool = True,
        min_unnamed_frames: int = 15,
        min_observations: int = 1,
        min_stability: float = 0.0,
    ) -> List[dict]:
        """Merge tracks that share an OCR'd number, deduplicating fragments."""
        groups: Dict[str, List[TrackState]] = defaultdict(list)
        unnamed: List[TrackState] = []

        for st in self.tracks.values():
            if st.frames_seen < min_frames:
                continue
            num = st.confident_number(min_observations, min_stability)
            if num is None:
                unnamed.append(st)
            else:
                groups[num].append(st)

        def _span(sts: List[TrackState]) -> tuple[int, int]:
            starts = [s.first_frame for s in sts if s.first_frame is not None]
            ends = [s.last_frame for s in sts if s.last_frame is not None]
            return (min(starts) if starts else 0, max(ends) if ends else 0)

        spans = {num: _span(sts) for num, sts in groups.items()}

        leftover_unnamed: List[TrackState] = []
        if absorb_unnamed and groups:
            for st in unnamed:
                if st.first_frame is None or st.last_frame is None:
                    continue
                best_num, best_overlap = None, 0
                for num, (s, e) in spans.items():
                    overlap = max(0, min(st.last_frame, e) - max(st.first_frame, s))
                    if overlap > best_overlap:
                        best_num, best_overlap = num, overlap
                if best_num is not None and best_overlap > 0:
                    groups[best_num].append(st)
                    spans[best_num] = _span(groups[best_num])
                else:
                    leftover_unnamed.append(st)
        else:
            leftover_unnamed = unnamed

        merged: List[dict] = []
        for num, sts in groups.items():
            total_votes = sum(v for s in sts for v in s.number_votes.values())
            winning_votes = sum(s.number_votes[num] for s in sts)
            observations = sum(s.number_observations for s in sts)
            snaps = [s.best_snapshot for s in sts if s.best_snapshot is not None]
            best_snap = max(snaps, key=lambda x: x[0]) if snaps else None
            merged.append({
                "goat_id": num,
                "track_ids": sorted(s.track_id for s in sts),
                "final_number": num,
                "number_stability": winning_votes / total_votes if total_votes else 0.0,
                "number_observations": observations,
                "first_frame": min(s.first_frame for s in sts if s.first_frame is not None),
                "last_frame": max(s.last_frame for s in sts if s.last_frame is not None),
                "frames_seen": sum(s.frames_seen for s in sts),
                "best_snapshot": best_snap,
            })

        for st in leftover_unnamed:
            if st.frames_seen < min_unnamed_frames:
                continue
            merged.append({
                "goat_id": f"UNKNOWN_{st.track_id}",
                "track_ids": [st.track_id],
                "final_number": None,
                "number_stability": 0.0,
                "number_observations": st.number_observations,
                "first_frame": st.first_frame,
                "last_frame": st.last_frame,
                "frames_seen": st.frames_seen,
                "best_snapshot": st.best_snapshot,
            })
        merged.sort(key=lambda r: (r["first_frame"] if r["first_frame"] is not None else 0))
        return merged

    # ------------------------------------------------------------------ #
    def single_goat_record(
        self,
        min_track_frames: int = 2,
        min_observations: int = 1,
        min_stability: float = 0.0,
    ) -> Optional[dict]:
        """Collapse ALL tracks into a single goat (video contains one animal).

        Returns ``None`` if no goat was ever detected. When ``min_observations``
        or ``min_stability`` aren't met, ``final_number`` will be ``None`` but
        a record is still returned so the caller can still report the sighting.
        """
        if not self.tracks:
            return None

        pooled_votes: Counter = Counter()
        pooled_observations = 0
        first_frame: Optional[int] = None
        last_frame: Optional[int] = None
        total_frames_seen = 0
        best_snap = None

        for st in self.tracks.values():
            weight = 1.0 if st.frames_seen >= min_track_frames else 0.5
            for digits, votes in st.number_votes.items():
                pooled_votes[digits] += int(votes * weight)
            pooled_observations += st.number_observations
            total_frames_seen += st.frames_seen
            if st.first_frame is not None:
                first_frame = st.first_frame if first_frame is None else min(first_frame, st.first_frame)
            if st.last_frame is not None:
                last_frame = st.last_frame if last_frame is None else max(last_frame, st.last_frame)
            if st.best_snapshot is not None:
                if best_snap is None or st.best_snapshot[0] > best_snap[0]:
                    best_snap = st.best_snapshot

        if pooled_votes:
            candidate = pooled_votes.most_common(1)[0][0]
            total = sum(pooled_votes.values())
            stability = pooled_votes[candidate] / total if total else 0.0
        else:
            candidate = None
            stability = 0.0

        # Apply confidence gates.
        if candidate is not None and (
            pooled_observations < min_observations or stability < min_stability
        ):
            final_number = None
        else:
            final_number = candidate

        return {
            "goat_id": final_number or "UNKNOWN",
            "track_ids": sorted(self.tracks.keys()),
            "final_number": final_number,
            "candidate_number": candidate,  # best guess even if below gates
            "number_stability": stability,
            "number_observations": pooled_observations,
            "first_frame": first_frame,
            "last_frame": last_frame,
            "frames_seen": total_frames_seen,
            "best_snapshot": best_snap,
        }

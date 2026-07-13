"""Unit tests for pure-Python modules (no cv2/torch/paddle needed)."""

from goat_framework.aggregation import Aggregator
from goat_framework.config import Config
from goat_framework.ocr import _extract_digits


def test_number_majority_vote() -> None:
    agg = Aggregator()
    st = agg.get(1)
    for _ in range(10):
        st.touch(0)
    for _ in range(7):
        st.observe_number("42", 0.9)
    st.observe_number("43", 0.6)
    st.observe_number("12", 0.6)
    assert st.final_number == "42"
    assert 0.5 < st.number_stability <= 1.0
    assert st.number_observations == 9


def test_confidence_gates() -> None:
    """A single high-confidence read shouldn't win the goat when min_observations>1."""
    agg = Aggregator()
    st = agg.get(1)
    for f in range(5):
        st.touch(f)
    st.observe_number("77", 0.99)
    assert st.number_stability == 1.0
    # Passes with default gate (1 observation).
    assert st.confident_number(min_observations=1, min_stability=0.5) == "77"
    # Fails when we demand at least 2 observations.
    assert st.confident_number(min_observations=2, min_stability=0.5) is None


def test_track_merge_by_number() -> None:
    agg = Aggregator()
    for tid in (1, 2):
        st = agg.get(tid)
        for f in range(5):
            st.touch(f + tid * 100)
            st.observe_number("07", 0.9)
    merged = agg.merged_by_number(min_frames=1)
    goats = [g for g in merged if g["final_number"] == "07"]
    assert len(goats) == 1
    assert set(goats[0]["track_ids"]) == {1, 2}
    assert goats[0]["number_observations"] == 10


def test_unnamed_track_absorbed_by_overlap() -> None:
    agg = Aggregator()
    named = agg.get(1)
    for f in range(0, 100):
        named.touch(f)
    for _ in range(20):
        named.observe_number("11", 0.9)

    unnamed = agg.get(2)
    for f in range(40, 70):
        unnamed.touch(f)

    merged = agg.merged_by_number(min_frames=1, absorb_unnamed=True, min_unnamed_frames=5)
    assert len(merged) == 1
    row = merged[0]
    assert row["final_number"] == "11"
    assert set(row["track_ids"]) == {1, 2}


def test_tiny_unnamed_dropped_when_no_overlap() -> None:
    agg = Aggregator()
    a = agg.get(1)
    for f in range(0, 20):
        a.touch(f)
    for _ in range(10):
        a.observe_number("22", 0.9)
    b = agg.get(2)
    for f in range(200, 205):
        b.touch(f)

    merged = agg.merged_by_number(min_frames=1, absorb_unnamed=True, min_unnamed_frames=15)
    assert len(merged) == 1
    assert merged[0]["final_number"] == "22"


def test_single_goat_record_collapses_everything() -> None:
    agg = Aggregator()
    for tid, num_votes in ((1, 20), (2, 5)):
        st = agg.get(tid)
        for f in range(tid * 100, tid * 100 + num_votes + 5):
            st.touch(f)
        for _ in range(num_votes):
            st.observe_number("5", 0.9)
    noise = agg.get(3)
    for f in range(500, 510):
        noise.touch(f)
    noise.observe_number("8", 0.6)

    rec = agg.single_goat_record()
    assert rec is not None
    assert rec["final_number"] == "5"
    assert set(rec["track_ids"]) == {1, 2, 3}
    assert rec["number_stability"] > 0.5
    assert rec["number_observations"] == 26


def test_single_goat_record_reports_candidate_when_gate_fails() -> None:
    agg = Aggregator()
    st = agg.get(1)
    for f in range(10):
        st.touch(f)
    st.observe_number("99", 0.95)  # single observation
    rec = agg.single_goat_record(min_observations=3, min_stability=0.5)
    assert rec["final_number"] is None
    assert rec["candidate_number"] == "99"
    assert rec["goat_id"] == "UNKNOWN"


def test_config_json_roundtrip(tmp_path) -> None:
    cfg = Config()
    cfg.detection_conf = 0.11
    cfg.detector_prompts = ("goat", "sirohi goat")
    cfg.number_min_observations = 4
    path = tmp_path / "cfg.json"
    cfg.to_file(str(path))
    loaded = Config.from_file(str(path))
    assert loaded.detection_conf == 0.11
    assert loaded.detector_prompts == ("goat", "sirohi goat")
    assert loaded.number_min_observations == 4


def test_config_has_no_weight_fields() -> None:
    banned = {"extract_weight", "weight_ocr_every_n_frames", "weight_min_value",
              "weight_max_value", "weight_smoothing_window", "motion_gate_px",
              "event_window", "save_event_clips", "draw_weight_overlay"}
    assert banned.isdisjoint(Config.__dataclass_fields__)


def test_extract_digits_normal() -> None:
    assert _extract_digits("42", 4) == "42"
    assert _extract_digits(" 7 ", 4) == "7"
    # OCR confusions.
    assert _extract_digits("OB", 4) == "08"
    assert _extract_digits("Sl", 4) == "51"
    # Too long — rejected.
    assert _extract_digits("12345", 4) is None
    # No digits at all.
    assert _extract_digits("xyz", 4) is None
    assert _extract_digits("", 4) is None


def test_extract_digits_prefers_longest() -> None:
    """When multiple digit groups appear, pick the longest (usually the ID)."""
    assert _extract_digits("3 42 1", 4) == "42"
    assert _extract_digits("goat #1234 tag 5", 4) == "1234"

"""Тесты трекера объектов на основе IoU."""

import numpy as np
import pytest

from ai_use_detection.tracking.iou_tracker import IoUTracker, Track, calculate_iou


def test_calculate_iou_for_identical_boxes() -> None:
    box = [0.0, 0.0, 10.0, 10.0]

    assert calculate_iou(box, box) == pytest.approx(1.0)


def test_calculate_iou_for_non_overlapping_boxes() -> None:
    box_a = [0.0, 0.0, 10.0, 10.0]
    box_b = [20.0, 20.0, 30.0, 30.0]

    assert calculate_iou(box_a, box_b) == pytest.approx(0.0)


def test_calculate_iou_for_partial_overlap() -> None:
    box_a = [0.0, 0.0, 10.0, 10.0]
    box_b = [5.0, 5.0, 15.0, 15.0]

    assert calculate_iou(box_a, box_b) == pytest.approx(25.0 / 175.0)


@pytest.mark.parametrize(
    ("box_a", "box_b"),
    [
        ([0.0, 0.0, 0.0, 10.0], [0.0, 0.0, 10.0, 10.0]),
        ([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0]),
        ([0.0, 0.0, float("nan"), 10.0], [0.0, 0.0, 10.0, 10.0]),
    ],
)
def test_calculate_iou_rejects_invalid_boxes(
    box_a: list[float],
    box_b: list[float],
) -> None:
    with pytest.raises(ValueError):
        calculate_iou(box_a, box_b)


def test_tracker_creates_track_for_new_detection() -> None:
    tracker = IoUTracker()
    tracks = tracker.update([[0.0, 0.0, 10.0, 10.0]])

    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].age == 1
    assert tracks[0].hits == 1
    assert tracks[0].missed_frames == 0
    assert tracks[0].confidence == pytest.approx(1.0)


def test_tracker_preserves_id_for_matching_detection() -> None:
    tracker = IoUTracker(iou_threshold=0.3)

    first_tracks = tracker.update([[0.0, 0.0, 10.0, 10.0]])
    second_tracks = tracker.update([[1.0, 1.0, 11.0, 11.0]])

    assert first_tracks[0].track_id == second_tracks[0].track_id
    assert second_tracks[0].hits == 2
    assert second_tracks[0].age == 2
    assert second_tracks[0].missed_frames == 0


def test_tracker_creates_new_id_for_unmatched_detection() -> None:
    tracker = IoUTracker(iou_threshold=0.5)

    tracker.update([[0.0, 0.0, 10.0, 10.0]])
    tracks = tracker.update([[20.0, 20.0, 30.0, 30.0]])

    assert len(tracks) == 2
    assert {track.track_id for track in tracks} == {1, 2}


def test_tracker_keeps_track_during_temporary_missed_detection() -> None:
    tracker = IoUTracker(max_age=2)

    tracker.update([[0.0, 0.0, 10.0, 10.0]])
    tracks = tracker.update([])

    assert len(tracks) == 1
    assert tracks[0].missed_frames == 1
    assert tracks[0].is_detected is False


def test_tracker_removes_track_after_max_age() -> None:
    tracker = IoUTracker(max_age=2)

    tracker.update([[0.0, 0.0, 10.0, 10.0]])
    tracker.update([])
    tracker.update([])

    assert len(tracker.tracks) == 1

    tracks = tracker.update([])

    assert len(tracks) == 0


def test_tracker_restores_track_after_temporary_missed_detection() -> None:
    tracker = IoUTracker(max_age=2)

    first_tracks = tracker.update([[0.0, 0.0, 10.0, 10.0]])
    tracker.update([])
    restored_tracks = tracker.update([[0.0, 0.0, 10.0, 10.0]])

    assert restored_tracks[0].track_id == first_tracks[0].track_id
    assert restored_tracks[0].hits == 2
    assert restored_tracks[0].missed_frames == 0
    assert restored_tracks[0].is_detected is True


def test_tracker_handles_multiple_objects() -> None:
    tracker = IoUTracker(iou_threshold=0.3)

    first_tracks = tracker.update(
        [
            [0.0, 0.0, 10.0, 10.0],
            [30.0, 30.0, 40.0, 40.0],
        ]
    )
    second_tracks = tracker.update(
        [
            [31.0, 31.0, 41.0, 41.0],
            [1.0, 1.0, 11.0, 11.0],
        ]
    )

    first_ids = {track.track_id for track in first_tracks}
    second_ids = {track.track_id for track in second_tracks}

    assert first_ids == second_ids
    assert len(second_tracks) == 2
    assert all(track.hits == 2 for track in second_tracks)


def test_tracker_uses_detection_confidence() -> None:
    tracker = IoUTracker()

    tracks = tracker.update(
        [[0.0, 0.0, 10.0, 10.0]],
        scores=[0.85],
    )

    assert tracks[0].confidence == pytest.approx(0.85)


def test_tracker_rejects_mismatched_scores() -> None:
    tracker = IoUTracker()

    with pytest.raises(ValueError, match="Количество scores"):
        tracker.update(
            [[0.0, 0.0, 10.0, 10.0]],
            scores=[0.5, 0.8],
        )


def test_tracker_rejects_invalid_confidence() -> None:
    tracker = IoUTracker()

    with pytest.raises(ValueError, match="диапазоне"):
        tracker.update(
            [[0.0, 0.0, 10.0, 10.0]],
            scores=[1.5],
        )


@pytest.mark.parametrize(
    ("iou_threshold", "max_age"),
    [
        (-0.1, 5),
        (1.1, 5),
        (0.3, -1),
    ],
)
def test_tracker_rejects_invalid_configuration(
    iou_threshold: float,
    max_age: int,
) -> None:
    with pytest.raises(ValueError):
        IoUTracker(iou_threshold=iou_threshold, max_age=max_age)


def test_tracker_rejects_invalid_box_coordinates() -> None:
    tracker = IoUTracker()

    with pytest.raises(ValueError, match="положительную ширину"):
        tracker.update([[10.0, 10.0, 5.0, 20.0]])


def test_tracker_accepts_empty_numpy_array() -> None:
    tracker = IoUTracker()
    empty_boxes = np.empty((0, 4), dtype=np.float64)

    tracks = tracker.update(empty_boxes)

    assert tracks == ()


def test_tracker_reset_clears_tracks_and_ids() -> None:
    tracker = IoUTracker()

    tracker.update([[0.0, 0.0, 10.0, 10.0]])
    tracker.reset()
    tracks = tracker.update([[20.0, 20.0, 30.0, 30.0]])

    assert len(tracks) == 1
    assert tracks[0].track_id == 1


def test_track_is_immutable() -> None:
    track = Track(
        track_id=1,
        bbox=(0.0, 0.0, 10.0, 10.0),
        age=1,
        hits=1,
        missed_frames=0,
        confidence=1.0,
    )

    with pytest.raises(AttributeError):
        track.track_id = 2  # type: ignore[misc]

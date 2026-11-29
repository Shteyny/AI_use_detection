"""Трекер объектов на основе метрики Intersection over Union (IoU).

Модуль связывает обнаружения объектов на последовательных кадрах,
сохраняя постоянные идентификаторы объектов между кадрами.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Track:
    """Неизменяемое состояние одного отслеживаемого объекта."""

    track_id: int
    bbox: tuple[float, float, float, float]
    age: int
    hits: int
    missed_frames: int
    confidence: float

    @property
    def is_detected(self) -> bool:
        """Возвращает True, если объект обнаружен на текущем кадре."""
        return self.missed_frames == 0


def calculate_iou(
    box_a: tuple[float, float, float, float] | NDArray[np.float64],
    box_b: tuple[float, float, float, float] | NDArray[np.float64],
) -> float:
    """Вычисляет IoU двух ограничивающих рамок.

    Координаты рамок задаются в формате [x1, y1, x2, y2].
    """
    a = np.asarray(box_a, dtype=np.float64)
    b = np.asarray(box_b, dtype=np.float64)

    if a.shape != (4,) or b.shape != (4,):
        raise ValueError("Каждая рамка должна содержать ровно 4 координаты.")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Координаты рамок должны быть конечными числами.")

    if a[2] <= a[0] or a[3] <= a[1]:
        raise ValueError("Первая рамка имеет некорректные координаты.")

    if b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError("Вторая рамка имеет некорректные координаты.")

    intersection_x1 = max(a[0], b[0])
    intersection_y1 = max(a[1], b[1])
    intersection_x2 = min(a[2], b[2])
    intersection_y2 = min(a[3], b[3])

    intersection_width = max(0.0, intersection_x2 - intersection_x1)
    intersection_height = max(0.0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    union_area = area_a + area_b - intersection_area

    if union_area <= 0.0:
        return 0.0

    return float(intersection_area / union_area)


class IoUTracker:
    """Отслеживает объекты между кадрами по пересечению рамок.

    Сопоставление выполняется жадным алгоритмом: сначала выбираются
    пары с наибольшим IoU, затем исключаются уже использованные треки
    и обнаружения.

    Треки сохраняются до max_age кадров после последнего обнаружения.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 5,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold должен находиться в диапазоне [0, 1].")

        if max_age < 0:
            raise ValueError("max_age не может быть отрицательным.")

        self._iou_threshold = float(iou_threshold)
        self._max_age = max_age
        self._tracks: dict[int, Track] = {}
        self._next_track_id = 1

    @property
    def tracks(self) -> tuple[Track, ...]:
        """Возвращает все существующие треки, включая временно потерянные."""
        return tuple(self._tracks.values())

    def reset(self) -> None:
        """Удаляет все треки и сбрасывает генератор идентификаторов."""
        self._tracks.clear()
        self._next_track_id = 1

    def update(
        self,
        boxes: NDArray[np.float64] | list[list[float]],
        scores: NDArray[np.float64] | list[float] | None = None,
    ) -> tuple[Track, ...]:
        """Обновляет состояние трекера по обнаружениям текущего кадра.

        Args:
            boxes: Рамки объектов в формате [x1, y1, x2, y2].
            scores: Уверенность детектора для каждой рамки.
                Если не указана, используется значение 1.0.

        Returns:
            Все существующие треки, включая временно потерянные.
            Треки, обнаруженные на текущем кадре, имеют missed_frames == 0.
        """
        detection_boxes = self._validate_boxes(boxes)
        detection_scores = self._validate_scores(scores, len(detection_boxes))

        if not self._tracks:
            for box, score in zip(detection_boxes, detection_scores, strict=True):
                self._create_track(box, float(score))

            return self.tracks

        updated_tracks = {
            track_id: Track(
                track_id=track.track_id,
                bbox=track.bbox,
                age=track.age + 1,
                hits=track.hits,
                missed_frames=track.missed_frames + 1,
                confidence=track.confidence,
            )
            for track_id, track in self._tracks.items()
        }

        track_ids = list(updated_tracks)
        track_boxes = [updated_tracks[track_id].bbox for track_id in track_ids]

        candidates: list[tuple[float, int, int]] = []

        for track_index, track_box in enumerate(track_boxes):
            for detection_index, detection_box in enumerate(detection_boxes):
                iou = calculate_iou(track_box, detection_box)

                if iou >= self._iou_threshold:
                    candidates.append((iou, track_index, detection_index))

        candidates.sort(key=lambda candidate: (-candidate[0], candidate[1], candidate[2]))

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()

        for _, track_index, detection_index in candidates:
            if track_index in matched_tracks or detection_index in matched_detections:
                continue

            track_id = track_ids[track_index]
            previous_track = updated_tracks[track_id]

            updated_tracks[track_id] = Track(
                track_id=track_id,
                bbox=tuple(float(value) for value in detection_boxes[detection_index]),
                age=previous_track.age,
                hits=previous_track.hits + 1,
                missed_frames=0,
                confidence=float(detection_scores[detection_index]),
            )

            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

        for detection_index, (box, score) in enumerate(
            zip(detection_boxes, detection_scores, strict=True)
        ):
            if detection_index not in matched_detections:
                new_track = self._create_track(box, float(score))
                updated_tracks[new_track.track_id] = new_track

        self._tracks = {
            track_id: track
            for track_id, track in updated_tracks.items()
            if track.missed_frames <= self._max_age
        }

        return self.tracks

    def _create_track(
        self,
        box: NDArray[np.float64],
        confidence: float,
    ) -> Track:
        """Создаёт новый трек и назначает ему уникальный идентификатор."""
        track = Track(
            track_id=self._next_track_id,
            bbox=tuple(float(value) for value in box),
            age=1,
            hits=1,
            missed_frames=0,
            confidence=confidence,
        )

        self._tracks[track.track_id] = track
        self._next_track_id += 1

        return track

    @staticmethod
    def _validate_boxes(
        boxes: NDArray[np.float64] | list[list[float]],
    ) -> FloatArray:
        """Проверяет форму и координаты массива рамок."""
        array = np.asarray(boxes, dtype=np.float64)

        if array.size == 0:
            return np.empty((0, 4), dtype=np.float64)

        if array.ndim != 2 or array.shape[1] != 4:
            raise ValueError("boxes должен иметь форму (N, 4).")

        if not np.all(np.isfinite(array)):
            raise ValueError("Координаты рамок должны быть конечными числами.")

        if np.any(array[:, 2] <= array[:, 0]) or np.any(array[:, 3] <= array[:, 1]):
            raise ValueError("Каждая рамка должна иметь положительную ширину и высоту.")

        return array

    @staticmethod
    def _validate_scores(
        scores: NDArray[np.float64] | list[float] | None,
        count: int,
    ) -> FloatArray:
        """Проверяет оценки уверенности обнаружений."""
        if scores is None:
            return np.ones(count, dtype=np.float64)

        array = np.asarray(scores, dtype=np.float64)

        if array.shape != (count,):
            raise ValueError("Количество scores должно совпадать с количеством boxes.")

        if not np.all(np.isfinite(array)):
            raise ValueError("Оценки уверенности должны быть конечными числами.")

        if np.any(array < 0.0) or np.any(array > 1.0):
            raise ValueError("Оценки уверенности должны находиться в диапазоне [0, 1].")

        return array

from dataclasses import dataclass
from typing import Optional
from enum import Enum
import numpy as np

class State(Enum):
    PRESENT = 1
    NOT_OBSERVED = 2
    MISSING = 3

@dataclass
class ObjectObservation:
    points_world: np.ndarray
    frame_idx: int
    centroid: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    voxel_keys: set[tuple[int, int, int]]
    feature: Optional[np.ndarray] = None
    semantic_label: Optional[str] = None

@dataclass
class ObjectRecord:
    object_id: int
    centroid: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    voxel_keys: set[tuple[int, int, int]]
    observation_count: int
    first_seen: int     # frame_id
    last_seen: int      # frame_id
    confidence: float   # confidence for object still at the position last seen
    state: State    # PRESENT, NOT_OBSERVED, MISSING
    missing_count: int  # accumulate missing count from last successful observation
    feature_count: int = 0
    feature: Optional[np.ndarray] = None
    semantic_label: Optional[str] = None
    last_points_world: Optional[np.ndarray] = None

class ObjectMemory:
    def __init__(self):
        self.objects: dict[int, ObjectRecord] = {}
        self.next_object_id = 0

    def add_object(self, observation: ObjectObservation):
        object_id = self.next_object_id

        record = ObjectRecord(
            object_id=object_id,
            centroid=observation.centroid.copy(),
            bbox_min=observation.bbox_min.copy(),
            bbox_max=observation.bbox_max.copy(),
            voxel_keys=observation.voxel_keys.copy(),
            observation_count=1,
            last_points_world=observation.points_world.copy(),
            feature_count=(
                1
                if observation.feature is not None
                else 0
            ),
            feature=(
                observation.feature.copy()
                if observation.feature is not None
                else None
            ),
            semantic_label=observation.semantic_label,
            first_seen=observation.frame_idx,
            last_seen=observation.frame_idx,
            confidence=0.6,
            state=State.PRESENT,
            missing_count=0
        )

        self.objects[object_id] = record
        self.next_object_id += 1

        return object_id

    def update_object(
        self, object_id, observation: ObjectObservation
    ):
        record = self.objects[object_id]
        record.centroid = (record.centroid * record.observation_count + observation.centroid) / (record.observation_count + 1)
        record.bbox_min = np.min([record.bbox_min, observation.bbox_min], axis=0)
        record.bbox_max = np.max([record.bbox_max, observation.bbox_max], axis=0)
        record.voxel_keys.update(observation.voxel_keys)
        record.observation_count += 1
        record.last_points_world = observation.points_world.copy()
        if observation.feature is not None:
            if record.feature_count == 0:
                record.feature = observation.feature.copy()
            else:
                n = record.feature_count
                record.feature = (
                    n * record.feature + observation.feature
                ) / (n + 1)

            record.feature_count += 1

    def get_object(self, object_id) -> ObjectRecord:
        return self.objects.get(object_id)

    def get_all_objects(self) -> list[ObjectRecord]:
        return list(self.objects.values())

class TemporalMemoryManager:
    def __init__(
        self, memory: ObjectMemory, *, missing_count_threshold=3, missing_confidence_threshold=0.3
    ):
        self.memory = memory
        self.missing_count_threshold = missing_count_threshold
        self.missing_confidence_threshold = missing_confidence_threshold

    def update_frame(
        self,
        frame_id: int,
        observed_ids: set[int],
        verified_absent_ids: set[int],
    ) -> None:
        for object in self.memory.objects.values():
            if object.object_id in observed_ids:
                if object.first_seen != frame_id:
                    object.confidence = max(0.6, min(1, object.confidence + 0.15))
                    object.last_seen = frame_id
                    object.missing_count = 0
                    object.state = State.PRESENT
            elif object.object_id in verified_absent_ids:
                object.confidence = max(0, object.confidence - 0.2)
                object.missing_count += 1
                object.state = State.NOT_OBSERVED
            else:
                object.state = State.NOT_OBSERVED

            if (
                object.missing_count >= self.missing_count_threshold
                and object.confidence <= self.missing_confidence_threshold
            ):
                object.state = State.MISSING

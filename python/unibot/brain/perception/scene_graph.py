"""Scene graph data structures for runtime grounding."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any
import time


@dataclass
class SceneObject:
    id: str
    label: str
    score: float
    bbox: list[float]  # [x1,y1,x2,y2] pixels in source image
    uv: list[float] = field(default_factory=lambda: [0.5, 0.5])  # center normalized
    camera: str = "observation.images.cam_left_high"
    state: str = "visible"  # visible|held|occluded|unknown
    attrs: dict[str, Any] = field(default_factory=dict)
    track_id: str = ""
    xyz: list[float] | None = None  # optional 3D camera/world coords
    depth_m: float | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneRelation:
    subj: str
    pred: str
    obj: str
    score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneGraph:
    ts_ms: float = field(default_factory=lambda: time.time() * 1000)
    frame_id: str = ""
    instruction: str = ""
    objects: list[SceneObject] = field(default_factory=list)
    relations: list[SceneRelation] = field(default_factory=list)
    targets: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    temporal: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts_ms": self.ts_ms,
            "frame_id": self.frame_id,
            "instruction": self.instruction,
            "objects": [o.to_dict() for o in self.objects],
            "relations": [r.to_dict() for r in self.relations],
            "targets": self.targets,
            "events": self.events,
            "temporal": self.temporal,
            "confidence": self.confidence,
            "source": self.source,
        }

    def find(self, label: str) -> list[SceneObject]:
        l = label.lower()
        return [o for o in self.objects if l in o.label.lower() or o.label.lower() in l]

    def best(self, label: str) -> SceneObject | None:
        cands = self.find(label)
        return max(cands, key=lambda o: o.score) if cands else None

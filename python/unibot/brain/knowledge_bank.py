"""Knowledge bank: long-term memory that grows and shrinks.

The bank holds three kinds of knowledge:

    perceptual   object labels, attribute vocabularies, affordance hints
    procedural   learned movement primitives / phase engrams / adapters
    program      verified mission programs and skill contracts

Entries move through consolidation states, mirroring biological memory:

    buffered      freshly learned, cheap to forget
    consolidated  repeatedly verified, stable, still updatable
    protected     frozen: the "riding a bike" skill that is never relearned

Growth is gated by three self-signals (cf. GrowMoE): novelty of the input,
competence (estimated success) and uncertainty (entropy). Shrinking is driven
by utility (success, recency, reuse) and by merging compatible entries
(Residual-Field Consistency in ResMerge). Updates to shared entries are
guarded by replay *anchors* mined from flight logs, so protected knowledge is
not overwritten (Memory Anchors).

The bank is pure bookkeeping: it stores signatures and references to payload
artifacts, never the tensors themselves, so it stays small and inspectable.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BANK_PATH = REPO_ROOT / "artifacts" / "unibot" / "brain" / "knowledge_bank.json"

KINDS = ("perceptual", "procedural", "program")
STATES = ("buffered", "consolidated", "protected")
EMBODIMENT_DEFAULT = "g1_dex1"


def _now_ms() -> float:
    return time.time() * 1000


def _norm(items: Iterable[str] | None) -> list[str]:
    out: list[str] = []
    for it in items or []:
        s = str(it).strip().lower()
        if s and s not in out:
            out.append(s)
    return out


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


@dataclass
class Signature:
    """What an entry can handle, used for matching new tasks."""
    labels: list[str] = field(default_factory=list)
    verbs: list[str] = field(default_factory=list)
    condition_types: list[str] = field(default_factory=list)
    embodiment: str = EMBODIMENT_DEFAULT

    def __post_init__(self):
        self.labels = _norm(self.labels)
        self.verbs = _norm(self.verbs)
        self.condition_types = _norm(self.condition_types)

    def match(self, other: "Signature") -> float:
        if self.embodiment != other.embodiment:
            return 0.0
        return (
            0.45 * _jaccard(self.labels, other.labels)
            + 0.35 * _jaccard(self.verbs, other.verbs)
            + 0.20 * _jaccard(self.condition_types, other.condition_types)
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Signature":
        return cls(
            labels=list(d.get("labels") or []),
            verbs=list(d.get("verbs") or []),
            condition_types=list(d.get("condition_types") or []),
            embodiment=str(d.get("embodiment") or EMBODIMENT_DEFAULT),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Evidence:
    successes: int = 0
    failures: int = 0
    eval_score: float = 0.0
    last_used_ms: float = 0.0
    last_success_ms: float = 0.0
    anchors: list[str] = field(default_factory=list)  # flight/episode ids replayed before updates

    @property
    def success_rate(self) -> float:
        n = self.successes + self.failures
        return self.successes / n if n else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Evidence":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class KnowledgeEntry:
    id: str
    kind: str
    name: str
    signature: Signature
    payload: dict[str, Any] = field(default_factory=dict)
    consolidation: str = "buffered"
    evidence: Evidence = field(default_factory=Evidence)
    cost_bytes: int = 0
    tags: list[str] = field(default_factory=list)
    created_ms: float = field(default_factory=_now_ms)
    updated_ms: float = field(default_factory=_now_ms)

    def utility(self, half_life_days: float = 30.0, now_ms: float | None = None) -> float:
        """Reuse value: success rate x recency x usage, per byte cost."""
        now = now_ms if now_ms is not None else _now_ms()
        last = self.evidence.last_used_ms or self.updated_ms
        age_days = max(0.0, (now - last) / 86_400_000.0)
        recency = 0.5 ** (age_days / max(half_life_days, 1e-3))
        uses = 1.0 + self.evidence.successes + self.evidence.failures
        reuse = min(1.0, (uses ** 0.5) / 5.0)
        quality = max(self.evidence.success_rate, self.evidence.eval_score)
        cost = max(self.cost_bytes, 1)
        return float((quality * recency * (0.5 + reuse)) / (cost / 1e6) ** 0.25)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "signature": self.signature.to_dict(),
            "payload": self.payload,
            "consolidation": self.consolidation,
            "evidence": self.evidence.to_dict(),
            "cost_bytes": self.cost_bytes,
            "tags": self.tags,
            "created_ms": self.created_ms,
            "updated_ms": self.updated_ms,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "KnowledgeEntry":
        return cls(
            id=str(d["id"]),
            kind=str(d.get("kind", "program")),
            name=str(d.get("name", "")),
            signature=Signature.from_dict(d.get("signature") or {}),
            payload=dict(d.get("payload") or {}),
            consolidation=str(d.get("consolidation", "buffered")),
            evidence=Evidence.from_dict(d.get("evidence") or {}),
            cost_bytes=int(d.get("cost_bytes", 0)),
            tags=_norm(d.get("tags")),
            created_ms=float(d.get("created_ms", _now_ms())),
            updated_ms=float(d.get("updated_ms", _now_ms())),
        )


@dataclass
class BankConfig:
    min_successes_to_consolidate: int = 3
    min_eval_score: float = 0.6
    min_successes_to_protect: int = 6
    match_threshold: float = 0.45
    absorb_threshold: float = 0.6
    prune_utility: float = 0.15
    merge_consistency: float = 0.8
    grow_novelty: float = 0.55
    grow_signals: int = 2  # of novelty / low competence / high entropy


class KnowledgeBank:
    """Persistent, JSON-backed knowledge store with grow/shrink operations."""

    def __init__(self, config: BankConfig | None = None, path: str | Path | None = None):
        self.config = config or BankConfig()
        self.path = Path(path) if path else DEFAULT_BANK_PATH
        self.entries: dict[str, KnowledgeEntry] = {}
        self.history: list[dict[str, Any]] = []
        self.load()

    # ------------------------------------------------------------------ persistence
    def load(self) -> "KnowledgeBank":
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text())
                self.entries = {e["id"]: KnowledgeEntry.from_dict(e) for e in d.get("entries", [])}
                self.history = list(d.get("history") or [])
            except Exception:
                self.entries, self.history = {}, []
        return self

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "summary": self.summary(),
            "entries": [e.to_dict() for e in self.entries.values()],
            "history": self.history[-200:],
        }, indent=1))
        return self.path

    def _log(self, op: str, entry: KnowledgeEntry, **extra: Any) -> None:
        self.history.append({"ts_ms": _now_ms(), "op": op, "id": entry.id, "name": entry.name,
                             "kind": entry.kind, "state": entry.consolidation, **extra})

    # ------------------------------------------------------------------ grow
    def should_grow(self, signature: Signature, novelty: float, competence: float, entropy: float) -> bool:
        """Three-signal growth gate (GrowMoE style)."""
        known = self.match(signature, min_score=self.config.match_threshold)
        if not known:
            return True
        signals = 0
        signals += 1 if novelty >= self.config.grow_novelty else 0
        signals += 1 if competence < 0.5 else 0
        signals += 1 if entropy >= 0.5 else 0
        return signals >= self.config.grow_signals

    def allocate(
        self,
        kind: str,
        name: str,
        signature: Signature,
        payload: dict[str, Any] | None = None,
        cost_bytes: int = 0,
        tags: Iterable[str] | None = None,
    ) -> KnowledgeEntry:
        if kind not in KINDS:
            raise ValueError(f"unknown kind: {kind}")
        e = KnowledgeEntry(
            id=f"kb_{uuid.uuid4().hex[:10]}",
            kind=kind,
            name=name,
            signature=signature,
            payload=dict(payload or {}),
            cost_bytes=int(cost_bytes),
            tags=_norm(tags),
        )
        self.entries[e.id] = e
        self._log("allocate", e, cost_bytes=e.cost_bytes)
        return e

    def absorb(self, entry_id: str, payload: dict[str, Any], cost_bytes: int = 0) -> KnowledgeEntry | None:
        """SPARE-style: extend an existing entry with a residual instead of allocating."""
        e = self.entries.get(entry_id)
        if e is None:
            return None
        e.payload.setdefault("residuals", []).append(payload)
        e.cost_bytes += int(cost_bytes)
        e.updated_ms = _now_ms()
        self._log("absorb", e, cost_bytes=cost_bytes)
        return e

    # ------------------------------------------------------------------ evidence
    def record_outcome(self, entry_id: str, success: bool, anchor_id: str | None = None) -> KnowledgeEntry | None:
        e = self.entries.get(entry_id)
        if e is None:
            return None
        now = _now_ms()
        if success:
            e.evidence.successes += 1
            e.evidence.last_success_ms = now
        else:
            e.evidence.failures += 1
        e.evidence.last_used_ms = now
        if anchor_id and anchor_id not in e.evidence.anchors:
            e.evidence.anchors.append(anchor_id)
            e.evidence.anchors = e.evidence.anchors[-32:]
        e.updated_ms = now
        return e

    def set_eval_score(self, entry_id: str, score: float) -> KnowledgeEntry | None:
        e = self.entries.get(entry_id)
        if e is None:
            return None
        e.evidence.eval_score = float(score)
        e.updated_ms = _now_ms()
        return e

    # ------------------------------------------------------------------ consolidate / protect
    def consolidate(self, entry_id: str) -> bool:
        """Promote a buffered entry once it has been verified enough."""
        e = self.entries.get(entry_id)
        if e is None or e.consolidation != "buffered":
            return False
        c = self.config
        if e.evidence.successes < c.min_successes_to_consolidate:
            return False
        if e.evidence.eval_score < c.min_eval_score:
            return False
        if not e.evidence.anchors:
            # updates must be replayable against anchors from flight logs
            return False
        e.consolidation = "consolidated"
        e.updated_ms = _now_ms()
        self._log("consolidate", e, eval_score=e.evidence.eval_score)
        return True

    def protect(self, entry_id: str) -> bool:
        """Freeze a consolidated entry: the bike-riding skill that is never relearned."""
        e = self.entries.get(entry_id)
        if e is None or e.consolidation != "consolidated":
            return False
        if e.evidence.successes < self.config.min_successes_to_protect:
            return False
        e.consolidation = "protected"
        e.updated_ms = _now_ms()
        self._log("protect", e)
        return True

    # ------------------------------------------------------------------ shrink
    def prune(self, min_utility: float | None = None) -> list[str]:
        """Drop low-utility buffered entries; consolidated/protected are kept."""
        threshold = self.config.prune_utility if min_utility is None else min_utility
        now = _now_ms()
        removed: list[str] = []
        for eid, e in list(self.entries.items()):
            if e.consolidation != "buffered":
                continue
            if e.utility(now_ms=now) < threshold:
                removed.append(eid)
                self._log("prune", e, utility=round(e.utility(now_ms=now), 4))
                del self.entries[eid]
        return removed

    def merge(self, primary_id: str, other_id: str, consistency: float) -> bool:
        """Merge compatible entries (Residual-Field Consistency gate)."""
        a = self.entries.get(primary_id)
        b = self.entries.get(other_id)
        if a is None or b is None or a.id == b.id:
            return False
        if consistency < self.config.merge_consistency:
            return False
        if a.kind != b.kind:
            return False
        a.payload.setdefault("merged_from", []).append(b.id)
        a.evidence.successes += b.evidence.successes
        a.evidence.failures += b.evidence.failures
        a.evidence.eval_score = max(a.evidence.eval_score, b.evidence.eval_score)
        a.evidence.anchors = _norm(a.evidence.anchors + b.evidence.anchors)[-32:]
        a.cost_bytes = max(a.cost_bytes, b.cost_bytes)
        a.updated_ms = _now_ms()
        self._log("merge", a, merged=b.id, consistency=round(consistency, 3))
        del self.entries[b.id]
        return True

    # ------------------------------------------------------------------ query
    def match(self, signature: Signature, min_score: float | None = None) -> list[tuple[float, KnowledgeEntry]]:
        thr = self.config.match_threshold if min_score is None else min_score
        scored = []
        for e in self.entries.values():
            s = e.signature.match(signature)
            if s >= thr:
                scored.append((s, e))
        scored.sort(key=lambda x: (x[0], x[1].evidence.success_rate), reverse=True)
        return scored

    def best(self, signature: Signature) -> KnowledgeEntry | None:
        m = self.match(signature)
        return m[0][1] if m else None

    def by_kind(self, kind: str) -> list[KnowledgeEntry]:
        return [e for e in self.entries.values() if e.kind == kind]

    def by_state(self, state: str) -> list[KnowledgeEntry]:
        return [e for e in self.entries.values() if e.consolidation == state]

    def total_bytes(self) -> int:
        return sum(e.cost_bytes for e in self.entries.values())

    def summary(self) -> dict[str, Any]:
        return {
            "n_entries": len(self.entries),
            "total_bytes": self.total_bytes(),
            "by_kind": {k: len(self.by_kind(k)) for k in KINDS},
            "by_state": {s: len(self.by_state(s)) for s in STATES},
            "n_anchors": sum(len(e.evidence.anchors) for e in self.entries.values()),
        }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Inspect or maintain the knowledge bank")
    ap.add_argument("--bank", default=None, help="bank JSON path")
    ap.add_argument("--prune", action="store_true", help="drop low-utility buffered entries")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    bank = KnowledgeBank(path=args.bank)
    if args.prune:
        removed = bank.prune()
        print(f"pruned {len(removed)} entries")
    print(json.dumps(bank.summary(), indent=1))
    if args.prune:
        print(f"saved {bank.save()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

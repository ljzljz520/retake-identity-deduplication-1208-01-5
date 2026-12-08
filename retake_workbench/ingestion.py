"""Intake / de-duplication engine.

Identity of a recording is (collection_id, content sha).  The first delivery
of a given identity is accepted; every later byte-identical resend sharing a
collection id is flagged as a duplicate and never enters the training set.
Genuine re-takes carry different content, so each one counts as a sample.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Recording


@dataclass(frozen=True)
class IntakeResult:
    rec_id: str
    collection_id: str
    accepted: bool
    reason: str  # new | retake | duplicate
    duplicate_of: str | None


class Intake:
    def __init__(self) -> None:
        # (collection_id, sha) -> first rec_id
        self._seen: dict[tuple[str, str], str] = {}
        self._accepted: dict[str, Recording] = {}
        self._duplicates: list[IntakeResult] = []
        self._results: list[IntakeResult] = []

    def add(self, rec: Recording) -> IntakeResult:
        key = (rec.collection_id, rec.sha)
        if key in self._seen:
            result = IntakeResult(
                rec_id=rec.rec_id,
                collection_id=rec.collection_id,
                accepted=False,
                reason="duplicate",
                duplicate_of=self._seen[key],
            )
            self._duplicates.append(result)
        else:
            self._seen[key] = rec.rec_id
            self._accepted[rec.rec_id] = rec
            reason = "retake" if rec.kind == "retake" else "new"
            result = IntakeResult(
                rec_id=rec.rec_id,
                collection_id=rec.collection_id,
                accepted=True,
                reason=reason,
                duplicate_of=None,
            )
        self._results.append(result)
        return result

    def ingest(self, records: list[Recording]) -> list[IntakeResult]:
        return [self.add(r) for r in records]

    @property
    def accepted(self) -> list[Recording]:
        return list(self._accepted.values())

    @property
    def duplicate_records(self) -> list[IntakeResult]:
        return list(self._duplicates)

    @property
    def results(self) -> list[IntakeResult]:
        return list(self._results)

    @property
    def accepted_count(self) -> int:
        return len(self._accepted)

    @property
    def duplicate_count(self) -> int:
        return len(self._duplicates)

    def accepted_keys(self) -> set[tuple[str, str]]:
        return set(self._seen.keys())

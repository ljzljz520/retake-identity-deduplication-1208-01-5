"""Corpus model and the bundled example collection.

A *collection id* (采集号) identifies one speaker/word collection slot.
Multiple distinct recordings may legitimately share a slot (re-takes); an
exact byte-for-byte resend sharing a collection id is a duplicate delivery.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import audio

SPEAKERS = ("s01", "s02", "s03", "s04")
WORDS = ("apple", "river", "stone", "wind", "lantern")


@dataclass(frozen=True)
class Recording:
    rec_id: str          # unique per delivered record
    collection_id: str   # speaker/word slot, may repeat across takes
    speaker: str
    word: str
    take_no: int
    wav: bytes
    sha: str
    kind: str            # base | retake | duplicate

    @property
    def pcm(self) -> bytes:
        return audio.wav_to_pcm(self.wav)

    def to_dict(self) -> dict:
        return {
            "rec_id": self.rec_id,
            "collection_id": self.collection_id,
            "speaker": self.speaker,
            "word": self.word,
            "take_no": self.take_no,
            "sha": self.sha,
            "kind": self.kind,
        }


def _make(rec_id: str, speaker: str, word: str, take_no: int, kind: str,
          pcm: bytes) -> Recording:
    return Recording(
        rec_id=rec_id,
        collection_id=f"{speaker}/{word}",
        speaker=speaker,
        word=word,
        take_no=take_no,
        wav=audio.pcm_to_wav(pcm),
        sha=audio.content_hash(pcm),
        kind=kind,
    )


def example_records() -> list[Recording]:
    """17 deliveries: 12 base takes, 2 genuine re-takes, 3 duplicate resends."""
    records: list[Recording] = []
    # 12 base collection slots (4 speakers x first 3 words).
    slots = [(sp, w) for sp in SPEAKERS for w in WORDS[:3]]
    base_pcm: dict[str, bytes] = {}
    for idx, (speaker, word) in enumerate(slots):
        pcm = audio.synth_pcm(word=word, speaker=speaker, take=1)
        base_pcm[f"{speaker}/{word}"] = pcm
        records.append(_make(f"r{idx + 1:03d}", speaker, word, 1, "base", pcm))

    # Two genuine re-takes: same collection ids, distinct audio content.
    rt1_pcm = audio.synth_pcm(word="apple", speaker="s01", take=2)
    records.append(_make("r013", "s01", "apple", 2, "retake", rt1_pcm))
    rt2_pcm = audio.synth_pcm(word="stone", speaker="s03", take=2)
    records.append(_make("r014", "s03", "stone", 2, "retake", rt2_pcm))

    # Three duplicate resends: byte-identical copies of earlier base deliveries.
    records.append(_make("r015", "s02", "river", 1, "duplicate",
                         base_pcm["s02/river"]))
    records.append(_make("r016", "s04", "apple", 1, "duplicate",
                         base_pcm["s04/apple"]))
    records.append(_make("r017", "s01", "stone", 1, "duplicate",
                         base_pcm["s01/stone"]))
    return records


def normal_inbox() -> list[Recording]:
    """Scenario A: deliveries arrive interleaved with normal traffic.

    Every duplicate resend is placed after its byte-identical original.
    """
    # Order constraints: r015 after r005, r016 after r010, r017 after r003;
    # retakes r013/r014 stay interleaved so the inbox is not artificially sorted.
    order = ["r001", "r002", "r003", "r017", "r013", "r004", "r005",
             "r015", "r006", "r007", "r008", "r009", "r014", "r010",
             "r016", "r011", "r012"]
    by_id = {r.rec_id: r for r in example_records()}
    return [by_id[rid] for rid in order]


def late_resend_inbox() -> list[Recording]:
    """Scenario B: the identical resends only show up after the main batch."""
    head = [r for r in normal_inbox() if r.kind != "duplicate"]
    tail = [r for r in normal_inbox() if r.kind == "duplicate"]
    return head + tail

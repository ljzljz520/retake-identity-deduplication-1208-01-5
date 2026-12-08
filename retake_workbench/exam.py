"""Blind-listening exam engine built on the re-recorded corpus.

One *question* groups three same-source variants of a single sentence: the
original (原版), a tempo-shifted variant (变速版) and a genuine re-take
(重录版).  All three share one collection id so the question bank can reason
about "同源" material; only one variant is placed on each paper, so the
student never sees which variant they heard.

Students answer with *new sentences from already-learned speakers*: every
option is a recording synthesized for the exam (take 9), never a corpus
delivery.  Pre-listening material is filtered against every same-source
collection id of that paper's questions, and post-submission review unlocks
only the originals of the questions that student actually answered.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from . import audio
from .corpus import SPEAKERS, WORDS

N_PAPERS = 60
QUESTIONS_PER_PAPER = 6
OPTIONS_PER_QUESTION = 4
DEMOS_PER_PAPER = 8
VARIANT_SPEED = 1.25
OPTION_TAKE = 9
PAPER_PREFIX = "paper-"
CLASS_SIZES = (25, 25)


class ExamError(Exception):
    """Base class for exam rule violations (mapped to HTTP 4xx)."""


class UnknownPaper(ExamError):
    pass


class NotSubmitted(ExamError):
    pass


class AudioForbidden(ExamError):
    pass


class UnknownAudio(ExamError):
    pass


class _Rng:
    """Deterministic LCG so the whole exam is reproducible from a seed."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0x7FFFFFFF

    def next(self) -> int:
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return self.state

    def pick(self, items: list) -> object:
        return items[self.next() % len(items)]

    def shuffled(self, items: list) -> list:
        out = list(items)
        for i in range(len(out) - 1, 0, -1):
            j = self.next() % (i + 1)
            out[i], out[j] = out[j], out[i]
        return out


# ------------------------------------------------------------- data contracts

@dataclass(frozen=True)
class Variant:
    kind: str           # original | speed | retake
    rec_id: str
    collection_id: str
    speaker: str
    word: str

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "rec_id": self.rec_id,
            "collection_id": self.collection_id,
            "speaker": self.speaker, "word": self.word,
        }


@dataclass(frozen=True)
class Option:
    option_id: str
    word: str
    speaker: str
    rec_id: str

    def to_dict(self) -> dict:
        return {
            "option_id": self.option_id, "word": self.word,
            "speaker": self.speaker, "rec_id": self.rec_id,
        }


@dataclass(frozen=True)
class Question:
    question_id: str
    collection_id: str
    speaker: str
    word: str
    answer_word: str
    variants: tuple[Variant, ...]

    def variant(self, kind: str) -> Variant:
        for v in self.variants:
            if v.kind == kind:
                return v
        raise KeyError(kind)


@dataclass(frozen=True)
class PaperQuestion:
    question_id: str
    collection_id: str
    heard: Variant                 # the single variant placed on this paper
    options: tuple[Option, ...]
    correct_option_id: str

    def to_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "collection_id": self.collection_id,
            "heard_rec_id": self.heard.rec_id,
            "options": [o.to_dict() for o in self.options],
        }


@dataclass(frozen=True)
class Paper:
    paper_id: str
    questions: tuple[PaperQuestion, ...]
    demo_rec_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "paper_id": self.paper_id,
            "questions": [q.to_dict() for q in self.questions],
            "demo_rec_ids": list(self.demo_rec_ids),
        }


@dataclass
class Submission:
    student_id: str
    paper_id: str
    answers: dict[str, str]
    correct: int
    total: int
    attempts: int = 1
    receipt_no: int = 0

    def to_dict(self) -> dict:
        return {
            "student_id": self.student_id, "paper_id": self.paper_id,
            "answers": self.answers, "correct": self.correct,
            "total": self.total, "attempts": self.attempts,
            "score": self.correct / self.total if self.total else 0.0,
        }


# ------------------------------------------------------------------- engine

class ExamEngine:
    def __init__(self, seed: int = 20261208) -> None:
        self.seed = seed
        self.lock = threading.RLock()
        self._audio: dict[str, bytes] = {}
        self.questions: dict[str, Question] = {}
        self.papers: dict[str, Paper] = {}
        self.demo_pool: dict[str, str] = {}   # rec_id -> collection_id
        self.submissions: dict[str, Submission] = {}   # keyed by student_id
        self._build_bank()
        self._build_papers()

    # --------------------------------------------------------- bank building
    def _store(self, rec_id: str, pcm: bytes) -> None:
        if rec_id in self._audio:
            raise RuntimeError(f"duplicate audio id {rec_id}")
        self._audio[rec_id] = audio.pcm_to_wav(pcm)

    def _build_bank(self) -> None:
        # Eight source sentences across the four already-learned speakers.
        slots = [(sp, w) for sp in SPEAKERS for w in WORDS[:2]]
        for idx, (speaker, word) in enumerate(slots):
            collection_id = f"{speaker}/{word}"
            qid = f"q{idx + 1:02d}"
            original_pcm = audio.synth_pcm(word=word, speaker=speaker, take=1)
            speed_pcm = audio.resample_pcm(original_pcm, VARIANT_SPEED)
            retake_pcm = audio.synth_pcm(word=word, speaker=speaker, take=2)
            variants = []
            for kind, pcm in (
                ("original", original_pcm),
                ("speed", speed_pcm),
                ("retake", retake_pcm),
            ):
                rec_id = f"{qid}-{kind}"
                self._store(rec_id, pcm)
                variants.append(Variant(kind, rec_id, collection_id,
                                        speaker, word))
            self.questions[qid] = Question(
                question_id=qid, collection_id=collection_id,
                speaker=speaker, word=word, answer_word=word,
                variants=tuple(variants),
            )

        # Pre-listening demo pool: deliberately includes material that shares
        # a source slot with bank questions, so per-paper filtering has
        # something to remove.  take 3 keeps every demo byte-distinct.
        demo_idx = 0
        for speaker in SPEAKERS:
            for word in WORDS:
                rec_id = f"demo{demo_idx + 1:02d}"
                pcm = audio.synth_pcm(word=word, speaker=speaker, take=3)
                self._store(rec_id, pcm)
                self.demo_pool[rec_id] = f"{speaker}/{word}"
                demo_idx += 1

    def _build_papers(self) -> None:
        question_ids = list(self.questions.keys())
        for p in range(N_PAPERS):
            rng = _Rng(self.seed + p * 1009)
            paper_id = f"{PAPER_PREFIX}{p + 1:03d}"
            chosen = rng.shuffled(question_ids)[:QUESTIONS_PER_PAPER]
            blocked = {self.questions[q].collection_id for q in chosen}

            pq_list: list[PaperQuestion] = []
            for qi, qid in enumerate(chosen):
                q = self.questions[qid]
                heard = rng.pick(list(q.variants))
                # Options are fresh exam-only sentences of learned speakers.
                opt_words = rng.shuffled(list(WORDS))[:OPTIONS_PER_QUESTION]
                if q.answer_word not in opt_words:
                    opt_words[-1] = q.answer_word
                    opt_words = rng.shuffled(opt_words)
                options: list[Option] = []
                for oi, word in enumerate(opt_words):
                    option_id = f"{paper_id}-q{qi}-o{oi}"
                    rec_id = f"{option_id}-audio"
                    pcm = audio.synth_pcm(
                        word=word, speaker=q.speaker, take=OPTION_TAKE)
                    self._store(rec_id, pcm)
                    options.append(Option(option_id, word, q.speaker, rec_id))
                correct = next(o.option_id for o in options
                               if o.word == q.answer_word)
                pq_list.append(PaperQuestion(
                    question_id=qid, collection_id=q.collection_id,
                    heard=heard, options=tuple(options),
                    correct_option_id=correct,
                ))

            safe_demos = [rid for rid, cid in self.demo_pool.items()
                          if cid not in blocked]
            demos = tuple(rng.shuffled(safe_demos)[:DEMOS_PER_PAPER])
            self.papers[paper_id] = Paper(
                paper_id=paper_id, questions=tuple(pq_list),
                demo_rec_ids=demos,
            )

    # ------------------------------------------------------------- rosters
    def roster(self) -> dict:
        """Two classes of 25 students, each mapped to one of the 60 papers."""
        classes: dict[str, list[dict]] = {}
        student_no = 0
        for ci, size in enumerate(CLASS_SIZES, start=1):
            members = []
            for k in range(size):
                student_no += 1
                paper_id = f"{PAPER_PREFIX}{student_no:03d}"
                student_id = f"c{ci}-stu{k + 1:02d}"
                members.append({"student_id": student_id,
                                "class_id": f"class-{ci}",
                                "paper_id": paper_id})
            classes[f"class-{ci}"] = members
        return {"classes": classes, "paper_count": len(self.papers)}

    # --------------------------------------------------------------- views
    def paper_view(self, paper_id: str) -> dict:
        with self.lock:
            paper = self._require_paper(paper_id)
            return paper.to_dict()

    def list_papers(self) -> list[dict]:
        with self.lock:
            return [
                {"paper_id": p.paper_id,
                 "question_ids": [q.question_id for q in p.questions],
                 "demo_count": len(p.demo_rec_ids)}
                for p in self.papers.values()
            ]

    def _require_paper(self, paper_id: str) -> Paper:
        try:
            return self.papers[paper_id]
        except KeyError:
            raise UnknownPaper(paper_id)

    # ------------------------------------------------------------- material
    def material_audio(self, paper_id: str, rec_id: str) -> bytes:
        """Pre-submission access: only this paper's demos/heard/option audio."""
        with self.lock:
            paper = self._require_paper(paper_id)
            allowed = set(paper.demo_rec_ids)
            for q in paper.questions:
                allowed.add(q.heard.rec_id)
                allowed.update(o.rec_id for o in q.options)
            if rec_id not in allowed:
                raise AudioForbidden(
                    f"{rec_id} not part of {paper_id} material")
            return self._wav(rec_id)

    def _wav(self, rec_id: str) -> bytes:
        try:
            return self._audio[rec_id]
        except KeyError:
            raise UnknownAudio(rec_id)

    # ------------------------------------------------------------ submission
    def submit(self, student_id: str, paper_id: str,
               answers: dict[str, str]) -> dict:
        """Grade once; repeat submissions never change the recorded grade."""
        with self.lock:
            paper = self._require_paper(paper_id)
            existing = self.submissions.get(student_id)
            if existing is not None:
                # Idempotent: same paper, same stored answers, no re-grade.
                if existing.paper_id != paper_id:
                    raise AudioForbidden(
                        f"{student_id} already holds {existing.paper_id}")
                existing.attempts += 1
                return {**existing.to_dict(), "duplicate": True}

            by_id = {q.question_id: q for q in paper.questions}
            unknown = [qid for qid in answers if qid not in by_id]
            if unknown:
                raise ExamError(f"unknown questions: {unknown}")
            normalized: dict[str, str] = {}
            correct = 0
            for q in paper.questions:
                opt_ids = {o.option_id for o in q.options}
                choice = answers.get(q.question_id)
                if choice is not None and choice not in opt_ids:
                    raise ExamError(
                        f"invalid option {choice} for {q.question_id}")
                if choice is None:
                    continue  # unanswered: no grade, no review unlock
                normalized[q.question_id] = choice
                if choice == q.correct_option_id:
                    correct += 1
            sub = Submission(
                student_id=student_id, paper_id=paper_id,
                answers=normalized, correct=correct,
                total=len(paper.questions), attempts=1,
                receipt_no=len(self.submissions),
            )
            self.submissions[student_id] = sub
            return {**sub.to_dict(), "duplicate": False}

    def is_submitted(self, student_id: str) -> bool:
        with self.lock:
            return student_id in self.submissions

    def answered_question_ids(self, student_id: str) -> list[str]:
        with self.lock:
            sub = self.submissions.get(student_id)
            if sub is None:
                raise NotSubmitted(student_id)
            return list(sub.answers.keys())

    # ------------------------------------------------------- post-exam review
    def review_audio(self, student_id: str, rec_id: str) -> bytes:
        """Post-submission: only originals of questions this student answered."""
        with self.lock:
            sub = self.submissions.get(student_id)
            if sub is None:
                raise NotSubmitted(student_id)
            paper = self._require_paper(sub.paper_id)
            answered = set(sub.answers.keys())
            unlocked = set()
            for pq in paper.questions:
                if pq.question_id in answered:
                    unlocked.add(
                        self.questions[pq.question_id]
                        .variant("original").rec_id)
            if rec_id not in unlocked:
                # Covers speed/retake variants, other students' originals,
                # demos and option audio: all stay locked.
                raise AudioForbidden(
                    f"{rec_id} not unlocked for {student_id}")
            return self._wav(rec_id)

    def unlocked_rec_ids(self, student_id: str) -> list[str]:
        with self.lock:
            sub = self.submissions.get(student_id)
            if sub is None:
                raise NotSubmitted(student_id)
            paper = self._require_paper(sub.paper_id)
            answered = set(sub.answers.keys())
            return [self.questions[pq.question_id].variant("original").rec_id
                    for pq in paper.questions
                    if pq.question_id in answered]

    # ------------------------------------------------------------- gradebook
    def gradebook(self) -> dict:
        with self.lock:
            subs = list(self.submissions.values())
            graded = len(subs)  # one grade per student, repeats don't count
            scores = [s.correct / s.total for s in subs if s.total]
            total_attempts = sum(s.attempts for s in subs)
            return {
                "students_graded": graded,
                "submission_attempts": total_attempts,
                "repeat_attempts": total_attempts - graded,
                "mean_score": sum(scores) / graded if graded else 0.0,
                "mean_correct": (sum(s.correct for s in subs) / graded
                                 if graded else 0.0),
                "papers_generated": len(self.papers),
            }

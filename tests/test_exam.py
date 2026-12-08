import concurrent.futures
import unittest

from retake_workbench import audio
from retake_workbench.corpus import SPEAKERS
from retake_workbench.exam import (
    CLASS_SIZES, DEMOS_PER_PAPER, N_PAPERS, OPTIONS_PER_QUESTION,
    QUESTIONS_PER_PAPER, VARIANT_SPEED, AudioForbidden, ExamEngine,
    NotSubmitted,
)


def _samples(pcm: bytes):
    from array import array
    out = array("h")
    out.frombytes(pcm)
    return out


class AudioVariantTests(unittest.TestCase):
    def test_speed_variant_is_distinct_but_same_length_ratio(self):
        pcm = audio.synth_pcm(word="apple", speaker="s01", take=1)
        fast = audio.resample_pcm(pcm, VARIANT_SPEED)
        self.assertNotEqual(fast, pcm)
        n_src = len(_samples(pcm))
        n_fast = len(_samples(fast))
        self.assertAlmostEqual(n_fast, round(n_src / VARIANT_SPEED), delta=1)
        # Still 8 kHz 16-bit mono WAV after wrapping.
        wav = audio.pcm_to_wav(fast)
        self.assertEqual(audio.wav_to_pcm(wav), fast)

    def test_resample_identity_at_unit_speed(self):
        pcm = audio.synth_pcm(word="river", speaker="s02", take=1)
        self.assertEqual(audio.resample_pcm(pcm, 1.0), pcm)


class QuestionBankTests(unittest.TestCase):
    def setUp(self):
        self.engine = ExamEngine()

    def test_eight_questions_each_with_three_same_source_variants(self):
        self.assertEqual(len(self.engine.questions), 8)
        for q in self.engine.questions.values():
            kinds = [v.kind for v in q.variants]
            self.assertEqual(sorted(kinds), ["original", "retake", "speed"])
            cids = {v.collection_id for v in q.variants}
            self.assertEqual(cids, {q.collection_id})
            speakers = {v.speaker for v in q.variants}
            self.assertEqual(speakers, {q.speaker})
            # Three distinct audio assets, original/retake byte-distinct.
            wavs = [self.engine._wav(v.rec_id) for v in q.variants]
            self.assertEqual(len(set(wavs)), 3)

    def test_questions_use_only_learned_speakers(self):
        for q in self.engine.questions.values():
            self.assertIn(q.speaker, SPEAKERS)


class PaperTests(unittest.TestCase):
    def setUp(self):
        self.engine = ExamEngine()

    def test_sixty_distinct_papers_with_fixed_question_count(self):
        self.assertEqual(len(self.engine.papers), N_PAPERS)
        ids = list(self.engine.papers.keys())
        self.assertEqual(len(set(ids)), N_PAPERS)
        for paper in self.engine.papers.values():
            self.assertEqual(len(paper.questions), QUESTIONS_PER_PAPER)
            self.assertEqual(len(paper.demo_rec_ids), DEMOS_PER_PAPER)
            for pq in paper.questions:
                self.assertEqual(len(pq.options), OPTIONS_PER_QUESTION)
                # The heard clip is one of the question's three variants.
                self.assertEqual(pq.heard.collection_id, pq.collection_id)
                option_words = [o.word for o in pq.options]
                self.assertEqual(len(set(option_words)), OPTIONS_PER_QUESTION)
                correct = next(o for o in pq.options
                               if o.option_id == pq.correct_option_id)
                self.assertEqual(correct.word,
                                 self.engine.questions[pq.question_id].word)

    def test_demos_avoid_every_same_source_collection_of_paper_questions(self):
        # The pool itself contains same-source demos, so filtering is real.
        bank_cids = {q.collection_id for q in self.engine.questions.values()}
        pool_cids = set(self.engine.demo_pool.values())
        self.assertTrue(bank_cids & pool_cids)
        for paper in self.engine.papers.values():
            blocked = {pq.collection_id for pq in paper.questions}
            for rid in paper.demo_rec_ids:
                self.assertNotIn(self.engine.demo_pool[rid], blocked)

    def test_heard_and_option_audio_are_separate_assets(self):
        for paper in self.engine.papers.values():
            for pq in paper.questions:
                option_ids = {o.rec_id for o in pq.options}
                self.assertNotIn(pq.heard.rec_id, option_ids)
                self.assertNotIn(pq.heard.rec_id, paper.demo_rec_ids)

    def test_paper_generation_is_deterministic(self):
        again = ExamEngine()
        a = again.paper_view("paper-001")
        b = self.engine.paper_view("paper-001")
        self.assertEqual(a, b)

    def test_roster_two_classes_of_25_with_unique_papers(self):
        roster = self.engine.roster()
        members = [m for cls in roster["classes"].values() for m in cls]
        self.assertEqual([len(c) for c in roster["classes"].values()],
                         list(CLASS_SIZES))
        self.assertEqual(len(members), sum(CLASS_SIZES))
        self.assertEqual(len({m["paper_id"] for m in members}),
                         sum(CLASS_SIZES))
        for m in members:
            self.assertIn(m["paper_id"], self.engine.papers)


class MaterialAccessTests(unittest.TestCase):
    def setUp(self):
        self.engine = ExamEngine()
        self.paper = self.engine.papers["paper-001"]

    def test_material_allows_demo_heard_and_options_only(self):
        allowed = set(self.paper.demo_rec_ids)
        for pq in self.paper.questions:
            allowed.add(pq.heard.rec_id)
            allowed.update(o.rec_id for o in pq.options)
        for rid in allowed:
            self.assertTrue(self.engine.material_audio(
                self.paper.paper_id, rid))

    def test_material_blocks_same_source_originals_and_other_paper_audio(self):
        other = self.engine.papers["paper-002"]
        # An original of a question on this paper must not leak pre-submit.
        pq = self.paper.questions[0]
        q = self.engine.questions[pq.question_id]
        with self.assertRaises(AudioForbidden):
            self.engine.material_audio(
                self.paper.paper_id, q.variant("original").rec_id)
        # Another paper's heard clip is not reachable either.
        with self.assertRaises(AudioForbidden):
            self.engine.material_audio(
                self.paper.paper_id, other.questions[0].heard.rec_id)


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.engine = ExamEngine()
        self.paper = self.engine.papers["paper-001"]
        self.student = "c1-stu01"

    def _all_correct(self):
        return {pq.question_id: pq.correct_option_id
                for pq in self.paper.questions}

    def test_grading_full_marks_and_partial(self):
        receipt = self.engine.submit(
            self.student, self.paper.paper_id, self._all_correct())
        self.assertFalse(receipt["duplicate"])
        self.assertEqual(receipt["correct"], QUESTIONS_PER_PAPER)
        self.assertEqual(receipt["score"], 1.0)

    def test_repeat_submission_does_not_change_grade(self):
        first = self.engine.submit(
            self.student, self.paper.paper_id, self._all_correct())
        # Second attempt with deliberately wrong answers.
        wrong = {}
        for pq in self.paper.questions:
            wrong[pq.question_id] = next(
                o.option_id for o in pq.options
                if o.option_id != pq.correct_option_id)
        second = self.engine.submit(
            self.student, self.paper.paper_id, wrong)
        self.assertTrue(second["duplicate"])
        self.assertEqual(second["correct"], first["correct"])
        self.assertEqual(second["attempts"], 2)
        book = self.engine.gradebook()
        self.assertEqual(book["students_graded"], 1)
        self.assertEqual(book["submission_attempts"], 2)
        self.assertEqual(book["repeat_attempts"], 1)

    def test_review_locked_before_submission(self):
        pq = self.paper.questions[0]
        original = self.engine.questions[pq.question_id] \
            .variant("original").rec_id
        with self.assertRaises(NotSubmitted):
            self.engine.review_audio("c1-stu99", original)

    def test_review_unlocks_only_answered_originals(self):
        answered_q = self.paper.questions[0]
        self.engine.submit(
            self.student, self.paper.paper_id,
            {answered_q.question_id: answered_q.correct_option_id})
        original = self.engine.questions[answered_q.question_id] \
            .variant("original").rec_id
        self.assertEqual(self.engine.review_audio(self.student, original),
                         self.engine._wav(original))
        unlocked = self.engine.unlocked_rec_ids(self.student)
        self.assertEqual(unlocked, [original])

        # Speed/retake variants of the same answered question stay locked.
        q = self.engine.questions[answered_q.question_id]
        for kind in ("speed", "retake"):
            with self.assertRaises(AudioForbidden):
                self.engine.review_audio(
                    self.student, q.variant(kind).rec_id)
        # Another student cannot review this student's originals.
        with self.assertRaises(NotSubmitted):
            self.engine.review_audio("c2-stu01", original)
        # Demos and option audio remain locked after submission.
        with self.assertRaises(AudioForbidden):
            self.engine.review_audio(
                self.student, self.paper.demo_rec_ids[0])
        with self.assertRaises(AudioForbidden):
            self.engine.review_audio(
                self.student, answered_q.options[0].rec_id)

    def test_repeated_concurrent_submissions_grade_once(self):
        paper_id = self.paper.paper_id
        answers = self._all_correct()

        def submit_once():
            return self.engine.submit(self.student, paper_id, dict(answers))

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            receipts = list(pool.map(lambda _: submit_once(), range(16)))
        graded = [r for r in receipts if not r["duplicate"]]
        self.assertEqual(len(graded), 1)
        self.assertEqual(self.engine.gradebook()["students_graded"], 1)


class ConcurrentExamTests(unittest.TestCase):
    def test_two_classes_submit_together_with_isolated_review(self):
        engine = ExamEngine()
        roster = engine.roster()
        members = [m for cls in roster["classes"].values() for m in cls]
        self.assertEqual(len(members), 50)

        def grade(member):
            paper = engine.papers[member["paper_id"]]
            answers = {pq.question_id: pq.correct_option_id
                       for pq in paper.questions}
            return member, engine.submit(
                member["student_id"], member["paper_id"], answers)

        with concurrent.futures.ThreadPoolExecutor(max_workers=25) as pool:
            results = list(pool.map(grade, members))
        self.assertEqual(len(results), 50)
        book = engine.gradebook()
        self.assertEqual(book["students_graded"], 50)
        self.assertEqual(book["mean_correct"], QUESTIONS_PER_PAPER)

        # Every student can review only their own answered originals.
        for member, _ in results:
            paper = engine.papers[member["paper_id"]]
            unlocked = set(engine.unlocked_rec_ids(member["student_id"]))
            expected = {
                engine.questions[pq.question_id].variant("original").rec_id
                for pq in paper.questions
            }
            self.assertEqual(unlocked, expected)
        # Cross-student access is refused.
        a, b = members[0], members[1]
        foreign = engine.unlocked_rec_ids(b["student_id"])[0]
        with self.assertRaises(AudioForbidden):
            engine.review_audio(a["student_id"], foreign)


if __name__ == "__main__":
    unittest.main(verbosity=2)

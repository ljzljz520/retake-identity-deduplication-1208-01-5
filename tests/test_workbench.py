import time
import unittest

from retake_workbench import audio
from retake_workbench.corpus import (
    WORDS, example_records, late_resend_inbox, normal_inbox,
)
from retake_workbench.ingestion import Intake
from retake_workbench.trainer import TrainProcess, train_and_score
from retake_workbench.workbench import Workbench


class CorpusTests(unittest.TestCase):
    def test_manifest_contains_retakes_and_duplicate_ids(self):
        recs = example_records()
        kinds = {}
        for r in recs:
            kinds[r.kind] = kinds.get(r.kind, 0) + 1
        self.assertEqual(kinds, {"base": 12, "retake": 2, "duplicate": 3})
        # Duplicates reuse collection ids that already exist.
        ids = {r.collection_id for r in recs if r.kind == "base"}
        for r in recs:
            if r.kind == "duplicate":
                self.assertIn(r.collection_id, ids)

    def test_retakes_distinct_duplicates_identical(self):
        by_id = {r.rec_id: r for r in example_records()}
        # Genuine re-takes share the collection id but differ byte-for-byte.
        r001, r013 = by_id["r001"], by_id["r013"]
        self.assertEqual(r001.collection_id, r013.collection_id)
        self.assertNotEqual(r001.sha, r013.sha)
        self.assertNotEqual(r001.wav, r013.wav)
        # Duplicate resend is byte-identical to its original delivery.
        originals = {(r.collection_id, r.sha): r for r in recs_bases()}
        for r in example_records():
            if r.kind == "duplicate":
                original = originals[(r.collection_id, r.sha)]
                self.assertEqual(r.wav, original.wav)

    def test_wav_roundtrip_and_features(self):
        pcm = audio.synth_pcm(word="apple", speaker="s01", take=1)
        wav = audio.pcm_to_wav(pcm)
        self.assertEqual(audio.wav_to_pcm(wav), pcm)
        feat = audio.features(pcm)
        self.assertEqual(len(feat), audio.N_BANDS)
        self.assertEqual(len(audio.peaks(pcm)), 64)


def recs_bases():
    return [r for r in example_records() if r.kind == "base"]


class IntakeTests(unittest.TestCase):
    def test_dedup_accepts_14_and_rejects_3(self):
        intake = Intake()
        intake.ingest(example_records())
        self.assertEqual(intake.accepted_count, 14)
        self.assertEqual(intake.duplicate_count, 3)

    def test_two_real_retakes_each_count_once(self):
        intake = Intake()
        intake.ingest(example_records())
        retake_ids = {r.rec_id for r in intake.accepted
                      if r.kind == "retake"}
        self.assertEqual(retake_ids, {"r013", "r014"})
        # And no further copy of a retake sneaks in.
        original = next(r for r in example_records() if r.rec_id == "r013")
        again = self._clone("r999", original)
        result = intake.add(again)
        self.assertFalse(result.accepted)
        self.assertEqual(result.duplicate_of, "r013")
        self.assertEqual(intake.accepted_count, 14)

    @staticmethod
    def _clone(rec_id, rec):
        from retake_workbench.corpus import Recording
        return Recording(rec_id=rec_id, collection_id=rec.collection_id,
                         speaker=rec.speaker, word=rec.word,
                         take_no=rec.take_no, wav=rec.wav, sha=rec.sha,
                         kind="duplicate")


class ScenarioComparisonTests(unittest.TestCase):
    def test_normal_vs_late_equal_samples_and_near_identical_scores(self):
        normal, late = Intake(), Intake()
        normal.ingest(normal_inbox())
        late.ingest(late_resend_inbox())

        self.assertEqual(normal.accepted_count, late.accepted_count)
        self.assertEqual(normal.accepted_count, 14)
        self.assertEqual(normal.duplicate_count, late.duplicate_count)
        self.assertEqual(normal.accepted_keys(), late.accepted_keys())

        a = train_and_score(normal.accepted, list(WORDS))
        b = train_and_score(late.accepted, list(WORDS))
        self.assertEqual(a["accepted_count"], b["accepted_count"])
        self.assertEqual(a["holdout_size"], b["holdout_size"])
        delta = abs(a["holdout_score"] - b["holdout_score"])
        self.assertLess(delta, 0.0002)
        self.assertEqual(delta, 0.0)  # deterministic: identical accepted set

    def test_without_dedup_counts_would_differ(self):
        # Guard test: the equality depends on the dedup engine.
        self.assertNotEqual(len(normal_inbox()), 14)
        self.assertEqual(len(normal_inbox()), 17)


class TrainProcessTests(unittest.TestCase):
    def test_worker_applies_unique_skips_duplicates(self):
        procs = [TrainProcess(0, list(WORDS)), TrainProcess(1, list(WORDS))]
        wb = Workbench(list(WORDS))
        wb.load_scenario("normal")
        try:
            accepted = [r.rec_id for r in wb.intake.accepted]
            half = (len(accepted) + 1) // 2
            procs[0].send([wb.records[r] for r in accepted[:half]])
            procs[1].send([wb.records[r] for r in accepted[half:]])
            # A second dispatch containing repeats must be skipped.
            procs[0].send([wb.records[r] for r in accepted[:3]])

            results = []
            deadline = time.perf_counter() + 10
            while len(results) < 3 and time.perf_counter() < deadline:
                for p in procs:
                    r = p.poll(timeout=0.2)
                    if r:
                        results.append(r)
            self.assertEqual(len(results), 3)
            applied = {rid for r in results for rid in r.applied_rec_ids}
            skipped = {rid for r in results for rid in r.skipped_duplicates}
            self.assertEqual(applied, set(accepted))
            self.assertTrue(set(accepted[:3]).issubset(skipped))
            for r in results:
                self.assertLess(r.round_seconds, 1.0)
        finally:
            for p in procs:
                p.stop()


class WorkbenchApiStateTests(unittest.TestCase):
    def test_dispatch_and_participation_reconciliation(self):
        wb = Workbench(list(WORDS))
        wb.load_scenario("normal")
        try:
            receipt = wb.dispatch_accepted(batch_size=5)
            self.assertEqual({r["process_id"] for r in receipt}, {0, 1})
            deadline = time.perf_counter() + 10
            while (len(wb.rounds) < len(receipt)
                   and time.perf_counter() < deadline):
                time.sleep(0.05)
            self.assertEqual(len(wb.rounds), len(receipt))

            applied = {rid for rid, p in wb.participation.items() if p.applied}
            dupes = {rid for rid, p in wb.participation.items()
                     if p.duplicate}
            self.assertEqual(applied,
                             {r.rec_id for r in wb.intake.accepted})
            self.assertEqual(len(dupes), 3)
            for stat in wb.rounds:
                self.assertLess(stat.ack_wait_seconds, 1.0)
            cmp = wb.compare_scenarios()
            self.assertTrue(cmp["same_accepted_keys"])
            self.assertLess(cmp["score_delta"], 0.0002)
        finally:
            wb.shutdown()

    def test_waveform_marks_duplicate_and_applied(self):
        wb = Workbench(list(WORDS))
        wb.load_scenario("late")
        dup = next(r for r in example_records() if r.kind == "duplicate")
        view = wb.waveform(dup.rec_id)
        self.assertTrue(view["duplicate"])
        self.assertFalse(view["applied"])
        self.assertEqual(len(view["peaks"]), 64)
        wb.shutdown()

    def test_repeated_scenario_switch_resets_training_state(self):
        # Regression: stale poll results from a prior scenario must never
        # mark the new scenario's recordings as duplicates.
        wb = Workbench(list(WORDS))
        try:
            for scenario in ("late", "normal", "late", "normal"):
                wb.load_scenario(scenario)
                wb.dispatch_accepted(batch_size=5)
                deadline = time.perf_counter() + 10
                expected = len(wb.intake.accepted)
                while (sum(1 for p in wb.participation.values() if p.applied)
                       < expected and time.perf_counter() < deadline):
                    time.sleep(0.05)
                applied = {rid for rid, p in wb.participation.items()
                           if p.applied}
                dupes = {rid for rid, p in wb.participation.items()
                         if p.duplicate}
                self.assertEqual(len(applied), 14, scenario)
                self.assertEqual(len(dupes), 3, scenario)
                self.assertEqual(sum(r.skipped for r in wb.rounds), 0,
                                 scenario)
        finally:
            wb.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)

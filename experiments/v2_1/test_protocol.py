"""Offline checks for leakage, selection, budget rules and extraction boundaries."""

import ast
import unittest
from unittest.mock import patch

import common
import numpy as np
from assets import safe_target
from common import OUT, PLAN, ROOT, STUDY, job_name, jobs
from datasets import flowers_splits, sop_splits, validate
from search import choose, metrics
from training import select_model


def tiny_split():
    # Training and final-test identities are separate; query identities retain gallery positives.
    return {
        "fit": np.array([0]),
        "validation": np.array([1]),
        "clustering_test": np.array([2]),
        "calibration": np.array([3]),
        "evaluation": np.array([4]),
        "gallery": np.array([5, 6]),
        "labels": np.array([0, 0, 1, 2, 3, 2, 3]),
        "categories": np.zeros(7, dtype=int),
    }


class SplitChecks(unittest.TestCase):
    def test_disjoint_valid_product_split(self):
        self.assertTrue(validate(tiny_split(), True))

    def test_image_overlap_rejected(self):
        split = tiny_split()
        split["evaluation"] = split["calibration"].copy()
        with self.assertRaisesRegex(ValueError, "Image overlap"):
            validate(split, True)

    def test_query_without_gallery_positive_rejected(self):
        split = tiny_split()
        split["labels"][4] = 99
        with self.assertRaisesRegex(ValueError, "no positive"):
            validate(split, True)

    def test_calibration_product_leak_rejected(self):
        split = tiny_split()
        split["labels"][[4, 6]] = 2
        with self.assertRaisesRegex(ValueError, "Calibration/evaluation"):
            validate(split, True)

    def test_final_clustering_identity_leak_rejected(self):
        split = tiny_split()
        split["labels"][2] = 2
        with self.assertRaisesRegex(ValueError, "clustering-test"):
            validate(split, True)

    def test_duplicate_rows_rejected(self):
        split = tiny_split()
        split["gallery"] = np.array([5, 5, 6])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(split, True)

    def test_flowers_shared_categories_disjoint_images(self):
        # Two categories with the official per-class training/validation sizes.
        labels = np.repeat(np.arange(2), 30)
        train = np.concatenate([np.arange(10), np.arange(30, 40)])
        val = np.concatenate([np.arange(10, 20), np.arange(40, 50)])
        test = np.concatenate([np.arange(20, 30), np.arange(50, 60)])
        split = flowers_splits(labels, train, val, test)
        self.assertTrue(validate(split, False))
        self.assertEqual(len(split["validation"]), 10)
        self.assertEqual(len(split["clustering_test"]), 10)
        self.assertEqual(len(split["calibration"]), 2)
        self.assertEqual(len(split["evaluation"]), 10)
        self.assertEqual(len(split["gallery"]), 8)

    def test_actual_sop_new_queries_exclude_both_previous_studies(self):
        # Exercise identity exclusions without requiring a dataset or a completed older run.
        labels = np.repeat(np.arange(5050), 2)
        official_test = np.arange(100, len(labels))
        previous_queries = official_test[:200:2]
        earlier = official_test[200:400:2]
        old = {
            "products": labels,
            "categories": labels % 12,
            "fit": np.arange(80),
            "validation": np.arange(80, 100),
            "query": previous_queries,
            "gallery": np.setdiff1d(official_test, previous_queries),
        }
        split = sop_splits(old, earlier)
        queries = np.concatenate([split["calibration"], split["evaluation"]])
        previous = np.concatenate([old["query"], earlier])
        self.assertFalse(np.intersect1d(old["products"][queries], old["products"][previous]).size)
        self.assertTrue(np.array_equal(split["fit"], old["fit"]))
        self.assertTrue(np.array_equal(split["validation"], old["validation"]))
        self.assertEqual((len(split["calibration"]), len(split["evaluation"])), (500, 3000))
        again = sop_splits(old, earlier)
        self.assertTrue(all(np.array_equal(split[key], again[key]) for key in split))


class SelectionChecks(unittest.TestCase):
    def test_first_measured_validation_crossing(self):
        baseline = {"validation": {"mse": 2}}
        candidates = [
            {"budget": b, "validation": {"mse": m}, "test_mse": t}
            for b, m, t in [(5, 1, 0), (1, 3, -10), (2, 2, 100)]
        ]
        selected, crossed = select_model(baseline, candidates)
        self.assertTrue(crossed)
        self.assertEqual(selected["budget"], 2)

    def test_uncrossed_fallback_not_reported_as_target_success(self):
        selected, crossed = select_model(
            {"validation": {"mse": 1}},
            [{"budget": b, "validation": {"mse": 2}} for b in [1, 10, 5]],
        )
        self.assertFalse(crossed)
        self.assertEqual(selected["budget"], 10)

    def test_calibration_headroom_and_quality_selection(self):
        profiles = [
            {"nprobe": n, "metrics": {"target_recall_at_10": r}, "latency": {"p95_ms": t}}
            for n, r, t in [(1, 0.4, 0.05), (2, 0.6, 0.08), (4, 0.9, 0.095)]
        ]
        self.assertEqual(choose(profiles, 0.1)["nprobe"], 2)
        self.assertIsNone(choose(profiles, 0.01))

    def test_missing_results_do_not_match_gallery_zero(self):
        ids = np.full((1, 10), -1, dtype=np.int64)
        exact = np.arange(10)[None]
        outcome, arrays = metrics(ids, exact, np.array([7]), np.repeat(7, 10), np.array([0]))
        self.assertEqual(outcome["target_recall_at_10"], 0)
        self.assertEqual(outcome["ann_recall_at_10"], 0)
        self.assertEqual(outcome["missing_slots"], 10)
        self.assertFalse(arrays["target_hit10"][0])

    def test_category_and_ann_recall_are_distinct(self):
        ids = np.arange(10)[None]
        exact = np.arange(10, 20)[None]
        outcome, _ = metrics(ids, exact, np.array([4]), np.repeat(4, 20), np.array([4]))
        self.assertEqual(outcome["target_recall_at_10"], 1)
        self.assertEqual(outcome["ann_recall_at_10"], 0)


class ExecutionChecks(unittest.TestCase):
    def test_full_grid_and_unique_jobs(self):
        specs = list(jobs("full"))
        self.assertEqual(len(specs), 840)
        self.assertEqual(len({job_name(s) for s in specs}), 840)
        self.assertEqual(
            len({(s["dataset"], s["encoder"], s["precision"], s["k"], s["seed"]) for s in specs}),
            120,
        )

    def test_smoke_profile_uses_separate_results_and_28_fits(self):
        specs = list(jobs("smoke"))
        self.assertEqual(len(specs), 28)
        self.assertEqual({s["precision"] for s in specs}, {"bf16"})
        self.assertTrue(OUT.is_relative_to(STUDY))

    def test_archive_traversal_rejected(self):
        for name in ["../escape.py", "/absolute.py", "C:/escape.py", "a/../../x", "a\\escape.py"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_target(STUDY, name)
        self.assertEqual(safe_target(STUDY, "dinov2/layers/a.py"), STUDY / "dinov2/layers/a.py")

    def test_active_budget_guard(self):
        with (
            patch.object(common, "read", return_value={"status": "running"}),
            patch("pathlib.Path.exists", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "active"):
                common.budget_guard()

    def test_all_python_sources_parse(self):
        for source in STUDY.glob("*.py"):
            with self.subTest(source=source.name):
                ast.parse(source.read_text(encoding="utf-8"))

    def test_unmodified_shared_helpers_have_matching_protocol_constants(self):
        old = common.read(ROOT / "experiments/v2_budget/plan.json")
        for key in ["batch_threads", "single_query_threads", "batch_repeats", "latency_repeats"]:
            self.assertEqual(PLAN[key], old[key])

    def test_native_faiss_caps_and_preserved_centroids_both_dimensions(self):
        engine = common.search_engine()
        rng = np.random.default_rng(51)
        for dimension in [384, 512]:
            with self.subTest(dimension=dimension):
                gallery = rng.normal(size=(200, dimension)).astype(np.float32)
                centers = gallery[:8].copy()
                index, quantizer = engine.make_index(centers, gallery)
                self.assertTrue(np.array_equal(quantizer.reconstruct_n(), centers))
                ids, timing = engine.batch_search(
                    index, gallery[-3:], engine.params(8, 17), repeats=1
                )
                self.assertEqual(ids.shape, (3, 10))
                self.assertEqual(timing["gallery_distance_counts"], [51])
                self.assertTrue(timing["candidate_cap_verified"])


if __name__ == "__main__":
    unittest.main()

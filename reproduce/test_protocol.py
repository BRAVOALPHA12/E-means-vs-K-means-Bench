"""Independent offline tests: no images, checkpoints or earlier experiment outputs."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import common
import numpy as np
from assets import safe_target
from common import PROTOCOLS, STUDY
from datasets import validate
from search import choose, metrics
from training import select_model


def tiny_split():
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


class ProtocolTests(unittest.TestCase):
    def test_valid_product_split(self):
        self.assertTrue(validate(tiny_split(), True))

    def test_overlap_rejected(self):
        split = tiny_split()
        split["evaluation"] = split["calibration"].copy()
        with self.assertRaisesRegex(ValueError, "Image overlap"):
            validate(split, True)

    def test_missing_positive_rejected(self):
        split = tiny_split()
        split["labels"][4] = 99
        with self.assertRaisesRegex(ValueError, "no positive"):
            validate(split, True)

    def test_identity_leak_rejected(self):
        split = tiny_split()
        split["labels"][[4, 6]] = 2
        with self.assertRaisesRegex(ValueError, "Calibration/evaluation"):
            validate(split, True)

    def test_clustering_test_isolation(self):
        split = tiny_split()
        split["labels"][2] = 2
        with self.assertRaisesRegex(ValueError, "clustering-test"):
            validate(split, True)

    def test_published_row_indices_are_self_contained_and_disjoint(self):
        with np.load(PROTOCOLS / "sop_v2_1_rows.npz") as data:
            combined = np.concatenate([data[k] for k in data.files])
            self.assertEqual(len(combined), 120053)
            self.assertEqual(len(np.unique(combined)), 120053)
            self.assertEqual(len(data["evaluation"]), 3000)
            self.assertEqual(len(data["gallery"]), 54348)

    def test_all_version_grids_without_other_runs(self):
        for version, count in [("v2_1", 840), ("v2", 1220), ("budget", 120)]:
            environment = {
                **os.environ,
                "EMEANS_EXPERIMENT": version,
                "EMEANS_PROFILE": "full",
                "EMEANS_FIXTURE": "0",
                "EMEANS_DATASET": "all",
                "EMEANS_ENCODER": "all",
                "EMEANS_PRECISION": "all",
            }
            code = (
                "import common; s=list(common.jobs()); "
                "print(len(s),len({common.job_name(x) for x in s}))"
            )
            result = subprocess.check_output(
                [sys.executable, "-c", code], cwd=STUDY, env=environment, text=True
            )
            self.assertEqual(result.strip(), f"{count} {count}")

    def test_selection_uses_validation_only(self):
        row, crossed = select_model(
            {"validation": {"mse": 2}},
            [
                {"budget": b, "validation": {"mse": m}, "test_mse": t}
                for b, m, t in [(5, 1, 0), (1, 3, -9), (2, 2, 100)]
            ],
        )
        self.assertTrue(crossed)
        self.assertEqual(row["budget"], 2)

    def test_uncrossed_fallback(self):
        row, crossed = select_model(
            {"validation": {"mse": 1}},
            [{"budget": b, "validation": {"mse": 2}} for b in [1, 10, 5]],
        )
        self.assertFalse(crossed)
        self.assertEqual(row["budget"], 10)

    def test_calibration_ceiling(self):
        rows = [
            {"nprobe": n, "metrics": {"target_recall_at_10": r}, "latency": {"p95_ms": t}}
            for n, r, t in [(1, 0.4, 0.05), (2, 0.6, 0.08), (4, 0.9, 0.095)]
        ]
        self.assertEqual(choose(rows, 0.1)["nprobe"], 2)
        self.assertIsNone(choose(rows, 0.01))

    def test_missing_predictions_never_count_as_hits(self):
        result, _ = metrics(
            np.full((1, 10), -1),
            np.arange(10)[None],
            np.array([7]),
            np.repeat(7, 10),
            np.array([0]),
        )
        self.assertEqual(result["target_recall_at_10"], 0)
        self.assertEqual(result["ann_recall_at_10"], 0)

    def test_ann_and_category_metrics_differ(self):
        result, _ = metrics(
            np.arange(10)[None],
            np.arange(10, 20)[None],
            np.array([7]),
            np.repeat(7, 20),
            np.array([0]),
        )
        self.assertEqual(result["target_recall_at_10"], 1)
        self.assertEqual(result["ann_recall_at_10"], 0)

    def test_archive_paths(self):
        for name in ["../x", "/x", "C:/x", "a\\x", "a/../../x"]:
            with self.assertRaises(ValueError):
                safe_target(STUDY, name)

    def test_native_search_caps_both_dimensions(self):
        engine = common.search_engine()
        rng = np.random.default_rng(51)
        for dimension in [384, 512]:
            gallery = rng.normal(size=(200, dimension)).astype(np.float32)
            centers = gallery[:8].copy()
            index, quantizer = engine.make_index(centers, gallery)
            self.assertTrue(np.array_equal(centers, quantizer.reconstruct_n()))
            ids, timing = engine.batch_search(index, gallery[-3:], engine.params(8, 17), repeats=1)
            self.assertEqual(ids.shape, (3, 10))
            self.assertEqual(timing["gallery_distance_counts"], [51])

    def test_foreign_output_path_rejected(self):
        with patch.object(common, "OUT", STUDY.parents[1] / "outside"):
            with self.assertRaises(ValueError):
                common.check_workspace()

    def test_protocols_have_no_measurement_or_image_payload(self):
        for path in PROTOCOLS.glob("*rows.npz"):
            with np.load(path) as data:
                self.assertNotIn("features", data.files)
                self.assertNotIn("products", data.files)
                self.assertNotIn("categories", data.files)
                self.assertTrue(all(data[k].dtype.kind in "iu" for k in data.files))


if __name__ == "__main__":
    unittest.main()

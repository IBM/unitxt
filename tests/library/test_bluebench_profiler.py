import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

from unitxt.api import load_recipe
from unitxt.benchmark import Benchmark

# Importing the standalone profiler configures its process environment.
with patch.dict(os.environ):
    from performance import bluebench_profiler as profiler


class TestBlueBenchProfiler(unittest.TestCase):
    def test_excludes_only_unavailable_subset_without_changing_catalog(self):
        original = load_recipe(profiler.dataset_query)
        selected = profiler.load_profile_recipe(profiler.dataset_query)
        self.assertEqual(set(selected.subsets), set(original.subsets))
        for scenario, benchmark in original.subsets.items():
            expected = set(benchmark.subsets)
            if scenario == "product_help":
                expected.remove("cfpb_product_2023")
            self.assertEqual(set(selected.subsets[scenario].subsets), expected)

        reloaded = load_recipe(profiler.dataset_query)
        self.assertIn("cfpb_product_2023", reloaded.subsets["product_help"].subsets)
        self.assertIn("cfpb_product_watsonx", selected.subsets["product_help"].subsets)

    def test_both_modes_load_the_filtered_benchmark(self):
        loaded_subsets = []

        def capture_recipe(recipe):
            loaded_subsets.append(set(recipe.subsets["product_help"].subsets))
            return {"test": []}

        patches = (
            patch.object(Benchmark, "__call__", return_value={"test": []}),
            patch.object(
                profiler,
                "_source_to_dataset",
                side_effect=lambda source: capture_recipe(source),
            ),
            patch.object(
                profiler,
                "load_dataset",
                side_effect=lambda dataset_query: capture_recipe(dataset_query),
            ),
            patch.object(
                profiler.BlueBenchProfiler,
                "profiler_instantiate_model",
                return_value=MagicMock(),
            ),
            patch.object(profiler, "evaluate", return_value=[]),
        )
        with ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            profiler.profile_no_cprofile()
            profiler.profile_benchmark()

        self.assertEqual(
            loaded_subsets,
            [{"cfpb_product_watsonx"}, {"cfpb_product_watsonx"}],
        )

    def test_comparison_reports_exclusion_and_rejects_different_workloads(self):
        results = {
            "dataset_query": profiler.dataset_query,
            "excluded_bluebench_subsets": profiler.BLUEBENCH_EXCLUDED_SUBSETS,
            "used_eager_mode": False,
            **dict.fromkeys(
                (
                    "load_data_time",
                    "load_recipe",
                    "source_to_dataset",
                    "inference_time",
                    "evaluation_time",
                ),
                1.0,
            ),
        }
        comparison_script = (
            Path(__file__).resolve().parents[2]
            / "performance"
            / "compare_benchmark_performance_results.py"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            baseline = Path(temp_dir) / "main.json"
            candidate = Path(temp_dir) / "pr.json"
            baseline.write_text(json.dumps(results))
            for exclusions, expected_status in (
                (profiler.BLUEBENCH_EXCLUDED_SUBSETS, 0),
                ({}, 1),
            ):
                with self.subTest(exclusions=exclusions):
                    candidate.write_text(
                        json.dumps(
                            {**results, "excluded_bluebench_subsets": exclusions}
                        )
                    )
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(comparison_script),
                            str(baseline),
                            str(candidate),
                        ],
                        env={**os.environ, "UNITXT_MOCK_INFERENCE_MODE": "True"},
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, expected_status, result.stderr)
                    if expected_status == 0:
                        self.assertIn("product_help.cfpb_product_2023", result.stdout)
                        self.assertIn("CFPB CSV export was retired", result.stdout)
                    else:
                        self.assertIn(
                            "different dataset queries or exclusions", result.stderr
                        )

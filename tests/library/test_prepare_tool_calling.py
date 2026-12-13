import json
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

from unitxt.artifact import Artifact
from unitxt.operator import DistributionNotFound, MissingRequirementsError, require
from unitxt.settings_utils import get_settings


class TestToolCallingPreparation(unittest.TestCase):
    def test_catalog_generation_without_reflection_dependencies(self):
        project_dir = Path(__file__).resolve().parents[2]
        settings = get_settings()

        def without_llmevalkit(package):
            if package == "llmevalkit":
                raise DistributionNotFound(package)
            return require(package)

        with settings.context(
            mock_inference_mode=True, skip_artifacts_prepare_and_verify=False
        ), patch("unitxt.operator.require", side_effect=without_llmevalkit), patch(
            "unitxt.catalog.add_to_catalog"
        ) as add_to_catalog:
            runpy.run_path(str(project_dir / "prepare/metrics/tool_calling.py"))

            self.assertFalse(settings.skip_artifacts_prepare_and_verify)
            self.assertEqual(add_to_catalog.call_count, 6)
            generated = {}
            for call in add_to_catalog.call_args_list:
                artifact, name = call.args
                generated[name] = artifact.to_dict()
                catalog_file = (
                    project_dir
                    / "src/unitxt/catalog"
                    / (name.replace(".", "/") + ".json")
                )
                with self.subTest(name=name), catalog_file.open() as file:
                    self.assertEqual(generated[name], json.load(file))

            for name in (
                "metrics.tool_calling.reflection",
                "metrics.tool_calling.reflection.syntactic",
            ):
                with self.subTest(name=name), self.assertRaises(
                    MissingRequirementsError
                ) as error:
                    Artifact.from_dict(generated[name])
                self.assertEqual(error.exception.missing_packages, ["llmevalkit"])

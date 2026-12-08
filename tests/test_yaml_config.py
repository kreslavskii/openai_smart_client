"""Frozen ablation probes and post-evaluation regression cases."""

import importlib.util
import io
import logging
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
import test_client as base

config_module = sys.modules[f"{base.SPEC.name}.openai_config"]


class YamlConfigurationTests(unittest.TestCase):
    def test_all_preregistered_structural_cases(self):
        path = base.ROOT / "audit" / "2026-12-08" / "probes.py"
        spec = importlib.util.spec_from_file_location("frozen_yaml_probes", path)
        probes = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probes)
        result = probes.evaluate(base.ROOT)
        self.assertEqual(len(result), 16)
        for case, passed in result.items():
            with self.subTest(case=case):
                self.assertTrue(passed)

    def test_parser_errors_do_not_disclose_yaml_values_or_tags(self):
        for text in ("api_key: !secret-sentinel value", "api_key: *secret-sentinel",
                     "api_key: [secret-sentinel"):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(text, encoding="utf-8")
                try:
                    config_module.OpenAIConfig.from_yaml(path)
                except yaml.YAMLError:
                    rendered = traceback.format_exc()
                    self.assertNotIn("secret-sentinel", rendered)
                    self.assertIn(str(path), rendered)
                    self.assertIn("line", rendered)
                else:
                    self.fail("Expected a YAML error")

    def test_automatic_parse_warning_does_not_disclose_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("api_key: !secret-sentinel value", encoding="utf-8")
            output = io.StringIO()
            handler = logging.StreamHandler(output)
            config_module.logger.addHandler(handler)
            self.addCleanup(config_module.logger.removeHandler, handler)
            with patch.object(config_module.OpenAIConfig, "_find_config_path", return_value=path):
                self.assertIsNone(config_module._resolve_config(None, None))
            self.assertIn(str(path), output.getvalue())
            self.assertNotIn("secret-sentinel", output.getvalue())


if __name__ == "__main__":
    unittest.main()

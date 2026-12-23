"""Regression tests for client configuration, requests, and model data."""

import json
import io
import os
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import test_client as base

sys.path.insert(0, str(base.ROOT / "scripts"))
import model_data


class ContractTests(unittest.TestCase):
    setUp = base.ClientTests.setUp
    client = base.ClientTests.client

    def test_messages_override_prompt_arguments(self):
        messages = [{"role": "user", "content": "selected"}]
        self.client().call("ignored", system_prompt="ignored", messages=messages)
        self.assertEqual(self.requests[0]["input"], messages)

    def test_explicit_model_wins_over_auto_routing(self):
        self.client().call("simple", model="gpt-6.1-terra", auto_model=True)
        self.assertEqual(self.requests[0]["model"], "gpt-6.1-terra")

    def test_text_presentation_does_not_promote_simple_request(self):
        client = self.client()
        for options in ({"verbosity": "low"},
                        {"format": {"type": "text"}, "verbosity": "low"}):
            with self.subTest(options=options):
                client.call("Reply OK.", auto_model=True, text=options)
                self.assertEqual(self.requests[-1]["model"], "gpt-6-luna")
                self.assertEqual(self.requests[-1]["text"], options)

    def test_json_text_format_does_not_promote_by_itself(self):
        client = self.client()
        for fmt in ({"type": "json_object"}, {
            "type": "json_schema", "name": "empty", "strict": True,
            "schema": {"type": "object", "properties": {},
                       "additionalProperties": False},
        }):
            with self.subTest(format=fmt):
                client.call("Return JSON.", auto_model=True, text={"format": fmt})
                self.assertEqual(self.requests[-1]["model"], "gpt-6-luna")
                self.assertEqual(self.requests[-1]["text"]["format"], fmt)

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    def test_default_models_across_configuration_sources_and_call_paths(self):
        self.results = [base.response("{}")]
        schema = {"type": "json_schema", "json_schema": {
            "name": "empty", "strict": True,
            "schema": {"type": "object", "properties": {},
                       "additionalProperties": False},
        }}
        configs = [base.package.OpenAIConfig(),
                   base.package.OpenAIConfig(web_search=base.package.WebSearchConfig()),
                   base.package.OpenAIConfig.from_yaml(base.ROOT / "openai_config.yaml")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for document in ("", "null", "web_search: {}", "web_search: null",
                             "web_search:\n  tool_choice: required\n"):
                path.write_text(document, encoding="utf-8")
                configs.append(base.package.OpenAIConfig.from_yaml(path))
        for index, config in enumerate(configs):
            with self.subTest(config=index), patch.object(
                base.client_module, "OpenAI", return_value=self.sdk
            ):
                config.api_key = "test-placeholder"
                client = base.package.OpenAIClient(config)
                calls = [(client.call, {}),
                         (client.call_structured, {"response_format": schema}),
                         (client.call_structured, {"response_format": schema, "auto_model": True}),
                         (client.call_web_search, {}),
                         (base.package.call_openai, {"client": client}),
                         (base.package.call_openai_structured, {"client": client, "response_format": schema}),
                         (base.package.call_openai_web_search, {"client": client})]
                for method, options in calls:
                    with self.subTest(method=method.__name__, auto=options.get("auto_model")):
                        method("Return JSON.", **options)
                        self.assertEqual(self.requests[-1]["model"], "gpt-6-luna")

    def test_configured_and_explicit_models_still_override_defaults(self):
        self.results = [base.response("{}")]
        client = self.client(model="gpt-6.1-terra", web_search=base.package.WebSearchConfig(
            model="gpt-6.2-astra"
        ))
        client.call("test")
        client.call_web_search("test")
        self.assertEqual([r["model"] for r in self.requests],
                         ["gpt-6.1-terra", "gpt-6.2-astra"])
        for method in (client.call, client.call_web_search):
            method("test", model="gpt-6.2-sol")
            self.assertEqual(self.requests[-1]["model"], "gpt-6.2-sol")

    def test_schema_promotion_remains_available_as_explicit_policy(self):
        self.assertEqual(base.package.choose_model(strict_schema=True), "gpt-6-luna")
        self.assertEqual(base.package.choose_model(
            strict_schema=True,
            cfg=base.package.RoutingConfig(force_capable_on_strict_schema=True),
        ), "gpt-6.2-sol")

    def test_chat_parameters_and_background_fail_before_transport(self):
        client = self.client()
        for kwargs in ({"n": 2}, {"seed": 1}, {"stop": "END"}, {"background": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                client.call("test", **kwargs)
        self.assertEqual(self.requests, [])

    def test_search_model_and_stream_are_rejected(self):
        client = self.client()
        for call in (client.call, client.call_web_search):
            with self.assertRaises(ValueError):
                call("test", model="gpt-5-search-api")
        with self.assertRaises(ValueError):
            client.call_web_search("test", stream=True)
        self.assertEqual(self.requests, [])

    def test_raw_background_keeps_response_metadata(self):
        self.results = [base.response(status="queued")]
        result = self.client().call("test", background=True, return_raw=True)
        self.assertEqual(result.status, "queued")
        self.assertTrue(self.requests[0]["background"])

    def test_plain_text_rejects_tools_but_raw_passes_them(self):
        client = self.client()
        tools = [{"type": "web_search"}]
        with self.assertRaises(ValueError):
            client.call("test", tools=tools)
        client.call("test", tools=tools, return_raw=True)
        self.assertEqual(self.requests[0]["tools"], tools)

    def test_function_preserves_supplied_client_configuration_and_ownership(self):
        client = self.client(model="gpt-6.1-terra")
        base.package.call_openai("test", client=client,
                                 config=base.package.OpenAIConfig(model="gpt-6-luna"))
        self.assertEqual(self.requests[0]["model"], "gpt-6.1-terra")
        self.assertFalse(self.sdk.is_closed())

    def test_yaml_uses_environment_key_and_ignores_file_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text('api_key: file-placeholder\nmodel: gpt-6-luna\n', encoding="utf-8")
            with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-placeholder"}):
                config = base.package.OpenAIConfig.from_yaml(path)
            self.assertEqual(config.api_key, "environment-placeholder")
            self.assertEqual(config.model, "gpt-6-luna")


class ModelDataTests(unittest.TestCase):
    def test_candidate_cannot_overwrite_accepted_data(self):
        with patch.object(sys, "argv", ["model_data.py", "--candidate", str(model_data.DATA)]), \
             patch.object(sys, "stderr", io.StringIO()), patch.object(model_data, "retrieve") as retrieve:
            with self.assertRaises(SystemExit) as error:
                model_data.main()
            self.assertEqual(error.exception.code, 2)
            retrieve.assert_not_called()

    def test_remote_drift_does_not_accept_new_snapshot(self):
        before = model_data.DATA.read_bytes()
        observed = json.loads(before)
        observed["sources"]["catalog"]["sha256"] = "0" * 64
        with patch.object(sys, "argv", ["model_data.py", "--check-remote"]), \
             patch.object(sys, "stderr", io.StringIO()), \
             patch.object(model_data, "retrieve", return_value=observed):
            self.assertEqual(model_data.main(), 1)
        self.assertEqual(model_data.DATA.read_bytes(), before)

    def test_report_remote_warns_on_hash_changes_without_accepting_data(self):
        before = model_data.DATA.read_bytes()
        observed = json.loads(before)
        for source in observed["sources"].values():
            source["sha256"] = "0" * 64
        with patch.object(sys, "argv", ["model_data.py", "--report-remote"]), \
             patch.object(sys, "stdout", io.StringIO()) as output, \
             patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_STEP_SUMMARY": ""}), \
             patch.object(model_data, "retrieve", return_value=observed):
            self.assertEqual(model_data.main(), 0)
        report = output.getvalue()
        self.assertIn("::warning::Source changes require review: catalog, deprecations, pricing, search", report)
        self.assertIn("Parsed models and shutdown dates are unchanged.", report)
        self.assertNotIn("```diff", report)
        self.assertEqual(model_data.DATA.read_bytes(), before)

    def test_report_remote_shows_data_diff_in_log_and_appends_summary(self):
        before = model_data.DATA.read_bytes()
        observed = json.loads(before)
        observed["sources"]["catalog"]["sha256"] = "0" * 64
        observed["models"].append({"id": "new-example", "category": "Example", "status": "deprecated"})
        observed["shutdown_dates"]["new-example"] = "2099-01-01"
        with tempfile.TemporaryDirectory(dir=base.ROOT) as directory:
            summary = Path(directory) / "summary.md"
            summary.write_text("Existing summary\n", encoding="utf-8")
            with patch.object(sys, "argv", ["model_data.py", "--report-remote"]), \
                 patch.object(sys, "stdout", io.StringIO()) as output, \
                 patch.dict(os.environ, {"GITHUB_ACTIONS": "", "GITHUB_STEP_SUMMARY": str(summary)}), \
                 patch.object(model_data, "retrieve", return_value=observed):
                self.assertEqual(model_data.main(), 0)
            report = summary.read_text(encoding="utf-8")
        self.assertTrue(report.startswith("Existing summary\n"))
        for value in ("```diff", '"id": "new-example"', '"new-example": "2099-01-01"',
                      model_data.SOURCES["catalog"], "Stored data was not updated."):
            self.assertIn(value, report)
            self.assertIn(value, output.getvalue())
        self.assertNotIn("sha256", report)
        self.assertNotIn("retrieved_on", report)
        self.assertEqual(model_data.DATA.read_bytes(), before)

    def test_report_remote_matching_sources_have_no_warning(self):
        observed = json.loads(model_data.DATA.read_bytes())
        with patch.object(sys, "argv", ["model_data.py", "--report-remote"]), \
             patch.object(sys, "stdout", io.StringIO()) as output, \
             patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_STEP_SUMMARY": ""}), \
             patch.object(model_data, "retrieve", return_value=observed):
            self.assertEqual(model_data.main(), 0)
        self.assertIn("Source contents match the reviewed data.", output.getvalue())
        self.assertNotIn("::warning::", output.getvalue())
        self.assertNotIn("```diff", output.getvalue())

    def test_report_remote_propagates_download_and_parser_errors(self):
        for error in (OSError("Download failed"), ValueError("Catalog structure changed")):
            with self.subTest(error=error), \
                 patch.object(sys, "argv", ["model_data.py", "--report-remote"]), \
                 patch.object(model_data, "retrieve", side_effect=error):
                with self.assertRaises(type(error)):
                    model_data.main()

    def test_report_remote_rejects_invalid_data_even_with_source_drift(self):
        before = model_data.DATA.read_bytes()
        today = date.fromisoformat(json.loads(before)["retrieved_on"])
        for target in ("current", "observed"):
            for defect in ("stale", "shutdown", "schema"):
                with self.subTest(target=target, defect=defect), \
                     tempfile.TemporaryDirectory(dir=base.ROOT) as directory:
                    current, observed = json.loads(before), json.loads(before)
                    observed["sources"]["catalog"]["sha256"] = "0" * 64
                    data = current if target == "current" else observed
                    if defect == "stale":
                        data["retrieved_on"] = (today - timedelta(days=31)).isoformat()
                    elif defect == "shutdown":
                        data["shutdown_dates"]["gpt-6.2-sol"] = today.isoformat()
                    else:
                        data["schema_version"] = -1
                    path = Path(directory) / "models.json"
                    path.write_text(json.dumps(current), encoding="utf-8")
                    with patch.object(sys, "argv", ["model_data.py", "--report-remote"]), \
                         patch.object(model_data, "DATA", path), \
                         patch.object(model_data, "date", wraps=date) as calendar, \
                         patch.object(model_data, "retrieve", return_value=observed):
                        calendar.today.return_value = today
                        with self.assertRaises(ValueError):
                            model_data.main()

    def test_remote_check_and_report_are_mutually_exclusive(self):
        with patch.object(sys, "argv", ["model_data.py", "--check-remote", "--report-remote"]), \
             patch.object(sys, "stderr", io.StringIO()), patch.object(model_data, "retrieve") as retrieve:
            with self.assertRaises(SystemExit) as error:
                model_data.main()
            self.assertEqual(error.exception.code, 2)
            retrieve.assert_not_called()

    def test_runtime_registry_matches_reviewed_lifecycle_data(self):
        data = json.loads(model_data.DATA.read_text(encoding="utf-8"))
        catalog = {item["id"]: item for item in data["models"]}
        for name, info in base.package.MODELS_REGISTRY.items():
            with self.subTest(model=name):
                self.assertEqual(info.lifecycle.value, catalog[name]["status"])
                self.assertNotEqual(info.lifecycle, base.package.ModelLifecycle.SHUTDOWN)
                deadline = data["shutdown_dates"].get(name) or data["shutdown_dates"].get(info.snapshot)
                if deadline:
                    self.assertEqual(info.shutdown_date, deadline)
                    self.assertGreater(date.fromisoformat(deadline),
                                       model_data.EXCLUDE_SHUTDOWN_THROUGH)

    def test_retrieval_excludes_shutdown_models_and_year_end_deadlines(self):
        documents = {
            "catalog": (
                "## Flagship models\n"
                "- [Sol](/api/docs/models/gpt-6.2-sol.md): Work\n"
                "## Deprecated models\n"
                "- [Retired](/api/docs/models/retired-example.md): Shut down.\n"
                "- [Year end](/api/docs/models/year-end-example.md): Deprecated.\n"
                "- [Next year](/api/docs/models/next-year-example.md): Deprecated.\n"
            ),
            "deprecations": (
                "## Upcoming deprecations\n"
                "| Dec 31, 2026 | `year-end-example`, `year-end-example-2026-01-01` | Deprecated |\n"
                "| Jan 1, 2027 | `next-year-example`, `next-year-example-2026-01-01` | Deprecated |\n"
                "| Jan 2, 2027 | `retired-example-2026-01-01` | Deprecated |\n"
                "## Feature deprecations\n"
            ),
            "pricing": "",
            "search": "",
        }
        by_url = {model_data.SOURCES[name]: value.encode() for name, value in documents.items()}
        with patch.object(model_data, "urlopen", side_effect=lambda url, **kw: io.BytesIO(by_url[url])), \
             patch.object(model_data, "date", wraps=date) as calendar:
            for today, expected in (
                (date(2026, 12, 12), ["gpt-6.2-sol", "next-year-example"]),
                (date(2027, 1, 1), ["gpt-6.2-sol"]),
            ):
                with self.subTest(today=today):
                    calendar.today.return_value = today
                    data = model_data.retrieve()
                    self.assertEqual([item["id"] for item in data["models"]], expected)
                    self.assertTrue(all(name.startswith("next-year-example")
                                        for name in data["shutdown_dates"]))
                    self.assertEqual(len(data["shutdown_dates"]), 2 if len(expected) == 2 else 0)
                    model_data.validate(data, today)

    def test_validation_rejects_shutdown_entries(self):
        data = json.loads(model_data.DATA.read_text(encoding="utf-8"))
        data["models"][0]["status"] = "shutdown"
        with self.assertRaisesRegex(ValueError, "already shut down"):
            model_data.validate(data, date.fromisoformat(data["retrieved_on"]))

    def test_catalog_parser_rejects_unrecognized_retirement_labels(self):
        text = ('## Flagship models\n- [Sol](/api/docs/models/gpt-6.2-sol.md): Work\n'
                '## Deprecated models\n- [Old](/api/docs/models/old.md): Unrecognized state\n')
        with self.assertRaises(ValueError):
            model_data.parse_catalog(text)

    def test_stale_data_and_crossed_retirement_fail(self):
        data = json.loads(model_data.DATA.read_text(encoding="utf-8"))
        retrieved = date.fromisoformat(data["retrieved_on"])
        model_data.validate(data, retrieved)
        with self.assertRaisesRegex(ValueError, "days old"):
            model_data.validate(data, retrieved + timedelta(days=31))
        data["shutdown_dates"]["gpt-6.2-sol"] = model_data.EXCLUDE_SHUTDOWN_THROUGH.isoformat()
        with self.assertRaisesRegex(ValueError, "shutdown exclusion period"):
            model_data.validate(data, retrieved)


if __name__ == "__main__":
    unittest.main()

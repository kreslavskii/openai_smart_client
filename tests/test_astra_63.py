"""GPT-6.3 request contracts, using the real SDK with an offline transport."""

import copy
import unittest

from openai import PermissionDeniedError

import test_client as base


MODEL = "gpt-6.3-astra"
PERSISTENT = {"experimental": {"persistent": {"deadline": "24h"}}}
JSON_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "empty", "strict": True,
    "schema": {"type": "object", "properties": {}, "additionalProperties": False},
}}


class Astra63Tests(unittest.TestCase):
    setUp = base.ClientTests.setUp
    client = base.ClientTests.client

    def test_registered_model_across_public_call_paths(self):
        info = base.package.MODELS_REGISTRY[MODEL]
        self.assertEqual(info.lifecycle, base.package.ModelLifecycle.ACTIVE)
        self.assertEqual(base.package.MODELS_ALL[MODEL], MODEL)
        self.assertEqual(base.package.MODELS_DEEP_RESEARCH[MODEL], MODEL)
        self.results = [base.response("{}")]
        client = self.client()
        for method, options, expected in (
            (base.package.call_openai, {"auto_model": True}, "{}"),
            (base.package.call_openai_structured, {"response_format": JSON_FORMAT}, {}),
            (base.package.call_openai_web_search, {}, "{}"),
        ):
            with self.subTest(method=method.__name__):
                result = method("Return JSON", client=client, model=MODEL,
                                resolve_snapshot=True, **options)
                self.assertEqual(result, expected)
                self.assertEqual(self.requests[-1]["model"], MODEL)
                self.assertEqual(self.requests[-1]["reasoning"], {"effort": "medium"})

    def test_supported_efforts_and_fast_stream(self):
        client = self.client(model=MODEL)
        for effort in ("low", "medium", "high", "xhigh", "max"):
            for options in ({"reasoning_effort": effort}, {"reasoning": {"effort": effort}}):
                with self.subTest(options=options):
                    client.call("test", **options)
                    self.assertEqual(self.requests[-1]["reasoning"]["effort"], effort)
        self.events = [base.delta(), base.terminal()]
        self.assertEqual(list(client.call("test", stream=True, service_tier="fast")), ["OK"])
        self.assertEqual(self.requests[-1]["service_tier"], "fast")
        self.assertTrue(self.bodies[-1].closed)

    def test_incompatible_options_fail_before_http(self):
        client = self.client(model=MODEL)
        for options, message in (
            ({"reasoning_effort": "none"}, "requires reasoning effort"),
            ({"reasoning": {"effort": "minimal"}}, "requires reasoning effort"),
            ({"reasoning": {"mode": "pro"}}, "mode pro"),
            ({"service_tier": "ultrafast"}, "service_tier"),
            ({"service_tier": "flex"}, "service_tier"),
            ({"temperature": 0.7}, "Omit temperature"),
            ({"top_p": 0.9}, "Omit temperature"),
            ({"top_logprobs": 2}, "Omit temperature"),
            ({"include": ["message.output_text.logprobs"]}, "Remove message"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                client.call("test", **options)
        self.assertEqual(self.requests, [])

    def test_model_specific_checks_preserve_other_models(self):
        client = self.client()
        for model in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-custom"):
            with self.subTest(model=model):
                client.call("test", model=model, reasoning={"mode": "pro", "effort": "high"},
                            service_tier="ultrafast")
                self.assertEqual(self.requests[-1]["reasoning"], {"mode": "pro", "effort": "high"})
                self.assertEqual(self.requests[-1]["service_tier"], "ultrafast")

    def test_persistent_request_omits_default_effort_and_keeps_raw_response(self):
        reasoning = copy.deepcopy(PERSISTENT)
        tools = [{"type": "clock"}]
        self.results = [base.response(status="queued")]
        client = self.client(model=MODEL, reasoning_effort="high",
                             defaults={"reasoning": reasoning, "tools": tools})
        for options in ({}, {"tools": iter(tools), "previous_response_id": "resp_previous"}):
            with self.subTest(options=options):
                result = client.call("test", background=True, return_raw=True, **options)
                self.assertEqual(result.id, "resp_test")
                self.assertEqual(result.status, "queued")
                self.assertEqual(self.requests[-1]["reasoning"], PERSISTENT)
                self.assertEqual(self.requests[-1]["tools"], [{"type": "clock"}])
                self.assertTrue(self.requests[-1]["background"])
        self.assertEqual(self.requests[-1]["previous_response_id"], "resp_previous")
        self.assertEqual(reasoning, PERSISTENT)
        self.assertEqual(tools, [{"type": "clock"}])
        client.call("test", reasoning={"effort": "low"}, tools=[], return_raw=True)
        self.assertEqual(self.requests[-1]["reasoning"], {"effort": "low"})

    def test_persistent_incompatibilities_fail_before_http(self):
        client = self.client(model=MODEL)
        valid = {"reasoning": PERSISTENT, "tools": [{"type": "clock"}], "return_raw": True}
        for options, message in (
            ({"reasoning_effort": "high"}, "Omit reasoning effort"),
            ({"reasoning": {**PERSISTENT, "effort": None}}, "Omit reasoning effort"),
            ({"reasoning": {"experimental": {"persistent": {"deadline": "1h"}}}}, "deadline"),
            ({"reasoning": {"experimental": {"persistent": {}}}}, "deadline"),
            ({"reasoning": {"experimental": {"persistent": None}}}, "deadline"),
            ({"tools": []}, "clock tool"),
            ({"conversation": "conv_test"}, "conversation or truncation"),
            ({"truncation": "auto"}, "conversation or truncation"),
            ({"return_raw": False}, "return_raw=True"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                client.call("test", **{**valid, **options})
        client.config.defaults = {"reasoning_effort": "high"}
        with self.assertRaisesRegex(ValueError, "Omit reasoning effort"):
            client.call("test", **valid)
        self.assertEqual(self.requests, [])

    def test_invalid_json_keeps_selected_model_from_every_configuration_source(self):
        self.results = [base.response("invalid JSON")]
        for model in (MODEL, "gpt-6.2-astra", "gpt-6.1-terra", "gpt-custom"):
            for origin in ("argument", "config", "defaults"):
                for parse in (False, True):
                    with self.subTest(model=model, origin=origin, parse=parse):
                        self.requests.clear()
                        config = {"model": model} if origin == "config" else {}
                        if origin == "defaults":
                            config = {"defaults": {"model": model}}
                        options = {"model": model} if origin == "argument" else {}
                        client = self.client(**config)
                        if parse:
                            with self.assertRaisesRegex(ValueError, "Invalid JSON"):
                                client.call_structured("Return JSON", response_format=JSON_FORMAT,
                                                       auto_escalate=True, **options)
                        else:
                            result = client.call_structured(
                                "Return JSON", response_format=JSON_FORMAT,
                                auto_escalate=True, parse=False, **options,
                            )
                            self.assertEqual(result, "invalid JSON")
                        self.assertEqual([r["model"] for r in self.requests], [model])

    def test_access_error_does_not_replace_or_unregister_model(self):
        self.status_code = 403
        self.results = [{"error": {"message": "Model access unavailable", "type": "permission_error",
                                   "code": "model_not_available"}}]
        with self.assertRaises(PermissionDeniedError):
            self.client().call_structured("Return JSON", model=MODEL,
                                          response_format=JSON_FORMAT, auto_escalate=True)
        self.assertEqual([r["model"] for r in self.requests], [MODEL])
        self.assertIn(MODEL, base.package.MODELS_REGISTRY)


if __name__ == "__main__":
    unittest.main()

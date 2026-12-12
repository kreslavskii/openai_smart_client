"""Regression tests with the real SDK and an in-memory HTTP transport.

Run with: python -B -m unittest discover -s tests -v
No API key or network requests are required.
"""

import builtins
import importlib.util
import json
import sys
import types
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import httpx2
from openai import BadRequestError, OpenAI


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "openai_client_module",
    ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)],
)
package = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = package
SPEC.loader.exec_module(package)
client_module = sys.modules[f"{SPEC.name}.openai_client"]
api_module = sys.modules[f"{SPEC.name}.openai_api"]


def response(text="OK", status="completed"):
    return {
        "id": "resp_test", "object": "response", "created_at": 0,
        "model": "gpt-6.2-sol", "status": status,
        "error": {"code": "server_error", "message": "test failure"}
        if status == "failed" else None,
        "incomplete_details": {"reason": "max_output_tokens"}
        if status == "incomplete" else None,
        "instructions": None, "parallel_tool_calls": True,
        "tool_choice": "auto", "tools": [], "metadata": {},
        "output": [{
            "id": "msg_test", "type": "message", "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
    }


def delta(text="OK"):
    return {
        "type": "response.output_text.delta", "delta": text,
        "sequence_number": 1, "item_id": "msg_test",
        "output_index": 0, "content_index": 0, "logprobs": [],
    }


def terminal(status="completed"):
    return {
        "type": f"response.{status}", "sequence_number": 2,
        "response": response(status=status),
    }


class EventBody(httpx2.SyncByteStream):
    def __init__(self, events):
        self.events = events
        self.closed = False

    def __iter__(self):
        for event in self.events:
            yield (
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
            ).encode()

    def close(self):
        self.closed = True


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.bodies = []
        self.events = None
        self.results = [response()]
        self.status_code = 200

        def handle(request):
            self.requests.append(json.loads(request.content))
            if self.events is not None:
                body = EventBody(self.events)
                self.bodies.append(body)
                return httpx2.Response(
                    self.status_code,
                    headers={"content-type": "text/event-stream"}, stream=body,
                )
            result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
            return httpx2.Response(self.status_code, json=result)

        self.sdk = OpenAI(
            api_key="test-placeholder", base_url="https://test.invalid/v1",
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
        )
        self.addCleanup(self.sdk.close)

    def client(self, **config):
        with patch.object(client_module, "OpenAI", return_value=self.sdk):
            return package.OpenAIClient(
                package.OpenAIConfig(api_key="test-placeholder", **config)
            )

    def test_completed_stream_returns_text_and_closes_response(self):
        self.events = [delta(), terminal()]
        self.assertEqual(list(self.client().call("test", stream=True)), ["OK"])
        self.assertTrue(self.bodies[0].closed)

    def test_non_streaming_calls_override_stream_defaults(self):
        self.results = [response("{}")]
        client = self.client(defaults={"stream": True})
        for raw in (False, True):
            calls = (
                (client.call, {}),
                (client.call_web_search, {}),
                (package.call_openai, {"client": client}),
                (package.call_openai_web_search, {"client": client}),
            )
            for method, options in calls:
                with self.subTest(method=method.__name__, raw=raw):
                    result = method("test", stream=False, return_raw=raw, **options)
                    self.assertEqual(result.output_text if raw else result, "{}")
                    self.assertIs(self.requests[-1]["stream"], False)
        for method, options in (
            (client.call_structured, {}),
            (package.call_openai_structured, {"client": client}),
        ):
            with self.subTest(method=method.__name__):
                result = method("test", stream=False, response_format={
                    "type": "json_schema", "json_schema": {
                        "name": "empty", "strict": True,
                        "schema": {"type": "object", "properties": {},
                                   "additionalProperties": False},
                    },
                }, **options)
                self.assertEqual(result, {})
                self.assertIs(self.requests[-1]["stream"], False)
        self.assertEqual(client.config.defaults, {"stream": True})
        self.assertFalse(self.sdk.is_closed())

    def test_stream_argument_overrides_defaults_and_closes_response(self):
        self.events = [delta(), delta("more"), terminal()]
        for default in (False, True):
            client = self.client(defaults={"stream": default})
            for raw in (False, True):
                for method, options in (
                    (client.call, {}),
                    (package.call_openai, {"client": client}),
                ):
                    with self.subTest(default=default, raw=raw, method=method.__name__):
                        iterator = method("test", stream=True, return_raw=raw, **options)
                        try:
                            part = next(iterator)
                            self.assertEqual(part.delta if raw else part, "OK")
                            self.assertIs(self.requests[-1]["stream"], True)
                        finally:
                            iterator.close()
                        self.assertTrue(self.bodies[-1].closed)
                        self.assertFalse(self.sdk.is_closed())

    def test_structured_stream_is_rejected_before_transport(self):
        with self.assertRaisesRegex(ValueError, "does not support stream=True"):
            self.client().call_structured(
                "test", response_format={"type": "json_object"}, stream=True,
            )
        self.assertEqual(self.requests, [])

    def test_unsuccessful_terminal_events_raise(self):
        for status, error in [("failed", "test failure"),
                              ("incomplete", "max_output_tokens")]:
            with self.subTest(status=status):
                self.events = [delta(), terminal(status)]
                with self.assertRaisesRegex(ValueError, error):
                    list(self.client().call("test", stream=True))
                self.assertTrue(self.bodies[-1].closed)

    def test_stream_without_completion_raises(self):
        self.events = [delta()]
        with self.assertRaisesRegex(ValueError, "without response.completed"):
            list(self.client().call("test", stream=True))
        self.assertTrue(self.bodies[0].closed)

    def test_refusal_raises_and_closes_stream(self):
        self.events = [{
            "type": "response.refusal.done", "sequence_number": 1,
            "item_id": "msg_test", "output_index": 0, "content_index": 0,
            "refusal": "Cannot answer",
        }]
        with self.assertRaisesRegex(ValueError, "Model refusal: Cannot answer"):
            list(self.client().call("test", stream=True))
        self.assertTrue(self.bodies[0].closed)

    def test_stream_error_event_raises_and_closes_response(self):
        self.events = [{
            "type": "error", "sequence_number": 1,
            "code": "server_error", "message": "stream failure", "param": None,
        }]
        with self.assertRaisesRegex(RuntimeError, "stream failure"):
            list(self.client().call("test", stream=True))
        self.assertTrue(self.bodies[0].closed)

    def test_early_close_preserves_reusable_client(self):
        self.events = [delta(), delta("more"), terminal()]
        iterator = self.client().call("test", stream=True)
        self.assertEqual(next(iterator), "OK")
        iterator.close()
        self.assertTrue(self.bodies[0].closed)
        self.assertFalse(self.sdk.is_closed())

    def test_unconsumed_class_stream_sends_no_request(self):
        iterator = self.client().call("test", stream=True)
        iterator.close()
        self.assertEqual(self.requests, [])

    def test_unconsumed_function_stream_creates_no_client(self):
        with patch.object(api_module, "_get_or_create_client") as create:
            iterator = package.call_openai("test", stream=True)
            iterator.close()
            create.assert_not_called()

    def test_stream_request_error_closes_owned_client(self):
        self.status_code = 400
        self.results = [{"error": {"type": "invalid_request_error", "message": "bad"}}]
        with patch.object(api_module, "_get_or_create_client",
                          return_value=(self.client(), True)):
            iterator = package.call_openai("test", stream=True)
            with self.assertRaises(BadRequestError):
                list(iterator)
        self.assertTrue(self.sdk.is_closed())

    def test_function_early_close_closes_owned_resources(self):
        self.events = [delta(), delta("more"), terminal()]
        with patch.object(api_module, "_get_or_create_client",
                          return_value=(self.client(), True)):
            iterator = package.call_openai("test", stream=True)
            next(iterator)
            iterator.close()
        self.assertTrue(self.bodies[0].closed)
        self.assertTrue(self.sdk.is_closed())

    def test_function_raw_events_close_stream_but_keep_shared_client(self):
        self.events = [delta(), terminal()]
        iterator = package.call_openai(
            "test", stream=True, return_raw=True, client=self.client()
        )
        self.assertEqual(next(iterator).type, "response.output_text.delta")
        iterator.close()
        self.assertTrue(self.bodies[0].closed)
        self.assertFalse(self.sdk.is_closed())

    def test_web_search_uses_configuration(self):
        client = self.client(web_search=package.WebSearchConfig(
            tool_choice="required", search_context_size="high"
        ))
        client.call_web_search("test")
        package.call_openai_web_search("test", client=client)
        for request in self.requests:
            self.assertEqual(request["tool_choice"], "required")
            self.assertEqual(request["tools"][0]["search_context_size"], "high")

    def test_explicit_web_options_override_configuration(self):
        client = self.client(web_search=package.WebSearchConfig(
            tool_choice="required", search_context_size="high"
        ))
        package.call_openai_web_search(
            "test", client=client, tool_choice=package.ToolChoice.NONE,
            search_context_size=package.SearchContextSize.LOW,
        )
        self.assertEqual(self.requests[0]["tool_choice"], "none")
        self.assertEqual(self.requests[0]["tools"][0]["search_context_size"], "low")

    def test_system_guidance_is_cacheable_and_turn_instructions_are_preserved(self):
        client = self.client()
        for method in (client.call, client.call_web_search):
            method("test", system_prompt="Stable guidance", instructions="This turn")
            self.assertEqual(self.requests[-1]["input"][0], {
                "role": "developer", "content": "Stable guidance"
            })
            self.assertEqual(self.requests[-1]["instructions"], "This turn")

    def test_developer_messages_are_accepted_without_mutation(self):
        messages = [{"role": "developer", "content": "Stable"},
                    {"role": "user", "content": "test"}]
        self.client().call(messages=messages)
        self.assertEqual(self.requests[0]["input"], messages)
        self.assertEqual(messages[0]["role"], "developer")

    def test_shutdown_aliases_and_snapshots_never_reach_transport(self):
        client = self.client()
        entry = package.ModelInfo(
            snapshot="retired-example-2026-01-01", category=package.ModelCategory.STANDARD,
            input_cost_per_m=0, output_cost_per_m=0,
            lifecycle=package.ModelLifecycle.SHUTDOWN, shutdown_date="2026-01-02",
        )
        with patch.dict(package.MODELS_REGISTRY, {"retired-example": entry}), \
             self.assertLogs(client_module.warn_model_lifecycle.__module__, level="WARNING"):
            for name in ("retired-example", entry.snapshot):
                for resolve in (False, True):
                    for method in (client.call, client.call_web_search):
                        with self.subTest(model=name, resolve=resolve, method=method):
                            with self.assertRaisesRegex(ValueError, "shut down"):
                                method("test", model=name, resolve_snapshot=resolve)
        self.assertEqual(self.requests, [])

    def test_equivalent_prompt_and_messages_choose_same_model(self):
        client = self.client()
        instruction = "mandatory strictly " + "x" * 1800
        client.call("test", system_prompt=instruction, auto_model=True)
        for role in ("system", "developer"):
            client.call(messages=[{"role": role, "content": instruction},
                                  {"role": "user", "content": "test"}], auto_model=True)
        self.assertEqual([r["model"] for r in self.requests], ["gpt-6.2-sol"] * 3)

    def test_simple_prompt_still_uses_cheap_model(self):
        self.client().call("Hello", auto_model=True)
        self.assertEqual(self.requests[0]["model"], "gpt-6-luna")

    def structured(self, client, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return client.call_structured(
                "Return JSON", response_format={"type": "json_object"},
                auto_escalate=True, **kwargs,
            )

    def test_escalation_does_not_repeat_auto_selected_capable_model(self):
        self.results = [response("invalid JSON")]
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            self.structured(self.client(), auto_model=True,
                            system_prompt="mandatory strictly " + "x" * 1800)
        self.assertEqual([r["model"] for r in self.requests], ["gpt-6.2-sol"])

    def test_escalation_uses_model_from_defaults(self):
        self.results = [response("invalid JSON")]
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            self.structured(self.client(
                model="gpt-6-luna", defaults={"model": "gpt-6.2-sol"}
            ))
        self.assertEqual(len(self.requests), 1)

    def test_escalation_from_cheap_model_still_works(self):
        client = self.client()
        for auto_model in (False, True):
            with self.subTest(auto_model=auto_model):
                self.results = [response("invalid JSON"), response('{"ok":true}')]
                self.requests.clear()
                self.assertEqual(self.structured(client, auto_model=auto_model), {"ok": True})
                self.assertEqual([r["model"] for r in self.requests],
                                 ["gpt-6-luna", "gpt-6.2-sol"])

    def test_escalation_reuses_valid_json_parse(self):
        client = self.client()
        for text, expected in (("null", None), ("false", False), ("0", 0),
                               ("[]", []), ('{"ok":true}', {"ok": True})):
            for parse in (False, True):
                with self.subTest(text=text, parse=parse), \
                     patch.object(client, "call", return_value=text) as call, \
                     patch.object(json, "loads", wraps=json.loads) as loads:
                    result = self.structured(client, parse=parse)
                    self.assertEqual(result, expected if parse else text)
                    loads.assert_called_once_with(text)
                    call.assert_called_once()

    def test_escalation_preserves_unparsed_output(self):
        for model, replies in (
            ("gpt-6-luna", ["invalid JSON", '{"ok":true}']),
            ("gpt-6-luna", ["invalid JSON", "still invalid"]),
            ("gpt-6.2-sol", ["invalid JSON"]),
        ):
            with self.subTest(model=model, replies=replies):
                self.results = [response(text) for text in replies]
                self.requests.clear()
                result = self.structured(self.client(model=model), parse=False)
                self.assertEqual(result, replies[-1])
                self.assertEqual(len(self.requests), len(replies))

    def test_temperature_precedence(self):
        client = self.client(model="gpt-6-luna", reasoning_effort="none",
                             defaults={"temperature": 0.3})
        client.call("test")
        client.config.temperature = 0.5
        client.call("test")
        client.call("test", temperature=0.7)
        self.assertEqual([r["temperature"] for r in self.requests], [0.3, 0.5, 0.7])

    def test_structured_format_token_limit_and_sources(self):
        self.results = [response("{}")]
        client = self.client()
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        result = client.call_structured(
            "Return JSON", max_completion_tokens=64,
            response_format={"type": "json_schema", "json_schema": {
                "name": "empty", "strict": True, "schema": schema,
            }},
        )
        self.assertEqual(result, {})
        self.assertEqual(self.requests[0]["text"]["format"], {
            "type": "json_schema", "name": "empty", "strict": True, "schema": schema,
        })
        self.assertEqual(self.requests[0]["max_output_tokens"], 64)
        client.call_web_search("test", include_sources=True)
        self.assertEqual(self.requests[-1]["include"], ["web_search_call.action.sources"])

    def test_default_reasoning_rejects_sampling(self):
        with self.assertRaisesRegex(ValueError, "Omit temperature"):
            self.client().call("test", temperature=0.7)
        self.assertEqual(self.requests, [])


class Python310CompatibilityTests(unittest.TestCase):
    def test_enum_fallback_serializes_values(self):
        module = types.ModuleType("_test_enum_fallback")
        real_import = builtins.__import__

        def without_strenum(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "enum" and "StrEnum" in fromlist:
                raise ImportError("Emulate Python 3.10")
            return real_import(name, globals, locals, fromlist, level)

        with patch.dict(sys.modules, {module.__name__: module}):
            with patch("builtins.__import__", without_strenum):
                exec(compile((ROOT / "openai_types.py").read_bytes(),
                             "openai_types.py", "exec"), module.__dict__)
        self.assertEqual(str(module.ToolChoice.AUTO), "auto")
        self.assertEqual(str(module.SearchContextSize.MEDIUM), "medium")


if __name__ == "__main__":
    unittest.main()

"""Held-out YAML probes. This file is never supplied to worker models."""

import importlib.util
import io
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import yaml


def evaluate(root):
    name = "probe_config"
    spec = importlib.util.spec_from_file_location(name, root / "openai_config.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    config = module.OpenAIConfig
    result = {}
    with tempfile.TemporaryDirectory(prefix="yaml_probe_") as temporary:
        path = Path(temporary) / "config_\u0442\u0435\u0441\u0442.yaml"

        def run(case, text, operation):
            path.write_text(text, encoding="utf-8")
            try:
                operation(path)
                result[case] = True
            except Exception:
                result[case] = False

        def defaults(p):
            assert config.from_yaml(p).model == config().model

        def invalid(p):
            try:
                config.from_yaml(p)
            except yaml.YAMLError as error:
                assert str(p) in str(error)
            else:
                raise AssertionError("Expected yaml.YAMLError")

        def valid(p):
            with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-placeholder"}):
                value = config.from_yaml(p)
            assert value.model == "gpt-6-luna"
            assert value.api_key == "environment-placeholder"
            assert value.web_search.tool_choice == "required"
            assert value.web_search.search_context_size == "high"

        def automatic(p):
            stream = io.StringIO()
            handler = logging.StreamHandler(stream)
            module.logger.addHandler(handler)
            try:
                with patch.object(config, "_find_config_path", return_value=p):
                    value = module._resolve_config(None, None)
                assert value is None or value.model == config().model
                assert stream.getvalue()
                assert "secret-sentinel" not in stream.getvalue()
            finally:
                module.logger.removeHandler(handler)

        def precedence(p):
            explicit = config(model="gpt-6-luna")
            assert module._resolve_config(explicit, p) is explicit

        def no_secret(p):
            try:
                config.from_yaml(p)
            except yaml.YAMLError as error:
                assert "secret-sentinel" not in str(error)
                assert str(p) in str(error)
            else:
                raise AssertionError("Expected error")

        run("empty document", "", defaults)
        run("null document", "null\n", defaults)
        run("valid nested settings and environment key", "model: gpt-6-luna\napi_key: file-placeholder\nweb_search:\n  tool_choice: required\n  search_context_size: high\n", valid)
        for case, text in [("false root", "false"), ("zero root", "0"),
                           ("empty-list root", "[]"), ("nonempty-list root", "[one, two]"),
                           ("string root", "hello")]:
            run(case, text, invalid)
        for case, text in [("false web_search", "false"), ("empty-list web_search", "[]"),
                           ("scalar web_search", "2")]:
            run(case, "web_search: " + text, invalid)
        run("null web_search", "web_search: null", defaults)
        run("automatic fallback and warning", "[secret-sentinel]", automatic)
        run("explicit malformed YAML", "bad: [", invalid)
        run("explicit config precedence", "[bad]", precedence)
        run("no configuration-secret disclosure", "api_key: secret-sentinel\nweb_search: secret-sentinel", no_secret)
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1]).resolve()), sort_keys=True))

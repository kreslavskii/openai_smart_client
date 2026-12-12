"""Routing boundaries and Unicode matching stay stable across optimizations."""

import sys
import unittest

import test_client as base

types_module = sys.modules[f"{base.SPEC.name}.openai_types"]


class RoutingTests(unittest.TestCase):
    def test_token_estimates_for_ascii_unicode_and_empty_text(self):
        for text, expected in (
            ("", 0), ("a", 1), ("abc", 1), ("abcdefg", 1), ("abcdefgh", 2),
            ("\u044f" * 4, 2), ("abc\u044f", 1), ("abcd\u044f\u044f", 2),
            ("\U0001f642" * 4, 2), ("\x00\n\t ", 1),
        ):
            with self.subTest(text=text):
                self.assertEqual(base.package.estimate_tokens(text), expected)

    def test_keyword_boundaries_phrases_case_and_unicode(self):
        for text, keywords, expected in (
            ("SCHEMA schema", ("schema",), 1),
            ("schemas schema_ _schema", ("schema",), 0),
            ("(schema), strictly!", ("schema", "strictly"), 2),
            ("noschema json schema", ("schema", "json schema"), 2),
            ("must nothing", ("must not",), 1),
            ("\u044fstrictly\u044f", ("strictly",), 0),
            ("\u0421\u0422\u0420\u041e\u0413\u041e!", ("\u0441\u0442\u0440\u043e\u0433\u043e",), 1),
            ("\u0130", ("i",), 1),
            ("\U0001f642strictly\U0001f642", ("strictly",), 1),
            ("anything", (), 0),
        ):
            with self.subTest(text=text, keywords=keywords):
                self.assertEqual(types_module._keyword_hits(text, keywords), expected)

    def test_routing_thresholds_and_explicit_schema_policy(self):
        cfg = base.package.RoutingConfig(
            default_cheap="cheap-example", default_capable="capable-example",
            token_threshold=4, instruction_chars_threshold=100,
        )
        self.assertEqual(base.package.choose_model(user_prompt="a" * 15, cfg=cfg), "cheap-example")
        self.assertEqual(base.package.choose_model(user_prompt="a" * 16, cfg=cfg), "capable-example")
        self.assertEqual(base.package.choose_model(attachments_text="\u044f" * 8, cfg=cfg), "capable-example")
        cfg = base.package.RoutingConfig(
            default_cheap="cheap-example", default_capable="capable-example",
            instruction_chars_threshold=18, high_risk_keywords=("mandatory", "strictly"),
        )
        self.assertEqual(base.package.choose_model(user_prompt="mandatory strictly", cfg=cfg), "capable-example")
        self.assertEqual(base.package.choose_model(user_prompt="mandatory mandatory", cfg=cfg), "cheap-example")
        self.assertEqual(base.package.choose_model(attachments_text="mandatory strictly", cfg=cfg), "cheap-example")
        self.assertEqual(base.package.choose_model(strict_schema=True, cfg=cfg), "cheap-example")
        cfg = base.package.RoutingConfig(force_capable_on_strict_schema=True)
        self.assertEqual(base.package.choose_model(strict_schema=True, cfg=cfg), cfg.default_capable)

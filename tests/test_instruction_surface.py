"""Prevent unmeasured instruction growth after the registered ablation decision."""

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class InstructionSurfaceTests(unittest.TestCase):
    def test_root_guidance_matches_selected_condition(self):
        protocol = json.loads((ROOT / "audit/2026-12-08/protocol.json").read_text(encoding="utf-8"))
        report = json.loads((ROOT / "audit/2026-12-08/report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["selected_condition"], "C")
        self.assertEqual((ROOT / "AGENTS.md").read_bytes(), protocol["minimal_root"].encode("utf-8"))

    def test_no_extra_tracked_instruction_files(self):
        tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
        extra = []
        for name in tracked:
            path = Path(name)
            if name.startswith("audit/") and path.name not in {"AGENTS.md", "SKILL.md"}:
                continue
            if name == "AGENTS.md":
                continue
            if path.suffix in {".md", ".mdc", ".rst", ".rules"} or path.name == ".cursorrules":
                extra.append(name)
        self.assertEqual(extra, [], "Additional agent prose requires a new registered evaluation")


if __name__ == "__main__":
    unittest.main()

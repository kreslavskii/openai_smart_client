"""Capture file sizes and classify baseline documentation claims for review."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audit" / "2026-12-08"


def classify(path: str, text: str) -> tuple[str, str]:
    lower = text.lower()
    if path == "CHANGELOG.md" or path == "TEMP_DOC_ALIGNMENT_LOG.md":
        return "restates_code", "git history; historical assertions are not live instructions"
    if path == "MODEL_REFERENCE.md":
        if any(word in lower for word in ("reasoning", "cost", "complex", "prefer", "main use", "purpose")):
            return "judgment", "ablation candidate; task selection and model trade-offs"
        return "mechanically_enforceable", "data/models.json; scripts/model_data.py; ModelDataTests"
    if text.startswith("```") or re.search(r"\b(default|signature|dataclass|typedDict|class |def )", text, re.I):
        return "restates_code", "public signatures, dataclasses, registry, and executable examples"
    if any(word in lower for word in (
        "raise", "reject", "close", "stream", "inherit", "precedence", "override", "retries",
        "yaml", "api_key", "response_format", "max_completion", "shutdown", "temperature",
        "schema", "instructions=", "developer", "auto_model", "escalat", "return_raw", "test",
        "cache", "reasoning", "messages", "background", "source", "python", "requirement",
    )):
        return "mechanically_enforceable", "tests/test_client.py; tests/test_contracts.py; CI"
    if any(word in lower for word in ("prefer", "should", "before", "custom", "review", "heuristic", "choose")):
        return "judgment", "ablation candidate"
    return "restates_code", "code, dependency manifest, or navigation metadata"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(ROOT.glob("*.md"))
    records = []
    for path in paths:
        data = path.read_bytes()
        text = data.decode("utf-8-sig")
        lines = text.splitlines()
        claims = []
        start = None
        block = []
        fence = False
        for number, line in enumerate(lines + [""], 1):
            if line.startswith("```"):
                fence = not fence
            if line and start is None:
                start = number
            if line:
                block.append(line)
            if not fence and (not line or line.startswith(("- ", "| "))):
                if block:
                    claim = "\n".join(block)
                    category, destination = classify(path.name, claim)
                    claims.append({"lines": [start, number if line else number - 1],
                                   "claim": claim, "category": category, "enforcement_or_basis": destination})
                block, start = [], None
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path.name],
                                 cwd=ROOT, capture_output=True).returncode == 0
        records.append({"path": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                        "tracked": tracked, "encoding": "utf-8", "bom": data.startswith(b"\xef\xbb\xbf"),
                        "crlf": data.count(b"\r\n"), "lf": data.count(b"\n"), "claims": claims})
    result = {"baseline": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "absent": ["AGENTS.md", "SKILL.md", ".cursor/rules", ".cursorrules", ".github/copilot-instructions.md"],
              "scope": "Repository documentation; external installed skills and global session instructions are outside this repository. Ignored local historical notes are inventoried but not experiment inputs.",
              "files": records}
    (OUT / "inventory.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Inventoried", len(records), "files and", sum(len(item["claims"]) for item in records), "claim units")


if __name__ == "__main__":
    main()

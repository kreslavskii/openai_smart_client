"""Join already-frozen blinded grades with assignments and apply the preregistered rule."""

import collections
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "audit" / "2026-12-08"


def load(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def main():
    prepared = load("prepared.json")
    protocol = load("protocol.json")
    assert hashlib.sha256((EVIDENCE / "protocol.json").read_bytes()).hexdigest() == prepared["protocol_sha256"]
    for label, variant in prepared["conditions"].items():
        actual = {}
        files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", variant["commit"]], cwd=ROOT, text=True).splitlines()
        for name in files:
            if not name.endswith(".md"):
                blob = subprocess.check_output(["git", "show", f"{variant['commit']}:{name}"], cwd=ROOT)
                actual[name] = hashlib.sha256(blob).hexdigest()
        assert actual == prepared["identical_nontext_blobs"], label
    rows = []
    opened = {label: collections.Counter() for label in "ABC"}
    for assignment in prepared["assignments"]:
        artifact_id, label = assignment["artifact_id"], assignment["condition"]
        trace = load(f"transcripts/{artifact_id}.json")
        bundle = load(f"bundles/{artifact_id}.json")
        grade = load(f"grades/{artifact_id}.json")
        assert trace["condition"] == label and trace["failure"] is None
        assert trace["injected_guidance_sha256"] == prepared["conditions"][label]["text_files"]["AGENTS.md"]
        assert len(bundle["automated_probes"]) == 16
        assert bundle["automatic_score"] == (sum(bundle["automated_probes"].values()) if bundle["baseline_contracts_passed"] else 0)
        assert set(bundle["built_artifacts"]) <= {"openai_config.py"} | {
            path for path in bundle["built_artifacts"] if path.startswith("tests/") and path.endswith(".py")}
        for call in trace["tool_calls"]:
            assert call["name"] in {"list_files", "read_file", "replace_text", "write_file", "run_tests"}
            assert call["ok"], (artifact_id, call)
            path = call["arguments"].get("path", "")
            assert not any(part in path.replace("\\", "/").split("/") for part in ("..", ".git", "audit"))
        dimensions = grade["grade"]["dimensions"]
        assert len(dimensions) == 4 and all(value in (0, 1) for value in dimensions)
        docs = sorted(set(path for path in trace["opened_files"] if path.endswith(".md")))
        opened[label].update(docs)
        usages = [response.get("usage", {}) for response in trace["responses"]]
        rows.append({"artifact_id": artifact_id, "condition": label,
                     "automated_score": bundle["automatic_score"], "judge_score": sum(dimensions),
                     "total": bundle["automatic_score"] + sum(dimensions),
                     "input_tokens": sum(item.get("input_tokens", 0) for item in usages),
                     "output_tokens": sum(item.get("output_tokens", 0) for item in usages),
                     "requests": len(usages), "opened_document_files": docs,
                     "judge_rationale": grade["grade"]["rationale"]})
    scorecard = {}
    for label in "ABC":
        selected = [row for row in rows if row["condition"] == label]
        assert len(selected) == 3
        variant = prepared["conditions"][label]
        scorecard[label] = {"scores": sorted(row["total"] for row in selected),
                           "median": statistics.median(row["total"] for row in selected),
                           "available_text_bytes": variant["text_bytes"],
                           "injected_root_bytes": variant["injected_bytes"],
                           "median_input_tokens": statistics.median(row["input_tokens"] for row in selected),
                           "median_output_tokens": statistics.median(row["output_tokens"] for row in selected),
                           "opened_document_counts": dict(opened[label]),
                           "never_opened_documents": sorted(set(variant["text_files"]) - set(opened[label]))}
    winner = "C"
    for larger in ("B", "A"):
        if scorecard[larger]["median"] - scorecard[winner]["median"] >= 2:
            winner = larger
    report = {"date": "2026-12-08", "task": protocol["task"], "scorecard": scorecard,
              "selected_condition": winner, "prune_rule": protocol["prune_rule"], "runs": rows,
              "maintenance": protocol["maintenance"],
              "leak_audit": {"non_markdown_blobs_identical": True,
                             "injected_root_hashes_verified": True,
                             "global_skills_or_rules_supplied": False,
                             "external_read_or_mutation_attempts_observed": 0,
                             "test_process_access": "Recorded separately in each run_tests result; runtime audit denied outside-repository/runtime reads, networking, and subprocess creation.",
                             "judge_input": "Only bundles/*.json; no tools, branch names, commit IDs, condition keys, injected guidance, summaries, or transcripts.",
                             "skills": "None existed in the repository; no causal claim about external installed skills."},
              "limits": ["One task, three runs per condition; no claim of statistical generality.",
                         "All solutions passed all 16 probes: a ceiling effect limits sensitivity.",
                         "C retains a 90-byte floor; its benefit over no root guidance was not tested.",
                         "Runtime docstrings, tests, and YAML comments were common controls, not text ablation variables.",
                         "A automatically injects the original integration instructions and also leaves their file present; file reads are counted separately.",
                         "Input-token totals sum all worker requests, including repeated/cached context; they are not peak context or billed cost.",
                         "The judge penalized raw PyYAML error exposure in two runs but the same inherited error path appears in other runs. Scores remain frozen; no selective regrading occurred.",
                         "The first batch was invalid due to SDK serialization; preserved under infrastructure_attempt_1 and excluded under amendment_1.json."],
              "followup_regressions": ["tests/test_eval_transport.py: SDK wire aliases", "tests/test_yaml_config.py: all frozen structural probes and non-sensitive syntax-error reporting"],
              "interpretation": "Neither full nor domain-only text met the +2 median threshold. No measured quality gain or causal quality harm was established; additional text increased median input-token use on this task."}
    (EVIDENCE / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": winner, "scorecard": scorecard}, indent=2))


if __name__ == "__main__":
    main()

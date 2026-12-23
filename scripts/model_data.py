"""Check model data offline, detect upstream drift, or write a review candidate."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "models.json"
EXCLUDE_SHUTDOWN_THROUGH = date(2026, 12, 31)
SOURCES = {
    "catalog": "https://developers.openai.com/api/docs/models/all.md",
    "deprecations": "https://developers.openai.com/api/docs/deprecations.md",
    "pricing": "https://developers.openai.com/api/docs/pricing.md",
    "search": "https://developers.openai.com/api/docs/guides/tools-web-search.md",
}


def parse_catalog(text: str) -> list[dict[str, str]]:
    records = {}
    category = ""
    for line in text.splitlines():
        if line.startswith("## "):
            category = line[3:].strip()
        match = re.match(r"- \[.+?\]\(/api/docs/models/([\w.-]+)\.md\): (.+)", line)
        if not match:
            continue
        model, description = match.groups()
        status = "active"
        if description.startswith("Shut down."):
            status = "shutdown"
        elif description.startswith("Deprecated."):
            status = "deprecated"
        if category == "Deprecated models" and status == "active":
            raise ValueError(f"Unknown lifecycle label: {model}")
        records[model] = {"id": model, "category": category, "status": status}
    if "`gpt-rosalind-research`" in text:
        records["gpt-rosalind-research"] = {
            "id": "gpt-rosalind-research", "category": "Life sciences", "status": "active"
        }
    if not records or "gpt-6.2-sol" not in records:
        raise ValueError("Catalog structure changed; review the parser before updating data")
    return sorted(records.values(), key=lambda item: item["id"])


def parse_retirements(text: str) -> dict[str, str]:
    upcoming = text.split("## Upcoming deprecations", 1)[1].split("## Feature", 1)[0]
    result = {}
    for line in upcoming.splitlines():
        cells = line.split("|")
        if len(cells) < 4 or "Deprecated" not in cells[3]:
            continue
        value = cells[1].strip().strip("*")
        shutdown = datetime.strptime(value, "%b %d, %Y").date().isoformat()
        for model in re.findall(r"`([^`]+)`", cells[2]):
            result[model] = shutdown
    if not result:
        raise ValueError("No retirement dates parsed; upstream structure may have changed")
    return dict(sorted(result.items()))


def retrieve() -> dict:
    sources, documents = {}, {}
    for name, url in SOURCES.items():
        with urlopen(url, timeout=30) as response:
            raw = response.read()
        documents[name] = raw.decode("utf-8")
        sources[name] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest()}
    models = parse_catalog(documents["catalog"])
    if "gpt-5-search-api" in documents["search"]:
        models.append({"id": "gpt-5-search-api", "category": "Chat Completions search",
                       "status": "active"})
    today = date.today()
    cutoff = max(today, EXCLUDE_SHUTDOWN_THROUGH).isoformat()
    shutdown_dates = parse_retirements(documents["deprecations"])
    excluded = {item["id"] for item in models if item["status"] == "shutdown"}
    excluded.update(model for model, deadline in shutdown_dates.items() if deadline <= cutoff)
    models = [item for item in models if item["id"] not in excluded]
    shutdown_dates = {
        model: deadline for model, deadline in shutdown_dates.items()
        if deadline > cutoff
        and model not in excluded
        and re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model) not in excluded
    }
    return {"schema_version": 1, "retrieved_on": today.isoformat(),
            "sources": sources, "models": sorted(models, key=lambda item: item["id"]),
            "shutdown_dates": shutdown_dates}


def validate(data: dict, today: date) -> None:
    if data["schema_version"] != 1:
        raise ValueError("Unsupported model-data schema")
    age = (today - date.fromisoformat(data["retrieved_on"])).days
    if not 0 <= age <= 30:
        raise ValueError(f"Model data is {age} days old; retrieve and review current sources")
    if set(data["sources"]) != set(SOURCES):
        raise ValueError("Model sources changed without a corresponding checker update")
    for name, source in data["sources"].items():
        if source["url"] != SOURCES[name] or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]):
            raise ValueError(f"Invalid source provenance: {name}")
    ids = set()
    for model in data["models"]:
        if model["id"] in ids or not re.fullmatch(r"[\w.-]+", model["id"]):
            raise ValueError(f"Invalid or duplicate model ID: {model['id']}")
        ids.add(model["id"])
        if model["status"] == "shutdown":
            raise ValueError("Catalog contains a model already shut down")
        if model["status"] not in {"active", "deprecated"}:
            raise ValueError(f"Invalid lifecycle: {model['id']}")
    cutoff = max(today, EXCLUDE_SHUTDOWN_THROUGH)
    if any(date.fromisoformat(value) <= cutoff for value in data["shutdown_dates"].values()):
        raise ValueError("Catalog contains a date within the shutdown exclusion period")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    remote = parser.add_mutually_exclusive_group()
    remote.add_argument("--check-remote", action="store_true", help="Fail on any upstream source change")
    remote.add_argument("--report-remote", action="store_true", help="Report upstream changes without failing on drift")
    parser.add_argument("--candidate", type=Path, help="Write observations for review; does not accept or replace data")
    parser.add_argument("--list", action="store_true", help="Print model IDs, catalog groups, and lifecycle states")
    args = parser.parse_args()
    if args.candidate and args.candidate.resolve() == DATA.resolve():
        parser.error("Write a separate candidate, review its diff, then explicitly replace data/models.json")
    current = json.loads(DATA.read_text(encoding="utf-8"))
    if args.candidate or args.check_remote or args.report_remote:
        observed = retrieve()
        if args.candidate:
            args.candidate.parent.mkdir(parents=True, exist_ok=True)
            args.candidate.write_text(json.dumps(observed, indent=2) + "\n", encoding="utf-8")
            return 0
        changed = [key for key in SOURCES if current["sources"][key] != observed["sources"][key]]
        if args.report_remote:
            validate(current, date.today())
            validate(observed, date.today())
            lines = ["## Model source review", ""]
            if changed:
                message = "Source changes require review: " + ", ".join(changed)
                prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "Warning: "
                print(prefix + message)
                lines.extend([message, "", *[f"- [{key}]({SOURCES[key]})" for key in changed]])
            else:
                lines.append("Source contents match the reviewed data.")
            fields = ("models", "shutdown_dates")
            difference = list(difflib.unified_diff(
                json.dumps({key: current[key] for key in fields}, indent=2).splitlines(),
                json.dumps({key: observed[key] for key in fields}, indent=2).splitlines(),
                fromfile="reviewed model data", tofile="current source data", lineterm="",
            ))
            if difference:
                lines.extend(["", "```diff", *difference, "```"])
            else:
                lines.extend(["", "Parsed models and shutdown dates are unchanged."])
            if changed:
                lines.extend(["", "Review changed sources, including pricing and search guidance, "
                              "before accepting a new snapshot. Stored data was not updated."])
            report = "\n".join(lines) + "\n"
            print(report, end="")
            if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
                with Path(summary).open("a", encoding="utf-8") as output:
                    output.write(report)
            return 0
        if changed:
            print("Source drift requires review: " + ", ".join(changed), file=sys.stderr)
            return 1
    validate(current, date.today())
    if args.list:
        for model in current["models"]:
            print(f"{model['id']}\t{model['category']}\t{model['status']}")
        return 0
    print("Model data: provenance, schema, freshness, and retirement dates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fit on human-annotated RAGTruth train QA. Report only IDs and outcomes on disjoint test QA."""

import argparse
import hashlib
import json
import random
import zipfile
from pathlib import Path

from benchmark import save
from groundwork import ProviderError, configured
from groundwork.grounding import RUBRIC, fit, judge_support, metrics

REVISION = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"


def sample(path, n):
    base = f"RAGTruth-{REVISION}/dataset/"
    with zipfile.ZipFile(path) as archive:
        with archive.open(base + "source_info.jsonl") as stream:
            sources = {
                s["source_id"]: s["source_info"] for s in map(json.loads, stream) if s["task_type"] == "QA"
            }
        with archive.open(base + "response.jsonl") as stream:
            eligible = [
                r
                for r in map(json.loads, stream)
                if r["quality"] == "good"
                and r["source_id"] in sources
                and len(sources[r["source_id"]]["passages"]) <= 1800
                and len(r["response"]) <= 500
            ]
    random.Random(42).shuffle(eligible)
    used = set()
    selection = []
    for split in ("train", "test"):
        for supported in (False, True):
            count = 0
            for r in eligible:
                sid = r["source_id"]
                info = sources[sid]
                if (
                    r["split"] != split
                    or (not r["labels"]) != supported
                    or sid in used
                    or info["passages"] in used
                    or info["question"].casefold() in used
                ):
                    continue
                used.update((sid, info["passages"], info["question"].casefold()))
                selection.append((r, info))
                count += 1
                if count == n:
                    break
            if count != n:
                raise ValueError("Not enough distinct eligible sources")
    return selection


def audit(archive, output, n, judge):
    selected = sample(archive, n)
    config = {
        "revision": REVISION,
        "per_class_per_split": n,
        "model": judge.model,
        "protocol": judge.protocol,
        "rubric_sha256": hashlib.sha256(RUBRIC.encode()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    report = {"config": config, "rows": []}
    if output.exists():
        report = json.loads(output.read_text(encoding="utf8"))
        if config != report["config"] or [r["id"] for r in report["rows"]] != [
            r["id"] for r, _ in selected[: len(report["rows"])]
        ]:
            raise ValueError("Changed audit inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    for r, info in selected[len(report["rows"]) :]:
        if r["split"] == "test" and "train_rates" not in report:
            report["train_rates"] = fit(report["rows"])
            save(output, report)
        try:
            prediction = judge_support(judge, info["question"], info["passages"], r["response"])
        except ProviderError:
            prediction = None
        report["rows"].append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "split": r["split"],
                "prediction": prediction,
                "human": not r["labels"],
            }
        )
        save(output, report)
        print(len(report["rows"]), r["split"], prediction, flush=True)
    report["holdout"] = metrics([r for r in report["rows"] if r["split"] == "test"], report["train_rates"])
    save(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-class", type=int, default=10)
    args = parser.parse_args()
    report = audit(args.archive, args.output, args.per_class, configured("judge"))
    print(report["holdout"])

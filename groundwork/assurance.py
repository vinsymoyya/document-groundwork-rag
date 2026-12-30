"""Paired evaluation and blinded judge audit. No provider credentials needed for analysis."""

import math
import random
import re
from collections import Counter
from statistics import mean


def score(case, result):
    """First failure wins. A malformed response is not a successful refusal."""
    if result["abstained"]:
        if result["reason"] not in ("no_retrieval", "model_abstention"):
            return result["reason"]
        return "pass" if case["term"] is None else result["reason"]
    if case["term"] is None:
        return "false_answer"
    matches = [
        s
        for s in result["sources"]
        if s["document"] == case["source"]
        and (s["page"] if s["kind"] == "pdf" else s["timestamp_ms"]) == case["location"]
    ]
    if not matches:
        return "wrong_location"
    pattern = r"(?<!\w)" + re.escape(case["term"]) + r"(?!\d|\.\d)"
    if not re.search(pattern, result["answer"], re.I):
        return "wrong_answer"
    if not any(re.search(pattern, s["quote"], re.I) for s in matches):
        return "missing_support"
    return "pass"


def paired(rows):
    arms = {a: {} for a in "AB"}
    for row in rows:
        arm = arms[row["variant"]]
        if row["id"] in arm:
            raise ValueError("Duplicate case")
        arm[row["id"]] = int(row["outcome"] == "pass")
    a, b = arms.values()
    if not a or a.keys() != b.keys():
        raise ValueError("Require complete matched pairs")
    delta = [b[i] - a[i] for i in sorted(a)]
    wins, losses = delta.count(1), delta.count(-1)
    n = wins + losses
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    rng = random.Random(42)
    boot = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(2000))
    return {
        "pairs": len(delta),
        "wins": wins,
        "losses": losses,
        "delta": mean(delta),
        "paired_bootstrap_95": [boot[49], boot[1949]],
        "exact_mcnemar_p": p,
        "verdict": ("improved" if wins > losses else "regressed") if p < 0.05 else "inconclusive",
    }


def calibration(rows, labels):
    expected = {row["review_id"]: row for row in rows}
    if len(expected) != len(rows) or not rows:
        raise ValueError("Missing or duplicate evaluation rows")
    seen = set()
    counts = Counter()
    disagreements = []
    for label in labels:
        key = label["review_id"]
        if (
            key in seen
            or key not in expected
            or label.get("origin") != "human"
            or not str(label.get("reviewer") or "").strip()
        ):
            raise ValueError("Require unique, matched human labels and reviewer IDs")
        seen.add(key)
        human = label["accept"]
        judge = expected[key]["judge"]
        if type(human) is not bool:
            raise ValueError("Require boolean human labels")
        if type(judge) is not bool:
            continue
        counts[human, judge] += 1
        if human != judge:
            disagreements.append(key)
    tp, tn, fp, fn = (counts[k] for k in [(True, True), (False, False), (False, True), (True, False)])
    n = sum(counts.values())
    observed = (tp + tn) / n if n else None
    chance = ((tp + fp) * (tp + fn) + (tn + fp) * (tn + fn)) / n**2 if n else None
    kappa = (observed - chance) / (1 - chance) if n and chance != 1 else None
    return {
        "total": len(rows),
        "labeled": len(seen),
        "compared": n,
        "agreement": observed,
        "kappa": kappa,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "disagreements": disagreements,
    }


def summarize(rows, labels=()):
    arms = {}
    for arm in "AB":
        group = [r for r in rows if r["variant"] == arm]
        times = sorted(r["ms"] for r in group)
        arms[arm] = {
            "outcomes": dict(Counter(r["outcome"] for r in group)),
            "slices": {
                s: dict(Counter(r["outcome"] for r in group if r["slice"] == s))
                for s in sorted({r["slice"] for r in group})
            },
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
            "judge": dict(Counter(str(r["judge"]) for r in group)),
            "joint_pass": sum(r["judge"] is True and r["outcome"] == "pass" for r in group),
            "review_queue": [
                r["review_id"] for r in group if r["judge"] is None or (r["outcome"] == "pass") != r["judge"]
            ],
        }
    stats = paired(rows)
    audit = calibration(rows, labels)
    reasons = []
    candidate = arms["B"]
    if stats["pairs"] < 100 or stats["verdict"] != "improved":
        reasons.append("insufficient_paired_evidence")
    if candidate["outcomes"].get("pass", 0) / stats["pairs"] < 0.95:
        reasons.append("quality")
    if candidate["outcomes"].get("false_answer") or candidate["outcomes"].get("model_error"):
        reasons.append("false_answer_or_outage")
    for category in ("pdf", "image", "video", "unknown"):
        outcomes = candidate["slices"].get(category, {})
        if sum(outcomes.values()) < 20 or outcomes.get("pass", 0) < 0.90 * sum(outcomes.values()):
            reasons.append("slice_" + category)
    if candidate["p95_ms"] > 10000:
        reasons.append("latency")
    if (
        audit["compared"] != len(rows)
        or audit["kappa"] is None
        or audit["kappa"] < 0.7
        or min(audit["tn"] + audit["fp"], audit["tp"] + audit["fn"]) < 20
    ):
        reasons.append("judge_uncalibrated")
    if candidate["joint_pass"] / stats["pairs"] < 0.95:
        reasons.append("judge_quality")
    return {
        "arms": arms,
        "comparison": stats,
        "audit": audit,
        "hold_reasons": reasons,
        "decision": "hold" if reasons else "eligible_for_review",
    }

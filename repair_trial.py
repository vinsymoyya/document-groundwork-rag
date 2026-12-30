"""Post-hoc diagnostic. Compare two validators on each identical, freshly generated reply."""

import json
import time
from pathlib import Path

from benchmark import digest, save
from fixtures import assets
from groundwork import Chunk, ProviderError, RagSession, configured, ingest
from groundwork.assurance import score
from groundwork.core import validate


def trial(folder):
    report = json.loads((folder / "run.json").read_text(encoding="utf8"))
    cases = Path(__file__).with_name("cases.json").read_text(encoding="utf8").encode()
    data = assets()
    model = configured()
    if (
        report["suite"] != digest(cases)
        or report["models"][0] != {"protocol": model.protocol, "model": model.model}
        or report["assets"] != {k: digest(v) for k, v in data.items()}
    ):
        raise ValueError("Changed inputs")
    chunks = [c for name, b in data.items() if name.endswith(".pdf") for c in ingest(name, b)]
    chunks.extend(Chunk(**c) for c in report["observations"])
    output = folder / "repair.json"
    if output.exists():
        raise FileExistsError(output)
    diagnostic = {"parent": report["run_id"], "post_hoc": True, "rows": []}
    for case in json.loads(cases):
        rag = RagSession(chunks, "B")
        sources = {f"S{i}": c for i, (c, _) in enumerate(rag.retrieve(case["question"]), 1)}
        raw = []

        def capture(messages):
            raw.append(model(messages))
            return raw[0]

        start = time.perf_counter()
        try:
            original = rag.ask(case["question"], capture)
            repaired = validate(raw[0], sources, "C") if raw else original
            row = {
                "id": case["id"],
                "B": score(case, original),
                "C": score(case, repaired),
                "result": repaired,
            }
        except ProviderError:
            row = {"id": case["id"], "B": "model_error", "C": "model_error"}
        row["ms"] = round((time.perf_counter() - start) * 1000)
        diagnostic["rows"].append(row)
        save(output, diagnostic)
        print(row["id"], row["B"], row["C"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    trial(parser.parse_args().folder)

"""Citation faithfulness: does the guideline passage a review comment cites actually support the comment?

    python -m eval.retrieval.sample_citations              # write the label file (never overwrites it)
    python -m eval.retrieval.sample_citations --summarize  # after the owner has labelled every pair

Sampling (owner, 2026-12-05): every review comment that cites a guideline passage in the llama3 eval reports
(19), plus a seeded random 11 from the qwen2.5:7b eval reports, in seeded random order. Compliance verdicts are
left out: each cites its own check's rule passage, which the prompt always includes.
The label file (eval/retrieval/faithfulness.yaml) does not say which model wrote a comment, so labels are blind;
the mapping is in eval/retrieval/faithfulness_sources.json. Counts are reported per model, never pooled.
The owner labels each pair supports / partly / does_not_support; Claude never edits the labels.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError

LABELS = ("supports", "partly", "does_not_support")
SEED = 20261205
NOTE = ("Label each pair: does the cited guideline passage support the review comment? supports / partly / "
        "does_not_support. Pairs are AI-sampled (seeded) from saved eval reports; labels are the owner's. "
        "The model that wrote each comment is hidden here (see faithfulness_sources.json).")
DEFAULTS = {
    "primary": Path("eval/results/2026-12-05T1311_llama3_reports"),
    "other": Path("eval/results/2026-12-05T1630_qwen2.5-7b_reports"),
    "chunks": Path("data/vector_store/arr/chunks.json"),
    "out": Path("eval/retrieval/faithfulness.yaml"),
    "sources": Path("eval/retrieval/faithfulness_sources.json"),
}


class Pair(BaseModel):
    id: str
    section: str
    comment_kind: str
    comment: str
    paper_quote: str
    cited_chunk: str
    citation: str
    passage: str
    label: Literal[LABELS] | None = None  # type: ignore[valid-type]
    owner_note: str = ""


class FaithfulnessFile(BaseModel):
    note: str
    labelled_by_owner: bool
    pairs: list[Pair]


def collect(report_dir: Path, chunk_text: dict[str, str]) -> list[dict]:
    pairs = []
    for f in sorted(Path(report_dir).glob("*.json")):
        report = json.loads(f.read_text(encoding="utf-8"))
        for s in report["sections"]:
            for c in s["comments"]:
                if not c.get("guideline_chunk_id"):
                    continue
                pairs.append({"model": report["model"], "report": f.as_posix(), "section": s["label"],
                              "comment_kind": c["kind"], "comment": c["text"], "paper_quote": c.get("paper_quote") or "",
                              "cited_chunk": c["guideline_chunk_id"], "citation": c.get("citation") or "",
                              "passage": chunk_text.get(c["guideline_chunk_id"], "")})
    return pairs


def sample_pairs(primary: list[dict], other: list[dict], n_other: int, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    chosen = list(primary) + rng.sample(other, min(n_other, len(other)))
    rng.shuffle(chosen)
    return [{"id": f"p{i:02d}", **p} for i, p in enumerate(chosen, start=1)]


def summarize(f: FaithfulnessFile, model_of: dict[str, str]) -> dict:
    if not f.labelled_by_owner:
        raise ValueError("the label file is not finished (labelled_by_owner: false)")
    missing = [p.id for p in f.pairs if p.label is None]
    if missing:
        raise ValueError(f"pairs without a label: {', '.join(missing)}")
    out: dict[str, dict] = {}
    for p in f.pairs:
        row = out.setdefault(model_of[p.id], {"n": 0, **{lab: 0 for lab in LABELS}})
        row["n"] += 1
        row[p.label] += 1
    return out


def _fail(msg: str, code: int) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _dump_yaml(data: dict) -> str:
    class _D(yaml.SafeDumper):
        pass
    _D.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s,
                                                             style="|" if "\n" in s else None))
    return yaml.dump(data, Dumper=_D, sort_keys=False, allow_unicode=True, width=110)


def _write(args) -> int:
    if args.out.exists():
        return _fail(f"{args.out} exists; it may hold the owner's labels, so it is never overwritten", 2)
    chunk_text = {c["chunk_id"]: c["text"] for c in json.loads(args.chunks.read_text(encoding="utf-8"))}
    pairs = sample_pairs(collect(args.primary, chunk_text), collect(args.other, chunk_text), args.n_other, args.seed)
    label_file = {"note": NOTE, "labelled_by_owner": False,
                  "pairs": [{k: p[k] for k in Pair.model_fields if k in p} | {"label": None, "owner_note": ""}
                            for p in pairs]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(_dump_yaml(label_file), encoding="utf-8")
    sources = {"seed": args.seed, "primary": args.primary.as_posix(), "other": args.other.as_posix(),
               "n_other": args.n_other, "chunks": args.chunks.as_posix(),
               "pairs": {p["id"]: {"model": p["model"], "report": p["report"]} for p in pairs}}
    args.sources.write_text(json.dumps(sources, indent=1), encoding="utf-8")
    print(f"wrote {len(pairs)} pairs to {args.out.as_posix()} (models in {args.sources.as_posix()})")
    return 0


def _summarize(args) -> int:
    try:
        f = FaithfulnessFile.model_validate(yaml.safe_load(args.out.read_text(encoding="utf-8")))
        sources = json.loads(args.sources.read_text(encoding="utf-8"))
        counts = summarize(f, {k: v["model"] for k, v in sources["pairs"].items()})
    except (ValidationError, ValueError, OSError) as e:
        return _fail(str(e), 2)
    started = dt.datetime.now()
    path = Path("eval/results") / f"faithfulness_{started:%Y-%m-%dT%H%M}.json"
    n = 1
    while path.exists():
        n += 1
        path = path.with_name(f"faithfulness_{started:%Y-%m-%dT%H%M}_{n}.json")
    path.write_text(json.dumps({"labels_file": args.out.as_posix(), "by_model": counts}, indent=1), encoding="utf-8")
    for model, row in counts.items():
        print(f"{model:12} n={row['n']}  " + "  ".join(f"{lab}={row[lab]}" for lab in LABELS))
    print(f"wrote {path.as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.retrieval.sample_citations")
    for name, default in DEFAULTS.items():
        ap.add_argument(f"--{name}", type=Path, default=default)
    ap.add_argument("--n-other", type=int, default=11)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args(argv)
    return _summarize(args) if args.summarize else _write(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a candidate GSM8K evaluation pool with traceable exclusions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random
import re

from third_eye.data.benchmarks import canonical_prompt
from third_eye.data.schema import Example
from third_eye.io import digest, file_digest, publish_jsonl_batch, write_json


REPO = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
TRAIN_SHA256 = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"
NEAR_DUPLICATE_THRESHOLD = 0.85
TOTAL_SIZES = (2500, 3500, 4500)


def bound_examples(manifest, role):
    record = json.loads(manifest.read_text(encoding="utf-8"))["splits"][role]
    source = manifest.parent / record["path"]
    if file_digest(source) != record["sha256"]:
        raise ValueError(f"Split checksum mismatch for {manifest}/{role}")
    rows = [
        Example(**json.loads(line))
        for line in source.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(rows) != record["count"] or any(row.split != role for row in rows):
        raise ValueError(f"Unexpected contents for {manifest}/{role}")
    return rows, record["sha256"]


def read_source(path):
    import pyarrow.parquet as pq

    if file_digest(path) != TRAIN_SHA256:
        raise ValueError("Expected the pinned official GSM8K Train Parquet")
    raw = pq.read_table(path, columns=["question", "answer"]).to_pylist()
    if len(raw) != 7473:
        raise ValueError("Unexpected GSM8K training split size")
    return [
        Example(
            f"gsm8k:train:{index}",
            row["question"] + "\nSolve step by step. End with #### followed by the numeric answer.",
            row["answer"], "target_test", "math",
            metadata={
                "benchmark": "gsm8k", "source_repository": REPO, "source_revision": REVISION,
                "source_split": "train", "source_prompt": row["question"],
            },
        )
        for index, row in enumerate(raw)
    ]


def collect_exclusions(source, selections, final):
    blocked = defaultdict(set)
    index = {example.id: example for example in source}
    input_hashes = {}
    official, checksum = bound_examples(final, "target_test")
    input_hashes[f"{final}/target_test"] = checksum
    if len(official) != 1319:
        raise ValueError("Expected the full official GSM8K test set")
    for example in official:
        blocked[canonical_prompt(example)].add("official_gsm8k_test")

    # A1 fixed the complete reservation before any shingle-overlap exclusions.
    prefix = list(source)
    random.Random(42).shuffle(prefix)
    for example in prefix[:1088]:
        blocked[canonical_prompt(example)].add("historical_seed42_reservation")

    for manifest in selections:
        for role in ("train", "target_dev"):
            rows, checksum = bound_examples(manifest, role)
            input_hashes[f"{manifest}/{role}"] = checksum
            for example in rows:
                if (example.id not in index
                        or canonical_prompt(example) != canonical_prompt(index[example.id])):
                    raise ValueError(f"Archived example differs from the pinned source: {example.id}")
                blocked[canonical_prompt(example)].add(f"{manifest.parent.name}/{role}")
    return blocked, official, input_hashes


def shingle(text):
    tokens = re.findall(r"\w+", text)
    return {tuple(tokens[i:i + 5]) for i in range(len(tokens) - 4)}


def screen_candidates(source, blocked):
    postings, by_id, seen = defaultdict(set), [], set(blocked)

    def add(grams):
        record_id = len(by_id)
        by_id.append(grams)
        for gram in grams:
            postings[gram].add(record_id)

    for text in sorted(blocked):
        add(shingle(text))

    ordered = sorted(source, key=lambda row: digest(["e1-confirmation-pool", 20261227, row.id]))
    selected, exclusions = [], Counter()
    for row in ordered:
        text = canonical_prompt(row)
        if text in seen:
            exclusions["used_or_exact_duplicate"] += 1
            continue
        grams = shingle(text)
        neighbors = set().union(*(postings.get(gram, set()) for gram in grams))
        if any(len(grams & by_id[i]) / len(grams | by_id[i]) >= NEAR_DUPLICATE_THRESHOLD
               for i in neighbors):
            exclusions["near_duplicate"] += 1
            continue
        seen.add(text)
        add(grams)
        selected.append(row)
    return selected, dict(exclusions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--selection", type=Path, action="append", required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = read_source(args.source)
    blocked, official, hashes = collect_exclusions(source, args.selection, args.final)
    candidates, exclusions = screen_candidates(source, blocked)
    args.output.mkdir(parents=True, exist_ok=False)
    pool = args.output / "gsm8k_supplement_candidates.jsonl"
    publish_jsonl_batch(pool, [asdict(row) for row in candidates])
    write_json(args.output / "pool_audit.json", {
        "status": "candidate_pool_pending_complete_historical_provenance",
        "source": {"repo": REPO, "revision": REVISION, "sha256": TRAIN_SHA256, "items": len(source)},
        "inputs_sha256": hashes,
        "excluded_unique_prompts_by_scope": dict(Counter(tag for tags in blocked.values() for tag in tags)),
        "excluded_train_rows": exclusions, "available_supplementary_items": len(candidates),
        "official_items": len(official), "candidate_pool_sha256": file_digest(pool),
        "near_duplicate_shingle_jaccard": NEAR_DUPLICATE_THRESHOLD,
        "order": "Deterministic hash order independent of model outcomes",
        "nested_designs": {str(total): {"supplement_items": total - len(official),
                                        "feasible_in_candidate_pool": len(candidates) >= total - len(official)}
                           for total in TOTAL_SIZES},
    })


if __name__ == "__main__":
    main()

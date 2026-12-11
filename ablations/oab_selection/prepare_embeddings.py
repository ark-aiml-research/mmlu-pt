"""Prepare the Law snapshot and its OAB embeddings for the CPU analysis."""

import argparse
import hashlib
import json
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk

from mmlu_pt.pipelines import semantic

ROOT = Path(__file__).resolve().parents[2]
LAW = ROOT / "output/fewshot-work/main/datasets/undergraduate/law"
OUTPUT = ROOT / "output/oab-selection/embeddings"
DEDUP_INPUTS = ROOT / "output/05 - deduplicated"
TEST_FIELDS = ["id", "exam", "subject", "exam_edition", "exam_url", "question", "choices"]


def load_law(path: Path) -> tuple[list[dict], list[str]]:
    law = load_from_disk(str(path))
    if not isinstance(law, DatasetDict) or set(law) != {"test", "dev"}:
        raise ValueError("Expected a Law dataset with test and dev splits.")
    for split in law.values():
        if set(split["academic_level"]) != {"undergraduate"} or set(split["macro_area"]) != {"Law"}:
            raise ValueError("Expected undergraduate Law in each split.")
    test = law["test"].select_columns(TEST_FIELDS).to_list()
    test_ids = [row["id"] for row in test]
    dev_ids = list(law["dev"]["id"])
    ids = test_ids + dev_ids
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Law IDs must be unique across test and dev.")
    oab = [row for row in test if row["exam"] == "OAB"]
    if (len(test), len(oab), len(dev_ids)) != (10_475, 8_692, 5):
        raise ValueError("Law counts differ from the reference snapshot. Verify the input directory.")
    return test, dev_ids


def from_cache(texts: list[str], cache: Path, inputs: Path) -> tuple[np.ndarray, dict]:
    info = json.loads((cache / "info.json").read_text(encoding="utf-8"))
    identity = info["identity"]
    records, sources = semantic.read_records(inputs)
    ordered_texts = [row["text"] for row in records]
    text_checksum = hashlib.sha256(semantic.canonical_json(ordered_texts).encode("utf-8")).hexdigest()
    if (identity["parameters"] != semantic.PARAMETERS
            or identity["inputs"] != sources
            or identity["ids"] != [row["id"] for row in records]
            or identity["text_sha256"] != text_checksum):
        raise ValueError("The cache configuration or ordered texts differ from the deduplication inputs.")

    path = cache / "embeddings.npy"
    if semantic.file_sha256(path) != info["sha256"]:
        raise ValueError(f"Embedding checksum mismatch: {path}")
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    semantic.validate_embeddings(vectors, len(records))

    by_text = {text: position for position, text in enumerate(ordered_texts)}
    missing = sum(text not in by_text for text in texts)
    if missing:
        raise ValueError(f"{missing} OAB texts have no exact match in the cache.")
    positions = [by_text[text] for text in texts]
    return vectors[positions], {
        "mode": "cache",
        "device": info["gpu"],
        "cache_sha256": info["sha256"],
        "cache_sources": sources,
        "versions": identity["versions"],
        "truncated_items": sum(info["tokens"][position] > semantic.MAX_LENGTH for position in positions),
    }


def write_bundle(output: Path, law_path: Path, test: list[dict], dev_ids: list[str],
                 oab_ids: list[str], vectors: np.ndarray, provenance: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        # The source split is read in order. The embedding matrix has its own ID index.
        Dataset.from_list(test).to_parquet(str(stage / "law_test.parquet"))
        (stage / "embedding_ids.txt").write_text("\n".join(oab_ids) + "\n", encoding="utf-8")
        np.save(stage / "embeddings.npy", vectors, allow_pickle=False)
        manifest = {
            "law_source": str(law_path.resolve()),
            "test_rows": len(test),
            "oab_rows": len(oab_ids),
            "dev_ids": dev_ids,
            "encoder": semantic.MODEL_ID,
            "revision": semantic.MODEL_REVISION,
            "serialization": semantic.PARAMETERS["serialization"],
            "embeddings": provenance,
            "python": platform.python_version(),
            "datasets": version("datasets"),
            "checksums": {path.name: semantic.file_sha256(path) for path in sorted(stage.iterdir())},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", type=Path, default=LAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cache", type=Path, help="Directory containing the deduplication embeddings and info.json")
    mode.add_argument("--gpu", action="store_true", help="Run the Octen encoder on CUDA")
    parser.add_argument("--dedup-inputs", type=Path, default=DEDUP_INPUTS,
                        help="Original JSONL directory for the specified cache")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"The output directory must be new: {args.output}")

    test, dev_ids = load_law(args.law)
    oab = sorted((row for row in test if row["exam"] == "OAB"), key=lambda row: row["id"])
    texts = [semantic.serialize_semantic_text(row["question"], row["choices"]) for row in oab]
    if args.gpu:
        vectors, info = semantic.compute_embeddings(texts)
        provenance = {
            "mode": "gpu",
            "device": info["gpu"],
            "seconds": info["seconds"],
            "peak_gpu_gib": info["peak_gpu_gib"],
            "versions": {name: version(name) for name in ("numpy", "torch", "transformers", "sentence-transformers")},
            "truncated_items": sum(length > semantic.MAX_LENGTH for length in info["tokens"]),
        }
    else:
        vectors, provenance = from_cache(texts, args.cache, args.dedup_inputs)
    semantic.validate_embeddings(vectors, len(oab))
    write_bundle(args.output, args.law, test, dev_ids, [row["id"] for row in oab], vectors, provenance)
    print(f"Wrote {len(oab)} OAB embeddings and {len(test)} Law test records to {args.output}")


if __name__ == "__main__":
    main()

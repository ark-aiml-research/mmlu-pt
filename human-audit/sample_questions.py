"""Sorteia questões para auditoria a partir do test com a OAB balanceada."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from datasets import load_from_disk

AUDIT_DIR = Path(__file__).resolve().parent
ROOT = AUDIT_DIR.parent
DATASET_DIR = ROOT / "output/fewshot-work/main/datasets"
LAW_SELECTION = ROOT / "output/oab-selection/analysis/selected_ids.txt"
OUTPUT = AUDIT_DIR / "selected_questions.jsonl"
DEFAULT_SEED = 42
LEVELS = ("high_school", "undergraduate")


def balanced_law_rows(rows: list[dict]) -> list[dict]:
    selected = LAW_SELECTION.read_text(encoding="utf-8").splitlines()
    selected_ids = set(selected)
    if not selected_ids or "" in selected_ids or len(selected_ids) != len(selected):
        raise ValueError(f"Lista de IDs vazia, com linhas em branco ou duplicatas: {LAW_SELECTION}")
    missing_ids = selected_ids - {row["id"] for row in rows}
    if missing_ids:
        raise ValueError(f"{len(missing_ids)} IDs do balanceamento fora do test de Direito.")
    if any(row["exam"] != "OAB" and row["id"] not in selected_ids for row in rows):
        raise ValueError("O balanceamento exclui questões de Direito de outros exames.")
    return [row for row in rows if row["id"] in selected_ids]


def load_exam_groups() -> dict[str, list[dict]]:
    groups = defaultdict(list)
    seen_ids = set()
    for level in LEVELS:
        level_dir = DATASET_DIR / level
        configs = sorted(level_dir.glob("*/dataset_dict.json"))
        if not configs:
            raise ValueError(f"Nenhuma configuração encontrada em {level_dir}")
        if level == "undergraduate" and level_dir / "law/dataset_dict.json" not in configs:
            raise ValueError(f"Configuração de Direito ausente em {level_dir}")
        for config in configs:
            rows = load_from_disk(str(config.parent / "test")).to_list()
            if config.parent == DATASET_DIR / "undergraduate/law":
                rows = balanced_law_rows(rows)
            for row in rows:
                question_id = row["id"]
                if question_id in seen_ids:
                    raise ValueError(f"ID duplicado no test: {question_id}")
                seen_ids.add(question_id)
                groups[row["exam"]].append(row)
    return groups


def sample_size(population: int) -> int:
    if population <= 1_000:
        return 30
    if population <= 2_000:
        return 40
    return 60


def sample_questions(groups: dict[str, list[dict]], seed: int) -> dict[str, list[dict]]:
    rng = Random(seed)
    sampled = {}
    for exam, rows in sorted(groups.items()):
        quota = sample_size(len(rows))
        if len(rows) < quota:
            raise ValueError(f"{exam} tem {len(rows)} questões para uma cota de {quota}.")
        ordered = sorted(rows, key=lambda row: row["id"])
        sampled[exam] = rng.sample(ordered, quota)
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed do sorteio (padrão: 42).")
    args = parser.parse_args()

    groups = load_exam_groups()
    sampled = sample_questions(groups, args.seed)
    with TemporaryDirectory(dir=OUTPUT.parent) as directory:
        staged = Path(directory) / OUTPUT.name
        with staged.open("w", encoding="utf-8", newline="\n") as output:
            for rows in sampled.values():
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        staged.replace(OUTPUT)

    print(f"Seed {args.seed} | exame | base | amostra")
    for exam, rows in sampled.items():
        print(f"{exam:24} {len(groups[exam]):6} {len(rows):7}")
    print(f"{'TOTAL':24} {sum(map(len, groups.values())):6} {sum(map(len, sampled.values())):7}")
    print(OUTPUT)


if __name__ == "__main__":
    main()

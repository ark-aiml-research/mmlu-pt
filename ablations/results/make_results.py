"""Numbers, tables and figures of the Portuguese-MMLU paper body and its result appendices.

Reads the published splits, the Hard build audit, the pipeline stage outputs and the recorded
per-question predictions of the evaluation runs; no inference is run. Prints every number quoted in
manuscript/paper.tex, writes the LaTeX tabulars to tables/, the aggregates to aggregates/ and the
figures to figures/. Any inconsistency between the artifacts raises ValueError.
Run with .venv/bin/python from the repo root.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from datasets import disable_progress_bars
from matplotlib.colors import PowerNorm, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Wedge

from mmlu_pt.hard import LEVELS, PANEL, load_sources
from mmlu_pt.hard_reporting import macro_bootstrap
from mmlu_pt.scoring import MISCELLANEOUS, macro_group, macro_mean

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = Path("/raid/aluno_paulosantana/repositories/light-benchmark/output")
SOURCE_DIR = REPO_ROOT / "output" / "fewshot-work" / "main" / "datasets"
HARD_AUDIT = REPO_ROOT / "output" / "hard-direct-v2" / "audit.jsonl"

RUNS = {"direct": "exp-mmlu-pt-direct", "cot": "exp-mmlu-pt-cot",
        "reasoning": "exp-mmlu-pt-reasoning-on", "base": "exp-mmlu-pt-direct-base"}
# Native reasoning and base models use the direct-answer prompt.
REGIMES = {"direct": "direct", "cot": "cot", "reasoning": "direct", "base": "direct"}
SHOTS = (0, 5)
# Pipeline stage outputs and the number of questions each must contain.
STAGES = (("01 - original", 42_237), ("03 - pre-word-filter", 41_987), ("04 - filtered", 41_653),
          ("05 - deduplicated", 39_042), ("06 - semantic-deduplicated", 37_887), ("06 - revised", 37_873))
SPLITS = {"high_school": (30, 8_704, 4_584), "undergraduate": (45, 29_094, 10_684)}

DETAIL_NAME = re.compile(r"details_mmlu-pt-(high-school|undergraduate)-(direct|cot):([^|]+)\|(0|5)_.*\.parquet$")
METRIC_COLUMN = re.compile(r"mmlu-pt-(high-school|undergraduate)-(direct|cot):([^|]+)\|(0|5)\|extractive_match")
DETAIL_COLUMNS = ["doc.specific.id", "doc.gold_index", "metric.extractive_match", "model_response.text"]
UNSET = 255
# A response follows the requested format when it has the answer line or is a bare letter
# (the definition of the Hard appendix).
ANSWER_LINE = re.compile(r"resposta\W{0,6}\(?[A-E]\b", re.IGNORECASE)
BARE_LETTER = re.compile(r"\W*\(?[A-E]\)?\W*")
NEW_QUESTION = re.compile(r"quest[aã]o\s*\d*\s*:", re.IGNORECASE)
YEAR = re.compile(r"(?<!\d)(19[89]\d|20[0-2]\d)(?!\d)")
EDITION = re.compile(r"(\d+)º")


class Model(NamedTuple):
    id: str
    family: str
    label: str  # row label inside its family block
    name: str  # name used in the text
    total: float | None  # parameters in billions; Gemma E-models: effective size
    active: float | None


MODELS = (
    Model("gemini-3.8-flash", "Proprietary", "Gemini 3.8 Flash", "Gemini 3.8 Flash", None, None),
    Model("gemini-2.5-flash", "Proprietary", "Gemini 2.5 Flash", "Gemini 2.5 Flash", None, None),
    Model("google/gemma-4-31B-it", "Gemma 4", "31B", "Gemma 4 31B", 31, 31),
    Model("google/gemma-4-26B-A4B-it", "Gemma 4", "26B-A4B", "Gemma 4 26B-A4B", 26, 4),
    Model("google/gemma-4-12B-it", "Gemma 4", "12B", "Gemma 4 12B", 12, 12),
    Model("google/gemma-4-E4B-it", "Gemma 4", "E4B", "Gemma 4 E4B", 4, 4),
    Model("google/gemma-4-E2B-it", "Gemma 4", "E2B", "Gemma 4 E2B", 2, 2),
    Model("Qwen/Qwen3.5-35B-A3B", "Qwen3.5", "35B-A3B", "Qwen3.5 35B-A3B", 35, 3),
    Model("Qwen/Qwen3.5-27B", "Qwen3.5", "27B", "Qwen3.5 27B", 27, 27),
    Model("Qwen/Qwen3.5-9B", "Qwen3.5", "9B", "Qwen3.5 9B", 9, 9),
    Model("Qwen/Qwen3.5-4B", "Qwen3.5", "4B", "Qwen3.5 4B", 4, 4),
    Model("Qwen/Qwen3.5-2B", "Qwen3.5", "2B", "Qwen3.5 2B", 2, 2),
    Model("Qwen/Qwen3.5-0.8B", "Qwen3.5", "0.8B", "Qwen3.5 0.8B", 0.8, 0.8),
    Model("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "Nemotron 3 Nano", "30B-A3B", "Nemotron 3 Nano 30B-A3B", 30, 3),
    Model("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "Nemotron 3 Nano", "4B", "Nemotron 3 Nano 4B", 4, 4),
    Model("meta-llama/Llama-3.1-8B-Instruct", "Llama 3", "3.1 8B", "Llama 3.1 8B", 8, 8),
    Model("meta-llama/Llama-3.2-3B-Instruct", "Llama 3", "3.2 3B", "Llama 3.2 3B", 3, 3),
    Model("meta-llama/Llama-3.2-1B-Instruct", "Llama 3", "3.2 1B", "Llama 3.2 1B", 1, 1),
    Model("Polygl0t/Tucano2-qwen-3.7B-Instruct", "Tucano2", "3.7B", "Tucano2 3.7B", 3.7, 3.7),
    Model("Polygl0t/Tucano2-qwen-1.5B-Instruct", "Tucano2", "1.5B", "Tucano2 1.5B", 1.5, 1.5),
    Model("Polygl0t/Tucano2-qwen-0.5B-Instruct", "Tucano2", "0.5B", "Tucano2 0.5B", 0.5, 0.5),
)
BY_ID = {model.id: model for model in MODELS}
OPEN = tuple(model.id for model in MODELS if model.family != "Proprietary")
FAMILIES = ("Gemma 4", "Qwen3.5", "Nemotron 3 Nano", "Llama 3", "Tucano2")
REASONING = ("gemini-3.8-flash", "google/gemma-4-31B-it", "Qwen/Qwen3.5-27B",
             "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
# Base checkpoint, its instruction-tuned counterpart and the name used in the text.
BASE_MODELS = (("google/gemma-4-31B", "google/gemma-4-31B-it", "Gemma 4 31B"),
               ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                "Nemotron 3 Nano 30B-A3B"),
               ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", "Llama 3.1 8B"),
               ("Polygl0t/Tucano2-qwen-3.7B-Base", "Polygl0t/Tucano2-qwen-3.7B-Instruct", "Tucano2 3.7B"))

# Display order of the groups, shared by both levels.
GROUP_ORDER = ("languages_literature_arts_and_communication", "mathematics_statistics_and_logic",
               "natural_earth_agricultural_and_veterinary_sciences", "humanities",
               "computing_engineering_architecture_and_design", "health_sciences",
               "economics_business_and_accounting", "law", "social_and_applied_social_sciences", MISCELLANEOUS)
GROUP_LABELS = {
    "languages_literature_arts_and_communication": "Languages",
    "mathematics_statistics_and_logic": "Mathematics",
    "natural_earth_agricultural_and_veterinary_sciences": "Natural Sci.",
    "humanities": "Humanities",
    "computing_engineering_architecture_and_design": "Computing",
    "health_sciences": "Health",
    "economics_business_and_accounting": "Economics",
    "law": "Law",
    "social_and_applied_social_sciences": "Social Sci.",
    MISCELLANEOUS: "Misc.",
}
# Abbreviations for the wide appendix tables.
TABLE_LABELS = {
    "languages_literature_arts_and_communication": "Lang.",
    "mathematics_statistics_and_logic": "Math.",
    "natural_earth_agricultural_and_veterinary_sciences": "Nat.",
    "humanities": "Hum.",
    "computing_engineering_architecture_and_design": "Comp.",
    "health_sciences": "Health",
    "economics_business_and_accounting": "Econ.",
    "law": "Law",
    "social_and_applied_social_sciences": "Soc.",
}
AREA_NAMES = {
    "languages_literature_arts_and_communication": "Languages, Literature, Arts, Communication",
    "mathematics_statistics_and_logic": "Mathematics, Statistics, Logic",
    "natural_earth_agricultural_and_veterinary_sciences": "Natural, Earth, Agric., Vet. Sciences",
    "humanities": "Humanities",
    "computing_engineering_architecture_and_design": "Computing, Engineering, Arch., Design",
    "health_sciences": "Health Sciences",
    "economics_business_and_accounting": "Economics, Business, Accounting",
    "law": "Law",
    "social_and_applied_social_sciences": "Social and Applied Social Sciences",
}
EXAMS = {
    "ENEM": ("ENEM", "National admission exam"),
    "FUVEST": ("FUVEST", "University admission (USP)"),
    "OBI": ("OBI", "Informatics olympiad"),
    "AFA": ("AFA", "Air Force Academy admission"),
    "IME": ("IME", "Military engineering admission"),
    "BLUEX": ("BLUEX", "University admission (USP, UNICAMP)"),
    "COMVEST": ("COMVEST", "University admission (UNICAMP)"),
    "OAB": ("OAB", "Bar exam"),
    "ENADE": ("ENADE", "Undergraduate assessment"),
    "BNDES": ("BNDES", "Public service (development bank)"),
    "RESIDENCIA_USP_UNICAMP": ("USP Residency", "Medical residency"),
    "POSCOMP": ("POSCOMP", "Computing graduate admission"),
    "REVALIDA": ("REVALIDA", "Foreign medical degree revalidation"),
    "BACEN": ("BACEN", "Public service (central bank)"),
    "CFCES": ("CFCES", "Auditor qualification (accounting)"),
    "CNU": ("CNU", "Public service (federal)"),
    "ENAM": ("ENAM", "Judiciary qualification"),
}
LEVEL_LABELS = {"high_school": "High school", "undergraduate": "Undergraduate"}

# ACL page geometry: 7.7 cm columns, 16 cm text width. Style of the appendix figures.
COLUMN_WIDTH = 7.7 / 2.54
TEXT_WIDTH = 16.0 / 2.54
BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e1e0d9"
LIGHT = "#b5b4ad"
FAMILY_COLORS = {"Gemma 4": BLUE, "Qwen3.5": ORANGE, "Nemotron 3 Nano": "#3a9e5c",
                 "Llama 3": "#8e5bb5", "Tucano2": "#b8901a"}
# Macro-area colors of the composition figure (Tableau 10).
AREA_COLORS = {
    "languages_literature_arts_and_communication": "#4e79a7",
    "mathematics_statistics_and_logic": "#f28e2b",
    "natural_earth_agricultural_and_veterinary_sciences": "#59a14f",
    "humanities": "#edc948",
    "computing_engineering_architecture_and_design": "#b07aa1",
    "health_sciences": "#e15759",
    "economics_business_and_accounting": "#76b7b2",
    "law": "#9c755f",
    "social_and_applied_social_sciences": "#ff9da7",
}
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def thousands(value: int) -> str:
    return f"{value:,}"


# -----------------------------------------------------------------------------
# Loading and verification


def count_stage(name: str) -> int:
    directory = REPO_ROOT / "output" / name
    files = [directory / "data.jsonl"] if (directory / "data.jsonl").exists() else sorted(directory.glob("*.jsonl"))
    return sum(sum(1 for _ in path.open(encoding="utf-8")) for path in files)


def check_stages() -> dict:
    counts = {name: count_stage(name) for name, _ in STAGES}
    for name, expected in STAGES:
        if counts[name] != expected:
            raise ValueError(f"{name}: {counts[name]} questions, expected {expected}")
    return counts


def load_benchmark() -> tuple[dict, list[dict], dict]:
    configs, rows, index = load_sources(SOURCE_DIR)
    for level, (dev, test, _) in SPLITS.items():
        dev_rows = sum(len(dataset["dev"]) for (config_level, _), (dataset, _) in configs.items()
                       if config_level == level)
        test_rows = sum(row["academic_level"] == level for row in rows)
        if (dev_rows, test_rows) != (dev, test):
            raise ValueError(f"{level}: dev {dev_rows} and test {test_rows} differ from the published splits")
    return configs, rows, index


def load_hard(rows: list[dict], index: dict) -> np.ndarray:
    selected = np.zeros(len(rows), dtype=bool)
    seen = 0
    with HARD_AUDIT.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            selected[index[record["academic_level"], record["id"]]] = record["selected"]
            seen += 1
    if seen != len(rows):
        raise ValueError("The Hard audit must list every test question once.")
    for level, (_, _, hard) in SPLITS.items():
        if selected[[row["academic_level"] == level for row in rows]].sum() != hard:
            raise ValueError(f"Hard {level} differs from the published subset")
    return selected


def load_run(run: str, rows: list[dict], index: dict) -> dict:
    """Per model: correct, missing answer line and continuation after the answer, per question and shot."""
    details = EVALUATION_DIR / RUNS[run] / "details"
    results = {}
    for path in sorted(details.rglob("*.parquet")):
        match = DETAIL_NAME.fullmatch(path.name)
        if not match or match.group(2) != REGIMES[run]:
            raise ValueError(f"Unexpected detail file: {path}")
        level, area = match.group(1).replace("-", "_"), match.group(3)
        column = SHOTS.index(int(match.group(4)))
        model = str(path.parent.parent.relative_to(details))
        if model not in results:
            print(f"Reading {run}: {model}", flush=True)
            results[model] = {name: np.full((len(rows), len(SHOTS)), UNSET, dtype=np.uint8)
                              for name in ("correct", "missing", "continues")}
        arrays = results[model]
        for record in pq.read_table(path, columns=DETAIL_COLUMNS).to_pylist():
            position = index.get((level, record["id"]))
            if position is None or rows[position]["config"] != area or record["gold_index"] != rows[position]["answer"]:
                raise ValueError(f"Prediction differs from the published test set in {path}: {record['id']}")
            if arrays["correct"][position, column] != UNSET:
                raise ValueError(f"Duplicate prediction in {path}: {record['id']}")
            if record["extractive_match"] not in (0, 1):
                raise ValueError(f"Non-binary score in {path}: {record['id']}")
            text = record["text"][0] if record["text"] else ""
            answer = ANSWER_LINE.search(text)
            arrays["correct"][position, column] = record["extractive_match"]
            arrays["missing"][position, column] = not (answer or BARE_LETTER.fullmatch(text))
            arrays["continues"][position, column] = bool(answer and NEW_QUESTION.search(text, answer.end()))
    for model, arrays in results.items():
        if (arrays["correct"] == UNSET).any():
            raise ValueError(f"Missing predictions for {model} in {run}")
    return results


def check_lighteval(run: str, results: dict, rows: list[dict]) -> None:
    """Per-configuration accuracies and LightEval's averages must match the recorded metrics."""
    metrics = pd.read_csv(EVALUATION_DIR / RUNS[run] / "metrics.csv").set_index("model_name")
    if set(metrics.index) != set(results):
        raise ValueError(f"metrics.csv and details list different models in {run}")
    levels = np.array([row["academic_level"] for row in rows])
    configs = np.array([row["config"] for row in rows])
    checked = 0
    for model, arrays in results.items():
        for column in metrics.columns:
            match = METRIC_COLUMN.fullmatch(column)
            if not match:
                continue
            level, area = match.group(1).replace("-", "_"), match.group(3)
            values = arrays["correct"][:, SHOTS.index(int(match.group(4)))]
            if area == "_average":
                expected = np.mean([values[(levels == level) & (configs == config)].mean()
                                    for config in np.unique(configs[levels == level])])
            else:
                expected = values[(levels == level) & (configs == area)].mean()
            if not np.isclose(metrics.loc[model, column], expected, rtol=0, atol=1e-9):
                raise ValueError(f"{run}/{model}/{column}: {metrics.loc[model, column]} != {expected}")
            checked += 1
    print(f"{run}: {checked} LightEval metrics reproduced from the details", flush=True)


def print_short_prompts() -> None:
    """Five-shot prompts that lost demonstrations to the 4,096-token context of Tucano2."""
    print("== Five-shot prompts with fewer than five demonstrations (one user and one assistant turn each)")
    for run in ("direct", "cot"):
        for model in MODELS:
            if model.family != "Tucano2":
                continue
            files = sorted((EVALUATION_DIR / RUNS[run] / "details" / model.id).rglob("*|5_*.parquet"))
            turns = [len(row["input"] or []) for path in files
                     for row in pq.read_table(path, columns=["model_response.input"]).to_pylist()]
            print(f"  {run} {model.name}: {sum(count < 11 for count in turns)} of {len(turns)}")
    print()


# -----------------------------------------------------------------------------
# Metrics


class Benchmark(NamedTuple):
    rows: list[dict]
    levels: np.ndarray
    groups: np.ndarray
    configs: np.ndarray
    exams: np.ndarray
    hard: np.ndarray

    def mask(self, level: str, hard: bool = False) -> np.ndarray:
        return (self.levels == level) & (self.hard if hard else True)

    def macro(self, values: np.ndarray, level: str, hard: bool = False) -> float:
        mask = self.mask(level, hard)
        return macro_mean(values[mask], self.groups[mask])

    def macro_interval(self, values: np.ndarray, level: str) -> tuple[float, float]:
        mask = self.mask(level)
        return macro_bootstrap([values[mask & (self.groups == group)] for group in np.unique(self.groups[mask])])

    def chance(self, level: str, hard: bool = False, micro: bool = False) -> float:
        guess = np.array([1 / len(row["choices"]) for row in self.rows])
        return guess[self.mask(level, hard)].mean() if micro else self.macro(guess, level, hard)


def build_benchmark(rows: list[dict], hard: np.ndarray) -> Benchmark:
    levels = np.array([row["academic_level"] for row in rows])
    configs = np.array([row["config"] for row in rows])
    groups = np.array([macro_group(row["academic_level"], row["config"]) for row in rows])
    exams = np.array([row["exam"] for row in rows])
    return Benchmark(rows, levels, groups, configs, exams, hard)


def build_scores(bench: Benchmark, runs: dict) -> pd.DataFrame:
    """Macro and micro accuracy of every run, model, level and shot, on the test set and on Hard."""
    records = []
    for run, results in runs.items():
        for model, arrays in results.items():
            for level in LEVELS:
                for column, shots in enumerate(SHOTS):
                    values = arrays["correct"][:, column]
                    low, high = bench.macro_interval(values, level)
                    mask = bench.mask(level)
                    records.append({
                        "run": run, "model": model, "level": level, "shots": shots,
                        "macro": bench.macro(values, level), "ci_low": low, "ci_high": high,
                        "micro": values[mask].mean(),
                        "hard_macro": bench.macro(values, level, hard=True),
                        "hard_micro": values[bench.mask(level, hard=True)].mean(),
                        "missing": arrays["missing"][mask, column].mean(),
                        "continues": arrays["continues"][mask, column].mean()})
    return pd.DataFrame(records)


def build_groups(bench: Benchmark, runs: dict) -> pd.DataFrame:
    """Accuracy per configuration and per macro group (Miscellaneous included)."""
    records = []
    for run, results in runs.items():
        for model, arrays in results.items():
            for level in LEVELS:
                mask = bench.mask(level)
                units = {config: bench.configs == config for config in np.unique(bench.configs[mask])}
                units[MISCELLANEOUS] = bench.groups == MISCELLANEOUS
                for unit, unit_mask in units.items():
                    selected = mask & unit_mask
                    if not selected.any():
                        continue
                    for column, shots in enumerate(SHOTS):
                        records.append({"run": run, "model": model, "level": level, "group": unit, "shots": shots,
                                        "n": int(selected.sum()),
                                        "accuracy": arrays["correct"][selected, column].mean(),
                                        "missing": arrays["missing"][selected, column].mean()})
    return pd.DataFrame(records)


def build_exams(bench: Benchmark, runs: dict) -> pd.DataFrame:
    records = []
    for run, results in runs.items():
        for model, arrays in results.items():
            for exam in np.unique(bench.exams):
                selected = bench.exams == exam
                for column, shots in enumerate(SHOTS):
                    records.append({"run": run, "model": model, "exam": exam, "shots": shots,
                                    "n": int(selected.sum()), "accuracy": arrays["correct"][selected, column].mean()})
    return pd.DataFrame(records)


# -----------------------------------------------------------------------------
# Benchmark description


def exam_table(bench: Benchmark) -> pd.DataFrame:
    records = []
    for exam in EXAMS:
        rows = [row for row in bench.rows if row["exam"] == exam]
        years = sorted({int(year) for row in rows for year in YEAR.findall(row["exam_edition"] or "")})
        editions = sorted({int(number) for row in rows for number in EDITION.findall(row["exam_edition"] or "")})
        period = f"{years[0]}--{years[-1]}" if years else f"Ed.\\ {editions[0]}--{editions[-1]}"
        if years and years[0] == years[-1]:
            period = str(years[0])
        options = Counter(len(row["choices"]) for row in rows)
        frequent = sorted(count for count, n in options.items() if n / len(rows) >= 0.01)
        subjects = Counter(row["subject"] for row in rows)
        subject, top = subjects.most_common(1)[0]
        records.append({"exam": exam, "level": rows[0]["academic_level"], "period": period,
                        "with_year": sum(bool(YEAR.search(row["exam_edition"] or "")) for row in rows),
                        "questions": len(rows), "options": "/".join(map(str, frequent)),
                        "words": float(np.median([len(row["question"].split()) for row in rows])),
                        "areas": len({row["macro_area"] for row in rows}),
                        "top_subject": subject, "top_share": top / len(rows)})
    table = pd.DataFrame(records)
    table["level_order"] = table.level.map({level: i for i, level in enumerate(LEVELS)})
    return table.sort_values(["level_order", "questions"], ascending=[True, False]).drop(columns="level_order")


def print_benchmark(bench: Benchmark, configs: dict, stages: dict, exams: pd.DataFrame) -> None:
    print("== Construction funnel")
    for name, count in stages.items():
        print(f"  {name}: {count:,}")
    print("  revision removals from the deduplicated corpus:",
          sum(1 for _ in (REPO_ROOT / "output" / "06 - revised" / "removals.jsonl").open(encoding="utf-8")))
    print("\n== Splits and Hard")
    for level in LEVELS:
        mask = bench.mask(level)
        hard = bench.mask(level, hard=True)
        print(f"  {level}: test {mask.sum():,}, Hard {hard.sum():,} ({100 * hard.sum() / mask.sum():.2f}% kept), "
              f"configs {len(np.unique(bench.configs[mask]))}, groups {len(np.unique(bench.groups[mask]))}")
    print(f"  total test {len(bench.rows):,}, Hard {bench.hard.sum():,}; dev {sum(len(d['dev']) for d, _ in configs.values())}")
    print("\n== Composition (test)")
    for level in LEVELS:
        mask = bench.mask(level)
        areas = Counter(row["macro_area"] for row, keep in zip(bench.rows, mask) if keep)
        print(f"  {level} ({mask.sum():,}, {100 * mask.sum() / len(bench.rows):.1f}% of test):",
              "; ".join(f"{area} {n:,} ({100 * n / mask.sum():.1f}%)" for area, n in areas.most_common()))
        five = np.mean([len(row["choices"]) == 5 for row, keep in zip(bench.rows, mask) if keep])
        print(f"    five options: {100 * five:.1f}%; chance macro {100 * bench.chance(level):.1f}, "
              f"Hard {100 * bench.chance(level, hard=True):.1f}")
        misc = mask & (bench.groups == MISCELLANEOUS)
        if misc.any():
            members = Counter((row["config"], row["subject"], row["exam"])
                              for row, keep in zip(bench.rows, misc) if keep)
            print(f"    Miscellaneous: {misc.sum()} questions, Hard {(misc & bench.hard).sum()}:",
                  "; ".join(f"{config}/{subject}/{exam} {n}" for (config, subject, exam), n in members.most_common()))
        hard_mask = bench.mask(level, hard=True)
        math = (bench.configs == "mathematics_statistics_and_logic")
        print(f"    mathematics share: test {100 * (mask & math).sum() / mask.sum():.2f}%, "
              f"Hard {100 * (hard_mask & math).sum() / hard_mask.sum():.2f}%")
    subjects = {}
    for row in bench.rows:
        subjects.setdefault(row["macro_area"], set()).add(row["subject"])
    print("  subjects per macro area:", {area: len(values) for area, values in sorted(subjects.items())},
          "total", sum(len(values) for values in subjects.values()))
    status = Counter(row["annotation_status"] for row in bench.rows)
    print("  annotation status on test:",
          {key: f"{n:,} ({100 * n / len(bench.rows):.1f}%)" for key, n in status.most_common()})
    print("\n== Exams (Table 1)")
    print(exams.to_string(index=False))
    print()


# -----------------------------------------------------------------------------
# LaTeX tables


def bold_best(values: list[str], candidates: list[bool]) -> list[str]:
    best = max(float(value) for value, candidate in zip(values, candidates) if candidate)
    return [f"\\textbf{{{value}}}" if candidate and float(value) == best else value
            for value, candidate in zip(values, candidates)]


def score_lookup(scores: pd.DataFrame, field: str) -> dict:
    return {(row.run, row.model, row.level, row.shots): getattr(row, field) for row in scores.itertuples()}


def bold_columns(cells: dict, models: list[str]) -> dict:
    """Bold the best open-weight value of each column."""
    columns = list(zip(*(cells[model] for model in models)))
    bolded = [bold_best(list(column), [model in OPEN for model in models]) for column in columns]
    return {model: [column[i] for column in bolded] for i, model in enumerate(models)}


def family_rows(models: list[str], cells: dict, bold: dict | None = None, after: dict | None = None) -> list[str]:
    """Rows grouped by family blocks; cells maps a model to its formatted values, after to rows that follow it."""
    lines, family = [], None
    for model in models:
        spec = BY_ID[model]
        if spec.family != family:
            family = spec.family
            title = "Proprietary" if family == "Proprietary" else family
            lines += ["\\midrule", f"\\multicolumn{{{len(cells[model]) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
        label = spec.label if spec.family == "Proprietary" else f"\\quad {spec.label}"
        if model in PANEL:
            label += "$^\\dagger$"
        values = bold[model] if bold else cells[model]
        lines.append(f"{label} & " + " & ".join(values) + " \\\\")
        lines += (after or {}).get(model, [])
    return lines


def compact_table(scores: pd.DataFrame) -> str:
    """Table 1: five-shot Direct, CoT and Hard per level, with native reasoning below its model."""
    macro = score_lookup(scores, "macro")
    hard = score_lookup(scores, "hard_macro")
    models = [model.id for model in MODELS]
    cells = {model: [pct(value) for level in LEVELS for value in (macro["direct", model, level, 5],
                                                                   macro["cot", model, level, 5],
                                                                   hard["direct", model, level, 5])]
             for model in models}
    after = {}
    for model in REASONING:
        row = [cell for level in LEVELS for cell in (pct(macro["reasoning", model, level, 5]), "--",
                                                     pct(hard["reasoning", model, level, 5]))]
        indent = "\\quad" if BY_ID[model].family == "Proprietary" else "\\quad\\quad"
        after[model] = [f"{indent} + reasoning & " + " & ".join(row) + " \\\\"]
    lines = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             "& \\multicolumn{3}{c}{High school} & \\multicolumn{3}{c}{Undergraduate} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
             "Model & Direct & CoT & Hard & Direct & CoT & Hard \\\\"]
    lines += family_rows(models, cells, bold_columns(cells, models), after)
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def full_table(scores: pd.DataFrame, field: str, bench: Benchmark, with_bold: bool) -> str:
    """Macro or micro accuracy of every protocol: Direct, CoT and Hard in 0/5-shot, plus native reasoning."""
    value = score_lookup(scores, field)
    hard = score_lookup(scores, f"hard_{field}")
    models = [model.id for model in MODELS]
    cells = {}
    for model in models:
        row = []
        for level in LEVELS:
            row += [pct(value[run, model, level, shots]) for run in ("direct", "cot") for shots in SHOTS]
            row += [pct(hard["direct", model, level, shots]) for shots in SHOTS]
        cells[model] = row
    chance, micro = [], field == "micro"
    for level in LEVELS:
        chance += [pct(bench.chance(level, micro=micro))] * 4 + [pct(bench.chance(level, hard=True, micro=micro))] * 2
    lines = ["\\begin{tabular}{@{}lrrrrrrrrrrrr@{}}", "\\toprule",
             "& \\multicolumn{6}{c}{High school} & \\multicolumn{6}{c}{Undergraduate} \\\\",
             "\\cmidrule(lr){2-7}\\cmidrule(l){8-13}",
             "& \\multicolumn{2}{c}{Direct} & \\multicolumn{2}{c}{CoT} & \\multicolumn{2}{c}{Hard} & "
             "\\multicolumn{2}{c}{Direct} & \\multicolumn{2}{c}{CoT} & \\multicolumn{2}{c}{Hard} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}"
             "\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\\cmidrule(l){12-13}",
             "Model & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 \\\\", "\\midrule",
             "Random & " + " & ".join(chance) + " \\\\"]
    lines += family_rows(models, cells, bold_columns(cells, models) if with_bold else None)
    lines += ["\\midrule", "\\multicolumn{13}{@{}l}{\\emph{Native reasoning (direct prompt)}} \\\\"]
    for model in REASONING:
        row = []
        for level in LEVELS:
            row += [pct(value["reasoning", model, level, shots]) for shots in SHOTS] + ["--", "--"]
            row += [pct(hard["reasoning", model, level, shots]) for shots in SHOTS]
        lines.append(f"{BY_ID[model].name} & " + " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def exams_tabular(exams: pd.DataFrame) -> str:
    lines = ["\\begin{tabular}{@{}llrrrrrl@{}}", "\\toprule",
             "Exam source & Type & Years & Questions & Options & Words & Areas & Top subject (\\%) \\\\"]
    for level in LEVELS:
        rows = exams[exams.level == level]
        lines += ["\\midrule", f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{LEVEL_LABELS[level]}}}}} \\\\"]
        for row in rows.itertuples():
            name, kind = EXAMS[row.exam]
            words = f"{row.words:.0f}" if row.words == int(row.words) else f"{row.words:.1f}"
            lines.append(f"{name} & {kind} & {row.period} & {thousands(row.questions)} & {row.options} & "
                         f"{words} & {row.areas} & {row.top_subject} ({100 * row.top_share:.1f}) \\\\")
        lines.append(f"\\emph{{Subtotal}} & & & {thousands(int(rows.questions.sum()))} & & & & \\\\")
    lines += ["\\midrule", f"Total & & & {thousands(int(exams.questions.sum()))} & & & & \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def blocks(run_models: list[tuple[str, str, list[str]]], cells, columns: int) -> list[str]:
    """Row blocks (title, run, models) with one row per model."""
    lines = []
    for title, run, models in run_models:
        lines += ["\\midrule", f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
        lines += [f"{BY_ID[model].name} & " + " & ".join(cells(run, model)) + " \\\\" for model in models]
    return lines


RESULT_BLOCKS = [("Direct, five-shot", "direct", [model.id for model in MODELS]),
                 ("Chain of thought, five-shot", "cot", [model.id for model in MODELS]),
                 ("Native reasoning, five-shot", "reasoning", list(REASONING))]


def areas_tabular(groups: pd.DataFrame) -> str:
    accuracy = {(row.run, row.model, row.level, row.group): row.accuracy
                for row in groups[groups.shots == 5].itertuples()}
    units = {"high_school": [group for group in GROUP_ORDER[:6]],
             "undergraduate": [group for group in GROUP_ORDER[:9]]}
    counts = {(row.level, row.group): row.n for row in groups.drop_duplicates(["level", "group"]).itertuples()}
    columns = 1 + sum(len(values) for values in units.values())
    header = " & ".join(TABLE_LABELS[group] for level in LEVELS for group in units[level])
    sizes = " & ".join(thousands(counts[level, group]) for level in LEVELS for group in units[level])
    lines = [f"\\begin{{tabular}}{{@{{}}l{'r' * (columns - 1)}@{{}}}}", "\\toprule",
             f"& \\multicolumn{{6}}{{c}}{{High school}} & \\multicolumn{{9}}{{c}}{{Undergraduate}} \\\\",
             "\\cmidrule(lr){2-7}\\cmidrule(l){8-16}",
             f"Model & {header} \\\\", f"\\emph{{Questions}} & {sizes} \\\\"]

    def cells(run: str, model: str) -> list[str]:
        return [pct(accuracy[run, model, level, group]) for level in LEVELS for group in units[level]]

    lines += blocks(RESULT_BLOCKS, cells, columns)
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def exams_results_tabular(exams_scores: pd.DataFrame, exams: pd.DataFrame) -> str:
    accuracy = {(row.run, row.model, row.exam): row.accuracy
                for row in exams_scores[exams_scores.shots == 5].itertuples()}
    order = list(exams.exam)
    high_school = int((exams.level == "high_school").sum())
    columns = 1 + len(order)
    header = " & ".join(EXAMS[exam][0].replace("USP Residency", "Resid.") for exam in order)
    lines = [f"\\begin{{tabular}}{{@{{}}l{'r' * len(order)}@{{}}}}", "\\toprule",
             f"& \\multicolumn{{{high_school}}}{{c}}{{High school}} & "
             f"\\multicolumn{{{len(order) - high_school}}}{{c}}{{Undergraduate}} \\\\",
             f"\\cmidrule(lr){{2-{high_school + 1}}}\\cmidrule(l){{{high_school + 2}-{columns}}}",
             f"Model & {header} \\\\"]

    def cells(run: str, model: str) -> list[str]:
        return [pct(accuracy[run, model, exam]) for exam in order]

    lines += blocks(RESULT_BLOCKS, cells, columns)
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def missing_tabular(scores: pd.DataFrame) -> str:
    missing = score_lookup(scores, "missing")
    lines = ["\\begin{tabular}{@{}lrrrrrrrr@{}}", "\\toprule",
             "& \\multicolumn{4}{c}{High school} & \\multicolumn{4}{c}{Undergraduate} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
             "& \\multicolumn{2}{c}{Direct} & \\multicolumn{2}{c}{CoT} & "
             "\\multicolumn{2}{c}{Direct} & \\multicolumn{2}{c}{CoT} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
             "Model & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 \\\\"]
    cells = {model.id: [pct(missing[run, model.id, level, shots]) for level in LEVELS
                        for run in ("direct", "cot") for shots in SHOTS] for model in MODELS}
    lines += family_rows([model.id for model in MODELS], cells)
    lines += ["\\midrule", "\\multicolumn{9}{@{}l}{\\emph{Native reasoning (direct prompt)}} \\\\"]
    for model in REASONING:
        row = []
        for level in LEVELS:
            row += [pct(missing["reasoning", model, level, shots]) for shots in SHOTS] + ["--", "--"]
        lines.append(f"{BY_ID[model].name} & " + " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def base_tabular(scores: pd.DataFrame) -> str:
    macro = score_lookup(scores, "macro")
    missing = score_lookup(scores, "missing")
    lines = ["\\begin{tabular}{@{}lrrrrrrrr@{}}", "\\toprule",
             "& \\multicolumn{4}{c}{High school} & \\multicolumn{4}{c}{Undergraduate} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
             "& \\multicolumn{2}{c}{Base} & \\multicolumn{2}{c}{Instruct} & "
             "\\multicolumn{2}{c}{Base} & \\multicolumn{2}{c}{Instruct} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
             "Model & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 \\\\", "\\midrule"]
    for base, instruct, name in BASE_MODELS:
        row = []
        for level in LEVELS:
            row += [pct(macro["base", base, level, shots]) for shots in SHOTS]
            row += [pct(macro["direct", instruct, level, shots]) for shots in SHOTS]
        lines.append(f"{name} & " + " & ".join(row) + " \\\\")
    lines += ["\\midrule", "\\multicolumn{9}{@{}l}{\\emph{Responses without the answer line (\\%)}} \\\\"]
    for base, instruct, name in BASE_MODELS:
        row = []
        for level in LEVELS:
            row += [pct(missing["base", base, level, shots]) for shots in SHOTS]
            row += [pct(missing["direct", instruct, level, shots]) for shots in SHOTS]
        lines.append(f"{name} & " + " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def models_tabular() -> str:
    lines = ["\\begin{tabular}{@{}llrl@{}}", "\\toprule",
             "Family & Identifier & Parameters & Native reasoning \\\\", "\\midrule"]
    for model in MODELS:
        if model.total is None:
            size = "--"
        elif model.label.startswith("E"):
            size = f"{model.total:g}B effective"
        elif model.active != model.total:
            size = f"{model.total:g}B ({model.active:g}B active)"
        else:
            size = f"{model.total:g}B"
        identifier = model.id.replace("_", "\\_")
        reasoning = "evaluated" if model.id in REASONING else ("--" if model.family in ("Llama 3", "Tucano2")
                                                                else "off")
        lines.append(f"{model.family} & \\texttt{{{identifier}}} & {size} & {reasoning} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Numbers quoted in the text


def span(values) -> str:
    values = list(values)
    return f"{100 * min(values):+.1f} to {100 * max(values):+.1f}"


def print_claims(bench: Benchmark, scores: pd.DataFrame, groups: pd.DataFrame, exams_scores: pd.DataFrame) -> None:
    macro = score_lookup(scores, "macro")
    micro = score_lookup(scores, "micro")
    hard = score_lookup(scores, "hard_macro")
    missing = score_lookup(scores, "missing")
    area = {(row.run, row.model, row.level, row.group, row.shots): row.accuracy for row in groups.itertuples()}
    exam = {(row.run, row.model, row.exam, row.shots): row.accuracy for row in exams_scores.itertuples()}
    instruct = [model.id for model in MODELS]

    print("== Confidence intervals and chance")
    instruct_scores = scores[scores.run.isin(["direct", "cot", "reasoning"])]
    for level in LEVELS:
        rows = instruct_scores[instruct_scores.level == level]
        half = np.maximum(rows.macro - rows.ci_low, rows.ci_high - rows.macro).max()
        print(f"  {level}: largest 95% CI half-width of the full-test macro cells {100 * half:.2f}; "
              f"chance {pct(bench.chance(level))}, Hard chance {pct(bench.chance(level, hard=True))}")

    print("\n== Main results")
    for run in ("direct", "cot", "reasoning"):
        cells = scores[scores.run == run]
        low, high = cells.loc[cells.macro.idxmin()], cells.loc[cells.macro.idxmax()]
        print(f"  {run}: lowest {BY_ID[low.model].name} {low.level} {low.shots}-shot {pct(low.macro)}; "
              f"highest {BY_ID[high.model].name} {high.level} {high.shots}-shot {pct(high.macro)}")
    gemini = scores[scores.model == "gemini-3.8-flash"]
    print(f"  Gemini 3.8 Flash over all protocols and levels: {pct(gemini.macro.min())}-{pct(gemini.macro.max())}")
    for level in LEVELS:
        for run in ("direct", "cot", "reasoning"):
            for shots in SHOTS:
                cells = scores[(scores.run == run) & (scores.level == level) & (scores.shots == shots)
                               & scores.model.isin(OPEN)]
                best = cells.loc[cells.macro.idxmax()]
                print(f"  best open {run} {shots}-shot {level}: {BY_ID[best.model].name} {pct(best.macro)}")
    for level in LEVELS:
        llama = [macro["direct", "meta-llama/Llama-3.2-1B-Instruct", level, shots] for shots in SHOTS]
        print(f"  Llama 3.2 1B direct {level}: {pct(llama[0])}/{pct(llama[1])}, "
              f"chance {pct(bench.chance(level))}")
    for level in LEVELS:
        print(f"  micro vs macro, {level}, direct 0-shot: " + "; ".join(
            f"{BY_ID[m].name} macro {pct(macro['direct', m, level, 0])} micro {pct(micro['direct', m, level, 0])}"
            for m in ("google/gemma-4-31B-it", "Qwen/Qwen3.5-27B")))

    print("\n== Scale (direct 5-shot)")
    for model in ("Polygl0t/Tucano2-qwen-3.7B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen3.5-4B",
                  "google/gemma-4-E4B-it", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"):
        print(f"  {BY_ID[model].name}: " + ", ".join(f"{level} {pct(macro['direct', model, level, 5])}"
                                                      for level in LEVELS))
    for family in FAMILIES:
        dense = [model for model in MODELS if model.family == family and model.total == model.active]
        dense = sorted(dense, key=lambda model: model.total)
        for level in LEVELS:
            values = [macro["direct", model.id, level, 5] for model in dense]
            monotonic = all(b >= a for a, b in zip(values, values[1:]))
            print(f"  {family} dense {level} direct 5-shot by size: "
                  f"{[pct(value) for value in values]} monotonic={monotonic}")

    print("\n== Chain of thought minus direct (5-shot)")
    capable = [model.id for model in MODELS if model.family == "Gemma 4"
               or (model.family == "Qwen3.5" and model.total >= 4)]
    others = [model for model in OPEN if model not in capable]
    for level in LEVELS:
        delta = {model: macro["cot", model, level, 5] - macro["direct", model, level, 5] for model in instruct}
        print(f"  {level}: Gemma 4 and Qwen3.5 >=4B {span(delta[m] for m in capable)}; "
              f"other open {span(delta[m] for m in others)}; "
              + "; ".join(f"{BY_ID[m].name} {100 * delta[m]:+.1f}" for m in instruct))

    print("\n== Demonstrations (direct, 5-shot minus 0-shot) and responses without the answer line")
    for level in LEVELS:
        delta = {model: macro["direct", model, level, 5] - macro["direct", model, level, 0] for model in instruct}
        qwen = [model.id for model in MODELS if model.family == "Qwen3.5"]
        print(f"  {level}: Qwen3.5 max |delta| {100 * max(abs(delta[m]) for m in qwen):.1f}; "
              + "; ".join(f"{BY_ID[m].name} {100 * delta[m]:+.1f}" for m in instruct))
        print(f"    missing answer line, direct 0-shot: "
              + "; ".join(f"{BY_ID[m].name} {pct(missing['direct', m, level, 0])}" for m in instruct))
        print(f"    missing answer line, CoT 0-shot max {pct(max(missing['cot', m, level, 0] for m in instruct))}, "
              f"CoT 5-shot max {pct(max(missing['cot', m, level, 5] for m in instruct))}; Gemma 4 CoT 0/5: "
              + "; ".join(f"{BY_ID[m.id].name} {pct(missing['cot', m.id, level, 0])}/{pct(missing['cot', m.id, level, 5])}"
                          for m in MODELS if m.family == "Gemma 4"))

    for run, model, shots in (("direct", "google/gemma-4-31B-it", 0), ("cot", "Qwen/Qwen3.5-27B", 5)):
        rows = groups[(groups.run == run) & (groups.model == model) & (groups.level == "high_school")
                      & (groups.shots == shots) & (groups.group != MISCELLANEOUS)]
        counts = (rows.missing * rows.n).round().astype(int)
        shares = {GROUP_LABELS[g]: f"{c} ({100 * c / counts.sum():.0f}%)" for g, c in zip(rows.group, counts)}
        print(f"  {BY_ID[model].name} {run} {shots}-shot high school, responses without the answer line by area: {shares}")

    print("\n== Native reasoning")
    for level in LEVELS:
        print(f"  {level}: " + "; ".join(
            f"{BY_ID[m].name} vs direct 5-shot {100 * (macro['reasoning', m, level, 5] - macro['direct', m, level, 5]):+.1f}, "
            f"vs CoT 5-shot {100 * (macro['reasoning', m, level, 5] - macro['cot', m, level, 5]):+.1f}"
            for m in REASONING))

    print("\n== Hard (macro, five-shot, as in Table 1)")
    outside = [model for model in instruct if model not in PANEL]
    for level in LEVELS:
        original = pd.Series({m: macro["direct", m, level, 5] for m in outside})
        subset = pd.Series({m: hard["direct", m, level, 5] for m in outside})
        loss = original - subset
        chance = bench.chance(level, hard=True)
        near = [BY_ID[m].name for m in outside if subset[m] - chance < 0.05]
        print(f"  {level}: non-panel loss {100 * loss.min():.1f}-{100 * loss.max():.1f} "
              f"({BY_ID[loss.idxmin()].name} / {BY_ID[loss.idxmax()].name}); "
              f"Spearman {original.rank().corr(subset.rank()):.3f}; within 5 points of chance ({pct(chance)}): {near}")
        print("    CoT on Hard: " + "; ".join(
            f"{BY_ID[m].name} direct {pct(hard['direct', m, level, 5])} -> CoT {pct(hard['cot', m, level, 5])}"
            for m in ("google/gemma-4-31B-it", "Qwen/Qwen3.5-27B", "gemini-2.5-flash")))
        print("    panel Hard direct / reasoning: " + "; ".join(
            f"{BY_ID[m].name} {pct(hard['direct', m, level, 5])} / "
            f"{pct(hard['reasoning', m, level, 5]) if m in REASONING else '-'}" for m in PANEL))

    print("\n== Analysis: areas (5-shot)")
    for level, group in (("high_school", "mathematics_statistics_and_logic"),
                         ("undergraduate", "mathematics_statistics_and_logic"), ("undergraduate", "law"),
                         ("undergraduate", "social_and_applied_social_sciences")):
        print(f"  {level}/{group}: " + "; ".join(
            f"{BY_ID[m].name} D {pct(area['direct', m, level, group, 5])} C {pct(area['cot', m, level, group, 5])} "
            f"R {pct(area['reasoning', m, level, group, 5])}" for m in REASONING))
    for level in LEVELS:
        lowest = {m: min((area["direct", m, level, g, 5], g) for g in np.unique(bench.groups[bench.mask(level)]))
                  for m in REASONING}
        print(f"  lowest direct 5-shot group {level}: "
              + "; ".join(f"{BY_ID[m].name} {GROUP_LABELS[g]} {pct(v)}" for m, (v, g) in lowest.items()))
    math_gain = {m: area["cot", m, "undergraduate", "mathematics_statistics_and_logic", 5]
                 - area["direct", m, "undergraduate", "mathematics_statistics_and_logic", 5]
                 for m in instruct}
    mid = [model.id for model in MODELS if model.family in ("Gemma 4", "Qwen3.5")
           and model.total is not None and 9 <= model.total <= 35]
    print(f"  undergraduate mathematics CoT gain, Gemma 4 and Qwen3.5 9B-35B: {span(math_gain[m] for m in mid)}; "
          + "; ".join(f"{BY_ID[m].name} {pct(area['direct', m, 'undergraduate', 'mathematics_statistics_and_logic', 5])}"
                      f"->{pct(area['cot', m, 'undergraduate', 'mathematics_statistics_and_logic', 5])}" for m in mid))
    law_gain = {m: area["cot", m, "undergraduate", "law", 5] - area["direct", m, "undergraduate", "law", 5]
                for m in instruct}
    print(f"  law CoT minus direct, 21 models: {span(law_gain.values())}; "
          + "; ".join(f"{BY_ID[m].name} {100 * law_gain[m]:+.1f}" for m in instruct))
    print(f"  law CoT minus direct, Gemma 4 and Qwen3.5 9B-35B: {span(law_gain[m] for m in mid)}")
    for strong, other in (("google/gemma-4-31B-it", "Qwen/Qwen3.5-27B"),
                          ("google/gemma-4-26B-A4B-it", "Qwen/Qwen3.5-35B-A3B")):
        for run in ("direct", "cot", "reasoning"):
            if run == "reasoning" and other not in REASONING:
                continue
            gaps = {g: area[run, strong, "undergraduate", g, 5] - area[run, other, "undergraduate", g, 5]
                    for g in np.unique(bench.groups[bench.mask("undergraduate")])}
            rest = {g: v for g, v in gaps.items() if g not in ("law", "social_and_applied_social_sciences")}
            print(f"  {BY_ID[strong].name} minus {BY_ID[other].name}, {run} 5-shot: "
                  + "; ".join(f"{GROUP_LABELS[g]} {100 * v:+.1f}" for g, v in gaps.items())
                  + f"; other 7 max |gap| {100 * max(abs(v) for v in rest.values()):.1f}")
        print("    exams 5-shot direct: " + "; ".join(
            f"{e} {pct(exam['direct', strong, e, 5])} vs {pct(exam['direct', other, e, 5])}" for e in ("OAB", "ENAM")))

    print("\n== Analysis: levels (high school minus undergraduate)")
    for run in ("direct", "cot", "reasoning"):
        models = REASONING if run == "reasoning" else instruct
        print(f"  {run} 5-shot: " + "; ".join(
            f"{BY_ID[m].name} {100 * (macro[run, m, 'high_school', 5] - macro[run, m, 'undergraduate', 5]):+.1f}"
            for m in models))
    group = [model.id for model in MODELS if (model.family == "Gemma 4" and model.label != "E2B")
             or (model.family == "Qwen3.5" and model.total >= 4) or model.id == "gemini-2.5-flash"]
    print(f"  direct 5-shot HS-UG for Gemma 4 E4B+, Qwen3.5 4B+ and Gemini 2.5 Flash: "
          f"{span(macro['direct', m, 'high_school', 5] - macro['direct', m, 'undergraduate', 5] for m in group)}")
    print(f"  reasoning 5-shot HS-UG, 4 models: "
          f"{span(macro['reasoning', m, 'high_school', 5] - macro['reasoning', m, 'undergraduate', 5] for m in REASONING)}")
    for m in ("Qwen/Qwen3.5-27B", "google/gemma-4-31B-it"):
        direct = {e: exam["direct", m, e, 5] for e in EXAMS}
        lowest = min(direct, key=direct.get)
        print(f"  {BY_ID[m].name}: lowest exam direct 5-shot {lowest} {pct(direct[lowest])}; "
              f"OBI direct {pct(exam['direct', m, 'OBI', 5])} CoT {pct(exam['cot', m, 'OBI', 5])} "
              f"reasoning {pct(exam['reasoning', m, 'OBI', 5])}")
    gains = {e: exam["reasoning", "Qwen/Qwen3.5-27B", e, 5] - exam["direct", "Qwen/Qwen3.5-27B", e, 5] for e in EXAMS}
    print("  Qwen3.5 27B reasoning gain per exam: "
          + "; ".join(f"{e} {100 * v:+.1f}" for e, v in sorted(gains.items(), key=lambda item: -item[1])))
    open_direct = {e: np.mean([exam["direct", m, e, 5] for m in OPEN]) for e in EXAMS}
    print("  mean over open models, direct 5-shot per exam: "
          + "; ".join(f"{e} {pct(v)}" for e, v in sorted(open_direct.items(), key=lambda item: item[1])))

    print("\n== Base models")
    for base, instruct_model, name in BASE_MODELS:
        print(f"  {name}: " + "; ".join(
            f"{level} base {pct(macro['base', base, level, 0])}/{pct(macro['base', base, level, 5])} "
            f"missing {pct(missing['base', base, level, 0])}/{pct(missing['base', base, level, 5])} "
            f"continues 5-shot {pct(scores[(scores.run == 'base') & (scores.model == base) & (scores.level == level) & (scores.shots == 5)].continues.item())}"
            for level in LEVELS))
    print()


# -----------------------------------------------------------------------------
# Figures


def composition_counts(bench: Benchmark) -> dict:
    """Test questions per level, macro area and subject; areas and subjects by decreasing size."""
    counts = Counter((row["academic_level"], row["config"], row["subject"]) for row in bench.rows)
    nested = {level: {} for level in LEVELS}
    for (level, area, subject), n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        nested[level].setdefault(area, {})[subject] = n
    return {level: dict(sorted(areas.items(), key=lambda item: -sum(item[1].values())))
            for level, areas in nested.items()}


def ink_on(color: str | tuple) -> str:
    """Black or white text, whichever reads better on the fill."""
    red, green, blue = to_rgb(color)
    return INK if 0.299 * red + 0.587 * green + 0.114 * blue > 0.6 else "white"


def tint(color: str, amount: float) -> tuple:
    return tuple(channel + (1 - channel) * amount for channel in to_rgb(color))


def plot_composition(bench: Benchmark) -> Figure:
    """Test questions by academic level (inner ring), macro area (middle ring) and subject (outer ring)."""
    counts = composition_counts(bench)
    total = len(bench.rows)
    figure = plt.figure(figsize=(COLUMN_WIDTH, 2.9))
    ax = figure.add_axes((0, 0.16, 1, 0.84))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    hole, level_edge, area_edge, subject_edge = 0.25, 0.44, 0.86, 0.98

    def ring(start: float, end: float, inner: float, outer: float, color, linewidth: float) -> None:
        ax.add_patch(Wedge((0, 0), outer, end, start, width=outer - inner, facecolor=color, edgecolor="white",
                           linewidth=linewidth))

    def radial(start: float, end: float, radius: float, text: str, **kwargs) -> None:
        middle = (start + end) / 2
        theta = np.radians(middle)
        upright = (middle + 90) % 360 < 180  # right half: read outwards; left half: flip
        ax.text(radius * np.cos(theta), radius * np.sin(theta), text, rotation=middle if upright else middle + 180,
                rotation_mode="anchor", ha="center", va="center", linespacing=0.9, **kwargs)

    sizes = {level: sum(sum(subjects.values()) for subjects in counts[level].values()) for level in LEVELS}
    angle = 90 + 180 * sizes["high_school"] / total  # the high-school slice is centred at the top
    for level in LEVELS:
        level_start = angle
        for area, subjects in counts[level].items():
            color = AREA_COLORS[area]
            area_start = angle
            for subject, n in subjects.items():
                span = 360 * n / total
                ring(angle, angle - span, area_edge, subject_edge, tint(color, 0.45), 0.3)
                angle -= span
            ring(area_start, angle, level_edge, area_edge, color, 0.6)
            if area_start - angle >= 8:
                radial(area_start, angle, (level_edge + area_edge) / 2, GROUP_LABELS[area], fontsize=5,
                       color=ink_on(color))
        ring(level_start, angle, hole, level_edge, GRID, 0.8)
        middle = np.radians((level_start + angle) / 2)
        radius = (hole + level_edge) / 2
        ax.text(radius * np.cos(middle), radius * np.sin(middle), f"{LEVEL_LABELS[level]}\n{sizes[level]:,}",
                ha="center", va="center", fontsize=5, linespacing=1.0)
    ax.text(0, 0, f"{total:,}\ntest\nquestions", ha="center", va="center", fontsize=5.5, linespacing=1.0)

    totals = Counter(row["config"] for row in bench.rows)
    subjects = {}
    for row in bench.rows:
        subjects.setdefault(row["config"], set()).add(row["subject"])
    handles = [Patch(facecolor=AREA_COLORS[area],
                     label=f"{GROUP_LABELS[area]} {totals[area]:,} ({len(subjects[area])})")
               for area, _ in totals.most_common()]
    figure.legend(handles=handles, loc="lower center", ncol=3, fontsize=5.5, handlelength=0.9, handleheight=0.9,
                  handletextpad=0.4, columnspacing=0.9, borderaxespad=0.3)
    return figure


def plot_pipeline() -> Figure:
    """Logical order of the construction stages; shaded stages are released as datasets."""
    figure = plt.figure(figsize=(TEXT_WIDTH, 0.4))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stages = [("Collection and\nextraction", False), ("Structural\nvalidation", False), ("Length\nfilters", True),
              ("Area\nannotation", True), ("Exact\ndeduplication", False), ("Semantic\ndeduplication", False),
              ("Revision", True), ("Dev/test\nsplits", True), ("Hard\nsubset", True)]
    width, gap, bottom, height = 1.6, 0.17, 0.1, 0.8
    centers = [0.05 + width / 2 + i * (width + gap) for i in range(len(stages))]
    for center, (title, released) in zip(centers, stages):
        ax.add_patch(FancyBboxPatch((center - width / 2, bottom), width, height,
                                    boxstyle="round,pad=0,rounding_size=0.08", linewidth=0.6, edgecolor=MUTED,
                                    facecolor="#dbe8f8" if released else "white"))
        ax.text(center, bottom + height / 2, title, ha="center", va="center", fontsize=6, fontweight="bold",
                linespacing=0.95)
    for left, right in zip(centers, centers[1:]):
        ax.annotate("", xy=(right - width / 2, bottom + height / 2), xytext=(left + width / 2, bottom + height / 2),
                    arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": 0.6, "shrinkA": 0, "shrinkB": 0,
                                "mutation_scale": 6})
    return figure


def plot_scaling(scores: pd.DataFrame, bench: Benchmark) -> Figure:
    """Macro accuracy against size for the open families, direct and CoT five-shot."""
    macro = score_lookup(scores, "macro")
    figure, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 2.35), sharey=True, layout="constrained")
    for ax, level in zip(axes, LEVELS):
        for family in FAMILIES:
            members = sorted((model for model in MODELS if model.family == family), key=lambda model: model.total)
            color = FAMILY_COLORS[family]
            for run, filled in (("direct", True), ("cot", False)):
                dense = [model for model in members if model.active == model.total]
                ax.plot([model.total for model in dense], [100 * macro[run, model.id, level, 5] for model in dense],
                        color=color, linewidth=0.7, linestyle="-" if filled else (0, (2, 1.5)), zorder=2)
                for model in members:
                    moe = model.active != model.total
                    ax.scatter(model.total, 100 * macro[run, model.id, level, 5], s=12 if moe else 9,
                               marker="^" if moe else "o", facecolor=color if filled else "white",
                               edgecolor=color, linewidth=0.7, zorder=3)
        for model, style in (("gemini-3.8-flash", (0, (4, 2))), ("gemini-2.5-flash", (0, (1.5, 1.5)))):
            value = 100 * macro["direct", model, level, 5]
            ax.axhline(value, color=MUTED, linewidth=0.6, linestyle=style, zorder=1)
            ax.text(0.42, value + 1.0, BY_ID[model].name, fontsize=5, color=MUTED)
        chance = 100 * bench.chance(level)
        ax.axhline(chance, color=LIGHT, linewidth=0.6, linestyle=(0, (1, 1)), zorder=1)
        ax.text(0.42, chance + 1.0, "chance", fontsize=5, color=MUTED)
        ax.set_xscale("log")
        ax.set_xlim(0.38, 45)
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32], ["0.5", "1", "2", "4", "8", "16", "32"])
        ax.minorticks_off()
        ax.set_ylim(15, 100)
        ax.set_title(LEVEL_LABELS[level], fontsize=7)
        ax.set_xlabel("Parameters (B)")
        ax.yaxis.grid(True, color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Macro accuracy (%)")
    handles = [Line2D([], [], color=FAMILY_COLORS[family], marker="o", markersize=3, linewidth=0.7, label=family)
               for family in FAMILIES]
    handles += [Line2D([], [], color=MUTED, marker="o", markersize=3, linewidth=0.7, label="Direct"),
                Line2D([], [], color=MUTED, marker="o", markersize=3, markerfacecolor="white", linewidth=0.7,
                       linestyle=(0, (2, 1.5)), label="CoT"),
                Line2D([], [], color=MUTED, marker="^", markersize=3.5, linestyle="", label="MoE (total size)")]
    figure.legend(handles=handles, loc="outside lower center", ncol=4, handlelength=1.6, columnspacing=0.8)
    return figure


def plot_areas(groups: pd.DataFrame, bench: Benchmark) -> Figure:
    """Five-shot accuracy per macro group for the four reasoning models under the three protocols."""
    accuracy = {(row.run, row.model, row.level, row.group): row.accuracy
                for row in groups[groups.shots == 5].itertuples()}
    rows = [(level, group) for level in LEVELS for group in GROUP_ORDER
            if group in set(bench.groups[bench.mask(level)])]
    columns = [(model, run) for model in REASONING for run in ("direct", "cot", "reasoning")]
    values = np.array([[100 * accuracy[run, model, level, group] for model, run in columns] for level, group in rows])
    figure, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.3), layout="constrained")
    # Most accuracies lie above 80, so gamma 2 spreads the upper range over more shades.
    norm = PowerNorm(gamma=2, vmin=values.min(), vmax=values.max())
    ax.imshow(values, cmap="Blues", norm=norm, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=5.5,
                    color="white" if norm(values[i, j]) > 0.6 else INK)
    counts = {(row.level, row.group): row.n for row in groups.drop_duplicates(["level", "group"]).itertuples()}
    labels = [f"{'HS' if level == 'high_school' else 'UG'} {GROUP_LABELS[group]} ({counts[level, group]:,})"
              for level, group in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_xticks(range(len(columns)), ["Direct", "CoT", "Reason."] * len(REASONING))
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for k in range(1, len(REASONING)):
        ax.axvline(3 * k - 0.5, color="white", linewidth=2)
    boundary = sum(level == "high_school" for level, _ in rows)
    ax.axhline(boundary - 0.5, color="white", linewidth=2)
    secondary = ax.secondary_xaxis("top")
    secondary.set_xticks([3 * k + 1 for k in range(len(REASONING))], [BY_ID[model].name for model in REASONING])
    secondary.tick_params(length=0)
    for spine in secondary.spines.values():
        spine.set_visible(False)
    return figure


def save_figure(figure: Figure, path: Path) -> None:
    figure.savefig(path, metadata={"CreationDate": None})
    plt.close(figure)
    print(f"Saved {path}")


def write_text(path: Path, text: str) -> None:
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    disable_progress_bars()
    stages = check_stages()
    configs, rows, index = load_benchmark()
    bench = build_benchmark(rows, load_hard(rows, index))
    runs = {run: load_run(run, rows, index) for run in RUNS}
    for run, results in runs.items():
        check_lighteval(run, results, rows)
    expected = {"direct": {model.id for model in MODELS}, "cot": {model.id for model in MODELS},
                "reasoning": set(REASONING), "base": {base for base, _, _ in BASE_MODELS}}
    for run, models in expected.items():
        if set(runs[run]) != models:
            raise ValueError(f"Unexpected models in {run}: {sorted(set(runs[run]) ^ models)}")
    scores = build_scores(bench, runs)
    groups = build_groups(bench, runs)
    exams_scores = build_exams(bench, runs)
    exams = exam_table(bench)

    print_benchmark(bench, configs, stages, exams)
    print_claims(bench, scores, groups, exams_scores)
    print_short_prompts()

    for name in ("aggregates", "tables", "figures"):
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output_dir / "aggregates" / "scores.csv", index=False)
    groups.to_csv(args.output_dir / "aggregates" / "groups.csv", index=False)
    exams_scores.to_csv(args.output_dir / "aggregates" / "exams.csv", index=False)
    exams.to_csv(args.output_dir / "aggregates" / "exam_table.csv", index=False)
    tables = {"main": compact_table(scores), "full": full_table(scores, "macro", bench, with_bold=True),
              "micro": full_table(scores, "micro", bench, with_bold=False),
              "exams": exams_tabular(exams), "areas": areas_tabular(groups),
              "exam_results": exams_results_tabular(exams_scores, exams),
              "missing": missing_tabular(scores), "base": base_tabular(scores), "models": models_tabular()}
    for name, text in tables.items():
        write_text(args.output_dir / "tables" / f"{name}.tex", text)

    plt.rcParams.update(STYLE)
    save_figure(plot_composition(bench), args.output_dir / "figures" / "composition.pdf")
    save_figure(plot_pipeline(), args.output_dir / "figures" / "pipeline.pdf")
    save_figure(plot_scaling(scores, bench), args.output_dir / "figures" / "scaling.pdf")
    save_figure(plot_areas(groups, bench), args.output_dir / "figures" / "areas.pdf")
    print("Verified: pipeline stages, splits, Hard audit, predictions against the test set and LightEval metrics.")


if __name__ == "__main__":
    main()

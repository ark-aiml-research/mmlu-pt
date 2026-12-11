"""Agrupa os IDs da amostra de auditoria por exame e edição."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

AUDIT_DIR = Path(__file__).resolve().parent
SOURCE = AUDIT_DIR / "selected_questions.jsonl"
OUTPUT = AUDIT_DIR / "questions_by_exam_edition.json"


def main() -> None:
    groups = {}
    with SOURCE.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            editions = groups.setdefault(row["exam"], {})
            editions.setdefault(row["exam_edition"], []).append(row["id"])

    with TemporaryDirectory(dir=OUTPUT.parent) as directory:
        staged = Path(directory) / OUTPUT.name
        with staged.open("w", encoding="utf-8") as output:
            json.dump(groups, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
        staged.replace(OUTPUT)


if __name__ == "__main__":
    main()

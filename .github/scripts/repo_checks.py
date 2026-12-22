"""Repository integrity checks run by CI (no dataset needed).

Run from the repository root:  python .github/scripts/repo_checks.py

1. The locked split manifests are unchanged: their SHA-256 hashes match the table in
   ``data/README.md`` and their ID counts are 3,150 (dev) and 1,000 (test).
2. ``experiments/experiment_log.csv`` keeps its header, every row has all 12 columns,
   metric values are numbers and run dates are ISO dates.
3. No raw images or annotations are committed (they are git-ignored under data/raw/).
4. The committed block diagrams in ``report/figures/*.dot`` match their configs.

Exits with status 1 and lists every problem if any check fails.
"""

import csv
import datetime as dt
import hashlib
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.block_diagrams import to_dot  # noqa: E402
from src.config import load_pipeline_config  # noqa: E402
from src.run_baselines import LOG_COLUMNS  # noqa: E402

SPLITS = {"dev.txt": 3150, "test.txt": 1000}
RAW_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".xml", ".rar", ".zip")


def check_splits(root: Path) -> list[str]:
    readme = (root / "data/README.md").read_text(encoding="utf-8")
    problems = []
    for name, count in SPLITS.items():
        path = root / "data/splits" / name
        if not path.is_file():
            problems.append(f"data/splits/{name} is missing")
            continue
        data = path.read_bytes()
        match = re.search(rf"\|\s*{re.escape(name)}\s*\|[^\n]*?`([0-9a-f]{{64}})`", readme)
        if match is None:
            problems.append(f"data/README.md has no SHA-256 for {name}")
        elif hashlib.sha256(data).hexdigest() != match.group(1):
            problems.append(f"data/splits/{name} changed: its SHA-256 no longer matches "
                            "data/README.md (the splits are locked)")
        ids = [line for line in data.decode("utf-8").splitlines() if line.strip()]
        if len(ids) != count or len(set(ids)) != count:
            problems.append(f"data/splits/{name} has {len(ids)} IDs "
                            f"({len(set(ids))} unique), expected {count}")
    return problems


def check_log(root: Path) -> list[str]:
    path = root / "experiments/experiment_log.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows or tuple(rows[0]) != LOG_COLUMNS:
        return [f"{path.name}: header must be {','.join(LOG_COLUMNS)}"]
    problems = []
    value_col = LOG_COLUMNS.index("metric_value_dev")
    date_col = LOG_COLUMNS.index("date")
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(LOG_COLUMNS):
            problems.append(f"{path.name}:{number}: {len(row)} columns, "
                            f"expected {len(LOG_COLUMNS)}")
            continue
        try:
            float(row[value_col])
        except ValueError:
            problems.append(f"{path.name}:{number}: metric_value_dev "
                            f"{row[value_col]!r} is not a number")
        try:
            dt.date.fromisoformat(row[date_col])
        except ValueError:
            problems.append(
                f"{path.name}:{number}: date {row[date_col]!r} is not YYYY-MM-DD")
    return problems[:20]


def check_no_raw_data(root: Path) -> list[str]:
    tracked = subprocess.run(["git", "ls-files", "data"], cwd=root, check=True,
                             capture_output=True, text=True).stdout.split()
    return [f"raw data must not be committed: {name}" for name in tracked
            if name.startswith("data/raw/") or name.lower().endswith(RAW_SUFFIXES)]


def check_block_diagrams(root: Path) -> list[str]:
    problems = []
    for config_path in sorted((root / "configs").rglob("*.yaml")):
        config = load_pipeline_config(config_path)
        dot = root / "report/figures" / f"{config.get('name', config_path.stem)}.dot"
        if dot.is_file() and dot.read_text(encoding="utf-8") != to_dot(config):
            problems.append(f"{dot.relative_to(root)} is out of date with "
                            f"{config_path.relative_to(root)}; "
                            "run python -m src.block_diagrams")
    return problems


def main() -> int:
    root = Path.cwd()
    checks = {
        "locked splits": check_splits,
        "experiment log": check_log,
        "no raw data": check_no_raw_data,
        "block diagrams": check_block_diagrams,
    }
    failed = False
    for name, check in checks.items():
        problems = check(root)
        print(f"{'FAIL' if problems else 'ok  '}  {name}")
        for problem in problems:
            print(f"      - {problem}")
        failed = failed or bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

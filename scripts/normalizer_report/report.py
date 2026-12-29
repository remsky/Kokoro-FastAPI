"""Report which English readings differ between two commits, as markdown."""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

INPUTS = Path(__file__).parent / "inputs"


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, stdout=subprocess.PIPE).stdout


def read_all(lines: list[str]) -> list[list[str]]:
    from api.src.services.text_processing.normalization import normalize_text
    from api.src.structures.schemas import NormalizationOptions

    def read(line: str, options: NormalizationOptions) -> str:
        try:
            return normalize_text(line, options)
        except Exception as e:
            return f"{type(e).__name__}: {e}"

    modes = [
        NormalizationOptions(),
        NormalizationOptions(unit_normalization=True),
    ]
    return [[read(line, options) for options in modes] for line in lines]


def readings_at(commit: str, lines: list[str]) -> list[list[str]]:
    with tempfile.TemporaryDirectory() as tree:
        with tarfile.open(fileobj=io.BytesIO(git("archive", commit, "api/src"))) as tar:
            tar.extractall(tree, filter="data")
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            input=json.dumps(lines),
            stdout=subprocess.PIPE,
            check=True,
            cwd=tree,
            env={**os.environ, "PYTHONPATH": tree, "PYTHONUTF8": "1"},
            encoding="utf-8",
        )
    return json.loads(result.stdout)


def cell(text: str) -> str:
    return re.sub(r"([\\`*_~|\[\]<>&$])", r"\\\1", text.replace("\n", " "))


def render(lines: list[str], before: list, after: list) -> str:
    rows = []
    changed = 0
    for line, old, new in zip(lines, before, after):
        default, units = zip(old, new)
        if old != new:
            changed += 1
        if default[0] != default[1]:
            rows.append((line, "", *default))
        if units[0] != units[1] and units != default:
            rows.append((line, "on", *units))

    report = [f"## Normalizer: {changed} of {len(lines)} lines read differently", ""]
    if rows:
        report += ["| Input | Units | Before | After |", "|---|---|---|---|"]
        report += [f"| {' | '.join(cell(value) for value in row)} |" for row in rows]
    return "\n".join(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/master")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.worker:
        json.dump(read_all(json.load(sys.stdin)), sys.stdout)
        return

    lines = [
        line
        for path in sorted(INPUTS.glob("*.txt"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base = git("merge-base", args.base, args.head).decode().strip()
    print(render(lines, readings_at(base, lines), readings_at(args.head, lines)))


if __name__ == "__main__":
    main()

"""Compare complete pytest -rA --continue-on-collection-errors logs by node ID.

Exit 0 for no regressions, 1 for missing tests or new failures, 2 for invalid input.
Only pass/fail/error summaries are accepted. Skips cannot establish coverage.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import sys


def parse(text):
  plain = re.sub(r"\x1b\[[0-9;]*m", "", text)
  parts = re.split(r"(?m)^=+ short test summary info =+[ \t]*$", plain)
  if len(parts) != 2:
    raise ValueError("expected one pytest short summary")
  lines = parts[1].strip().splitlines()
  footer = re.fullmatch(r"(.+) in \d+(?:\.\d+)?s(?: \([\d:]+\))?", lines.pop().strip(" =") if lines else "")
  if not footer or not lines:
    raise ValueError("empty or incomplete pytest summary")
  totals = {}
  for term in footer[1].split(", "):
    count = re.fullmatch(r"(\d+) (passed|failed|errors?|warnings?)", term)
    if not count or count[2].rstrip("s") in totals:
      raise ValueError(f"unsupported or duplicate count: {term}")
    totals[count[2].rstrip("s")] = int(count[1])
  totals.pop("warning", None)

  results = {}
  for line in lines:
    row = re.fullmatch(r"(PASSED|FAILED|ERROR) (.+?\.py)((?:::\w+)+(?:\[.*?\])?)?(?: - .+)?", line.strip())
    if not row or (not row[3] and row[1] != "ERROR"):
      raise ValueError(f"invalid summary row: {line[:120]}")
    path = re.sub(r"^(?:\.\.?/)+", "", row[2].replace("\\", "/"))
    path = re.sub(r"^.*/(?=iqpilot/selfdrive/controls/)", "", path)
    node = path + (row[3] or "")
    if node in results or "..." in node or "…" in node:
      raise ValueError(f"duplicate or truncated node: {node}")
    results[node] = row[1]
  if Counter(status.lower() for status in results.values()) != Counter(totals):
    raise ValueError("per-test outcomes disagree with pytest counts")
  return results


def compare(base, candidate):
  problems = []
  for node in sorted(base.keys() | candidate.keys()):
    old, new = base.get(node, "NEW"), candidate.get(node, "MISSING")
    if new != old and new != "PASSED":
      problems.append(f"{old} -> {new} {node}")
  return problems


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("baseline", type=Path)
  parser.add_argument("candidate", type=Path)
  args = parser.parse_args()
  logs = []
  for label, path in vars(args).items():
    try:
      results = parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
      parser.error(f"{label} {path}: {exc}")
    counts = Counter(results.values())
    print(f"{label}: {counts['PASSED']} passed, {counts['FAILED']} failed, {counts['ERROR']} errors")
    logs.append(results)
  problems = compare(*logs)
  print(f"{len(logs[1].keys() - logs[0].keys())} added, {len(problems)} regressions or missing")
  for item in problems:
    print(item, file=sys.stderr)
  return int(bool(problems))


if __name__ == "__main__":
  sys.exit(main())

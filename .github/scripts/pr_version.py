#!/usr/bin/env python3
"""Map a pull request title to a version bump."""

import re
import sys


def version_bump(title: str) -> str:
    match = re.fullmatch(
        r"(feat|fix|perf|refactor|docs|test|ci|build|chore)(?:\([a-zA-Z0-9_.-]+\))?(!)?: \S(?:.*\S)?",
        title,
    )
    if match is None:
        raise ValueError("Use a title like 'feat: add a task' or 'fix(train): correct a setting'")
    kind, breaking = match.groups()
    if breaking:
        return "major"
    if kind == "feat":
        return "minor"
    if kind in {"fix", "perf", "refactor"}:
        return "patch"
    return "none"


if __name__ == "__main__":
    try:
        print(version_bump(sys.argv[1]))
    except (ValueError, IndexError) as exc:
        print(f"Invalid PR title: {exc}", file=sys.stderr)
        sys.exit(1)

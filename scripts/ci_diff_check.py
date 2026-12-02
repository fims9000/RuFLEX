"""Check the net event diff; fail closed on missing or ambiguous Git history.

Push: before -> after (all pushed commits' net changes). A zero before
(new branch/first push) checks the entire after tree against the empty tree.
PR: unique merge-base(base SHA, head SHA) -> PR head, not the synthetic
merge commit or the base branch's unrelated changes. Missing objects,
shallow history and ambiguous merge bases are errors, not successful skips.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys


def git(*args: str, input_bytes: bytes | None = None) -> str:
    return subprocess.run(
        ["git", "--no-replace-objects", *args], input=input_bytes,
        stdout=subprocess.PIPE, check=True,
    ).stdout.decode("ascii").strip()


def sha(name: str) -> str:
    value = os.environ.get(name, "")
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"Missing or invalid 40-digit SHA: {name}")
    return value


def commit(value: str) -> str:
    if value == "0" * 40 or git("cat-file", "-t", value) != "commit":
        raise ValueError(f"Not a commit: {value}")
    return value


def main() -> int:
    try:
        event = os.environ.get("GITHUB_EVENT_NAME")
        if git("rev-parse", "--is-shallow-repository") != "false":
            raise ValueError("Shallow Git history; full checkout is required")
        checkout = commit(sha("GITHUB_SHA"))
        if git("rev-parse", "HEAD") != checkout:
            raise ValueError("Checkout HEAD does not match GITHUB_SHA")
        if event == "push":
            after = commit(sha("RUFLEX_PUSH_AFTER"))
            before = sha("RUFLEX_PUSH_BEFORE")
            if after != checkout:
                raise ValueError("Push after does not match checkout")
            if before == "0" * 40:
                start = git("hash-object", "-t", "tree", "-w", "--stdin", input_bytes=b"")
                mode = "push-empty-tree"
            else:
                start = commit(before)
                mode = "push-before-after"
            end = after
        elif event == "pull_request":
            base = commit(sha("RUFLEX_PR_BASE"))
            end = commit(sha("RUFLEX_PR_HEAD"))
            bases = git("merge-base", "--all", base, end).splitlines()
            if len(bases) != 1:
                raise ValueError("Expected exactly one PR merge-base")
            start = commit(bases[0])
            mode = "pr-merge-base-head"
        else:
            raise ValueError("Unsupported GitHub event")
        print(f"range {mode}: {start} {end}", flush=True)
        result = subprocess.run([
            "git", "--no-replace-objects", "diff", "--no-ext-diff",
            "--no-textconv", "--check", start, end, "--",
        ])
        print(f"git diff --check exit={result.returncode}", flush=True)
        return result.returncode
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"diff-check range error: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

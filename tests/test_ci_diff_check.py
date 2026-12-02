"""Small, isolated Git histories for the CI whitespace gate (no network)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci_diff_check.py"
ZERO = "0" * 40
MISSING = "f" * 40
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


class History:
    def __init__(self, root: Path):
        self.root = root
        self.repo = root / "repo"
        self.repo.mkdir()
        self.env = {k: v for k, v in os.environ.items()
                    if not k.upper().startswith("GIT_")}
        config = root / "empty.gitconfig"
        config.write_bytes(b"")
        self.env.update(GIT_CONFIG_GLOBAL=str(config), GIT_CONFIG_NOSYSTEM="1",
                        GIT_TERMINAL_PROMPT="0", GIT_AUTHOR_NAME="Fixture",
                        GIT_AUTHOR_EMAIL="fixture@example.invalid",
                        GIT_COMMITTER_NAME="Fixture", GIT_COMMITTER_EMAIL="fixture@example.invalid")
        self.git("init", "-q", "-b", "main", "--template=")
        self.git("config", "core.autocrlf", "false")
        self.git("config", "commit.gpgsign", "false")

    def run(self, *args, cwd=None, env=None):
        result = subprocess.run(args, cwd=cwd or self.repo, env=env or self.env,
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=30)
        print(f"{args[0]} {' '.join(map(str, args[1:]))} -> {result.returncode}")
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="")
        return result

    def git(self, *args, cwd=None):
        result = self.run("git", *args, cwd=cwd)
        result.check_returncode()
        return result.stdout.strip()

    def add(self, name, data=b"clean\n"):
        (self.repo / name).write_bytes(data)
        self.git("add", "--", name)
        self.git("commit", "-qm", name)
        return self.git("rev-parse", "HEAD")

    def clone_shallow(self):
        target = self.root / "shallow"
        self.git("clone", "-q", "--depth", "1", "--no-local", str(self.repo), str(target))
        return target

    def check(self, event, *, before="", after="", base="", head="", cwd=None, checkout=None):
        env = dict(self.env, GITHUB_EVENT_NAME=event,
                   GITHUB_SHA=checkout or self.git("rev-parse", "HEAD", cwd=cwd),
                   RUFLEX_PUSH_BEFORE=before, RUFLEX_PUSH_AFTER=after,
                   RUFLEX_PR_BASE=base, RUFLEX_PR_HEAD=head)
        return self.run(sys.executable, "-B", str(SCRIPT), cwd=cwd, env=env)


class DiffCheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ruf-ci-")
        self.addCleanup(temp.cleanup)
        self.h = History(Path(temp.name))

    def expect(self, result, code, mode=None, start=None, end=None):
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        if mode is not None:
            self.assertIn(f"range {mode}: {start} {end}", result.stdout)
            self.assertIn(f"git diff --check exit={code}", result.stdout)
        else:
            self.assertIn("diff-check range error:", result.stderr)
            self.assertNotIn("range ", result.stdout)

    def test_shallow_rejected_and_full_history_passes(self):
        a = self.h.add("one")
        b = self.h.add("two")
        shallow = self.h.clone_shallow()
        self.assertNotEqual(self.h.run("git", "diff", "--check", "HEAD^", "HEAD", cwd=shallow).returncode, 0)
        self.expect(self.h.check("push", before=a, after=b, cwd=shallow), 1)
        self.expect(self.h.check("push", before=a, after=b), 0, "push-before-after", a, b)

    def test_single_clean_push(self):
        a = self.h.add("one")
        b = self.h.add("two")
        self.expect(self.h.check("push", before=a, after=b), 0, "push-before-after", a, b)

    def test_multiple_clean_push(self):
        a = self.h.add("one")
        self.h.add("two")
        c = self.h.add("three")
        self.expect(self.h.check("push", before=a, after=c), 0, "push-before-after", a, c)

    def test_multiple_push_whitespace_in_earlier_commit(self):
        a = self.h.add("one")
        self.h.add("bad", b"bad \n")
        c = self.h.add("three")
        self.expect(self.h.check("push", before=a, after=c), 2, "push-before-after", a, c)

    def test_single_push_whitespace(self):
        a = self.h.add("one")
        b = self.h.add("bad", b"bad \n")
        self.expect(self.h.check("push", before=a, after=b), 2, "push-before-after", a, b)

    def test_net_diff_not_each_intermediate_commit(self):
        a = self.h.add("one")
        self.h.add("bad", b"bad \n")
        c = self.h.add("bad", b"fixed\n")
        self.expect(self.h.check("push", before=a, after=c), 0, "push-before-after", a, c)

    def test_initial_push(self):
        a = self.h.add("one")
        self.expect(self.h.check("push", before=ZERO, after=a), 0, "push-empty-tree", EMPTY_TREE, a)

    def test_new_branch_zero_before_checks_entire_snapshot(self):
        self.h.add("bad", b"bad \n")
        b = self.h.add("two")
        self.expect(self.h.check("push", before=ZERO, after=b), 2, "push-empty-tree", EMPTY_TREE, b)

    def test_missing_push_base(self):
        a = self.h.add("one")
        self.expect(self.h.check("push", before=MISSING, after=a), 1)

    def test_invalid_sha_and_wrong_checkout(self):
        a = self.h.add("one")
        b = self.h.add("two")
        self.expect(self.h.check("push", before="--help", after=b), 1)
        self.expect(self.h.check("push", before=a, after=a), 1)
        self.expect(self.h.check("push", before=a, after=b, checkout=a), 1)

    def pr(self, bad=False):
        common = self.h.add("common")
        self.h.git("switch", "-qc", "feature")
        head = self.h.add("feature", b"bad \n" if bad else b"clean\n")
        self.h.git("switch", "-q", "main")
        base = self.h.add("base-only", b"unrelated bad \n")
        self.h.git("merge", "-q", "--no-ff", "-m", "synthetic PR merge", "feature")
        return common, base, head

    def test_pr_diverged_base_whitespace_is_not_pr_change(self):
        common, base, head = self.pr()
        self.expect(self.h.check("pull_request", base=base, head=head), 0,
                    "pr-merge-base-head", common, head)

    def test_pr_whitespace(self):
        common, base, head = self.pr(bad=True)
        self.expect(self.h.check("pull_request", base=base, head=head), 2,
                    "pr-merge-base-head", common, head)

    def test_missing_pr_base(self):
        _, _, head = self.pr()
        self.expect(self.h.check("pull_request", base=MISSING, head=head), 1)

    def test_pr_unrelated_history(self):
        base = self.h.add("one")
        self.h.git("switch", "--orphan", "unrelated")
        head = self.h.add("other")
        self.expect(self.h.check("pull_request", base=base, head=head), 1)


def reproduce_legacy():
    """RED: the audited workflow's exact Git command on small repositories."""
    with tempfile.TemporaryDirectory(prefix="ruf-red-") as temp:
        h = History(Path(temp))
        a = h.add("one")
        b = h.add("bad", b"bad \n")
        c = h.add("three")
        shallow = h.clone_shallow()
        print(f"legacy shallow: missing parent of {c}")
        shallow_result = h.run("git", "diff", "--check", "HEAD^", "HEAD", cwd=shallow)
        print(f"legacy multi-commit: intended {a} {c}; actual {b} {c}")
        legacy = h.run("git", "diff", "--check", "HEAD^", "HEAD")
        correct = h.run("git", "diff", "--check", a, c, "--")
        if shallow_result.returncode != 128 or legacy.returncode != 0 or correct.returncode != 2:
            raise RuntimeError("Legacy RED did not reproduce both expected defects")
        print("RED reproduced: shallow exit 128; multi-push false green 0 vs correct 2")


if __name__ == "__main__":
    if sys.argv[1:] == ["--legacy"]:
        reproduce_legacy()
    else:
        unittest.main()

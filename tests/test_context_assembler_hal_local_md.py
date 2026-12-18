"""Tests for ~/.hal/HAL.local.md in the context assembler's instruction chain.

GRIP's 2026-12-09 instruction-load plan (step 12) needs a gitignored,
machine-local file HAL can read without touching its tracked HAL.md or
CLAUDE.md, so a generated instruction kernel can live there later. This
proves the chain reads it in the right position — directly after the global
HAL.md, before the global CLAUDE.md fallback (HAL.md's own "HAL.md Standard"
section documents that order) — that an absent file changes nothing, and
that the file is actually gitignored.
"""
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib.hal.context_assembler import ContextAssembler

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _chain_for(hal_home: str, project_dir: str) -> list[str]:
    # _HAL_HOME is fixed at import time (lib/hal/home.py), so a test must
    # patch the module attribute directly rather than set the env var.
    with patch("lib.hal.context_assembler._HAL_HOME", hal_home):
        return ContextAssembler(project_dir=project_dir)._load_claude_md_chain()


class TestHalLocalMdChainPosition(unittest.TestCase):

    def test_hal_local_md_is_read_between_hal_md_and_claude_md(self):
        with TemporaryDirectory() as project_dir, TemporaryDirectory() as hal_home:
            Path(hal_home, "HAL.md").write_text("GLOBAL-HAL-MD-MARKER", encoding="utf-8")
            Path(hal_home, "HAL.local.md").write_text("LOCAL-MD-MARKER", encoding="utf-8")
            Path(hal_home, "CLAUDE.md").write_text("GLOBAL-CLAUDE-MD-MARKER", encoding="utf-8")
            chain = _chain_for(hal_home, project_dir)

        self.assertEqual(
            chain,
            ["GLOBAL-HAL-MD-MARKER", "LOCAL-MD-MARKER", "GLOBAL-CLAUDE-MD-MARKER"],
        )

    def test_absent_hal_local_md_changes_nothing(self):
        with TemporaryDirectory() as project_dir, TemporaryDirectory() as hal_home:
            Path(hal_home, "HAL.md").write_text("GLOBAL-HAL-MD-MARKER", encoding="utf-8")
            Path(hal_home, "CLAUDE.md").write_text("GLOBAL-CLAUDE-MD-MARKER", encoding="utf-8")
            # No HAL.local.md written — the chain must be exactly what it was
            # before this feature existed.
            chain = _chain_for(hal_home, project_dir)

        self.assertEqual(chain, ["GLOBAL-HAL-MD-MARKER", "GLOBAL-CLAUDE-MD-MARKER"])


class TestHalLocalMdGitignored(unittest.TestCase):

    def test_hal_local_md_is_gitignored(self):
        result = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "check-ignore", "-q", "HAL.local.md"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(
            result.returncode, 0,
            "expected HAL.local.md to be gitignored at the repo root",
        )


if __name__ == "__main__":
    unittest.main()

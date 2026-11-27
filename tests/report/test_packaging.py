"""The skill and the plugin manifests stay consistent with each other and with the CLI's exit codes."""

from __future__ import annotations

import json
import re
from pathlib import Path

from plan_your_dreams.core import cli

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "plan-your-dreams" / "SKILL.md"


def _frontmatter(text: str) -> dict[str, str]:
    block = re.match(r"---\n(.*?)\n---\n", text, re.S).group(1)
    return dict(line.split(": ", 1) for line in block.splitlines())


def test_skill_frontmatter_and_name_match_its_folder() -> None:
    fm = _frontmatter(SKILL.read_text(encoding="utf-8"))
    assert fm["name"] == SKILL.parent.name and len(fm["description"]) > 40


def test_skill_covers_every_exit_code_the_cli_defines() -> None:
    text = SKILL.read_text(encoding="utf-8")
    rows = {c for row in re.findall(r"^\| ([\d, ]+) \|", text, re.M) for c in re.findall(r"\d", row)}
    assert rows == {str(c) for c in range(9)}  # 0 to 8, each in the table
    assert (cli.OK, cli.UNEXPECTED, cli.USAGE, cli.PENDING, cli.BUDGET) == (0, 1, 2, 3, 4)  # the table's meaning
    assert (cli.INVALID, cli.MISSING, cli.EDITED, cli.PAUSED) == (5, 6, 7, 8)


def test_skill_names_only_commands_that_exist() -> None:
    sub = {a for a in cli.build_parser()._subparsers._group_actions[0].choices}
    used = set(re.findall(r"`dreams (\w+)", SKILL.read_text(encoding="utf-8")))
    assert used <= sub, used - sub


def test_manifests_agree() -> None:
    claude = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    codex = json.loads((ROOT / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert claude["name"] == codex["name"] == market["plugins"][0]["name"] == "plan-your-dreams"
    assert claude["version"] == codex["version"]
    assert market["plugins"][0]["source"] == "./" and codex["skills"] == "./skills/"
    assert (ROOT / "skills" / "plan-your-dreams" / "SKILL.md").exists()

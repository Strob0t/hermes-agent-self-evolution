"""The GEPA proposer gets a hard length limit derived from the skill body."""

import importlib
import logging

import dspy
from click.testing import CliRunner

from evolution.core.config import EvolutionConfig
from evolution.skills.skill_module import load_skill
from tests.skills.test_model_configuration import provider  # noqa: F401  (pytest fixture)
from tests.skills.test_style_rules import _capture_gepa

module = importlib.import_module("evolution.skills.evolve_skill")


def _fake_skill(body: str) -> dict:
    frontmatter = "name: demo\ndescription: Demo"
    raw = f"---\n{frontmatter}\n---\n\n{body}\n"
    return {"frontmatter": frontmatter, "body": body, "raw": raw}


def test_max_chars_from_body_and_budget(monkeypatch, capsys):
    monkeypatch.delenv("EVOLUTION_MAX_PROMPT_GROWTH", raising=False)
    monkeypatch.setenv("EVOLUTION_PROPOSER_GROWTH_BUDGET", "0.15")
    skill = _fake_skill("x" * 1000)
    assert module._proposer_max_chars(skill, EvolutionConfig(hermes_agent_path=None)) == 1150
    out = capsys.readouterr().out
    assert "Proposer max_chars: 1150 (body 1000, budget +15%)" in out
    assert "⚠" not in out


def test_budget_not_below_growth_limit_warns(monkeypatch, capsys):
    monkeypatch.setenv("EVOLUTION_MAX_PROMPT_GROWTH", "0.2")
    monkeypatch.setenv("EVOLUTION_PROPOSER_GROWTH_BUDGET", "0.25")
    skill = _fake_skill("x" * 1000)
    assert module._proposer_max_chars(skill, EvolutionConfig(hermes_agent_path=None)) == 1250
    out = capsys.readouterr().out
    assert "proposer_growth_budget 0.25 >= max_prompt_growth 0.2" in out
    assert "exceeds max_prompt_growth" in out


def test_cli_builds_proposer_with_max_chars(provider, monkeypatch):
    requests, args, root = provider
    monkeypatch.delenv("EVOLUTION_STYLE_RULES_FILES", raising=False)
    monkeypatch.delenv("EVOLUTION_MAX_PROMPT_GROWTH", raising=False)
    monkeypatch.setenv("EVOLUTION_PROPOSER_GROWTH_BUDGET", "0.15")
    body_len = len(load_skill(root / "SKILL.md")["body"])
    expected = int(body_len * 1.15)
    seen = _capture_gepa(monkeypatch)
    result = CliRunner().invoke(module.main, args)
    assert result.exit_code == 0, result.output
    proposer = seen["instruction_proposer"]
    assert isinstance(proposer, dspy.teleprompt.gepa.InstructionProposer)
    assert proposer.max_chars == expected
    assert proposer.additional_instructions is None
    assert f"Proposer max_chars: {expected} (body {body_len}, budget +15%)" in result.output


def test_over_limit_proposal_does_not_stop_run(provider, monkeypatch, caplog):
    """Real GEPA run: every proposal is longer than max_chars and is skipped."""
    requests, args, root = provider
    monkeypatch.delenv("EVOLUTION_STYLE_RULES_FILES", raising=False)
    monkeypatch.setenv("EVOLUTION_PROPOSER_GROWTH_BUDGET", "0")
    skill = root / "SKILL.md"
    skill.write_text("---\nname: demo\ndescription: Demo\n---\n\n# Demo\nAnswer.\n")
    caplog.set_level(logging.INFO)
    result = CliRunner().invoke(module.main, args)
    assert result.exit_code == 0, result.output
    assert "Proposer max_chars: 14 (body 14, budget +0%)" in result.output
    assert any(r["model"] == "optimizer-local" for r in requests)
    assert any("shortened_instruction" in str(r["messages"]) for r in requests)
    assert "Per-task reflection failed: 1 validation error" in caplog.text
    assert skill.read_text() == "---\nname: demo\ndescription: Demo\n---\n\n# Demo\nAnswer.\n"

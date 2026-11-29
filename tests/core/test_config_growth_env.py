"""Env parsing for the growth limit and the proposer growth budget."""

import pytest

from evolution.core.config import EvolutionConfig

ENVS = ("EVOLUTION_MAX_PROMPT_GROWTH", "EVOLUTION_PROPOSER_GROWTH_BUDGET")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)


def test_defaults():
    config = EvolutionConfig(hermes_agent_path=None)
    assert config.max_prompt_growth == 0.2
    assert config.proposer_growth_budget == 0.15


def test_valid_values(monkeypatch):
    monkeypatch.setenv("EVOLUTION_MAX_PROMPT_GROWTH", "0.3")
    monkeypatch.setenv("EVOLUTION_PROPOSER_GROWTH_BUDGET", " 0.1 ")
    config = EvolutionConfig(hermes_agent_path=None)
    assert config.max_prompt_growth == 0.3
    assert config.proposer_growth_budget == 0.1


def test_empty_value_uses_default(monkeypatch):
    monkeypatch.setenv("EVOLUTION_PROPOSER_GROWTH_BUDGET", "")
    assert EvolutionConfig(hermes_agent_path=None).proposer_growth_budget == 0.15


@pytest.mark.parametrize("name", ENVS)
@pytest.mark.parametrize("raw", ["abc", "-0.1", "nan", "inf"])
def test_invalid_values_raise(monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        EvolutionConfig(hermes_agent_path=None)

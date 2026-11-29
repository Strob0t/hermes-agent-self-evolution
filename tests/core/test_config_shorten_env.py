"""Env parsing for the shorten loop settings."""

import pytest

from evolution.core.config import EvolutionConfig

ATTEMPTS = "EVOLUTION_SHORTEN_ATTEMPTS"
RATIO = "EVOLUTION_SHORTEN_TARGET_RATIO"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (ATTEMPTS, RATIO):
        monkeypatch.delenv(name, raising=False)


def test_defaults():
    config = EvolutionConfig(hermes_agent_path=None)
    assert config.shorten_attempts == 3
    assert config.shorten_target_ratio == 0.85


def test_valid_values(monkeypatch):
    monkeypatch.setenv(ATTEMPTS, " 5 ")
    monkeypatch.setenv(RATIO, "0.5")
    config = EvolutionConfig(hermes_agent_path=None)
    assert config.shorten_attempts == 5
    assert config.shorten_target_ratio == 0.5


def test_empty_values_use_default(monkeypatch):
    monkeypatch.setenv(ATTEMPTS, "")
    monkeypatch.setenv(RATIO, "")
    config = EvolutionConfig(hermes_agent_path=None)
    assert (config.shorten_attempts, config.shorten_target_ratio) == (3, 0.85)


@pytest.mark.parametrize("raw", ["abc", "0", "-1", "1.5"])
def test_invalid_attempts_raise(monkeypatch, raw):
    monkeypatch.setenv(ATTEMPTS, raw)
    with pytest.raises(ValueError, match=ATTEMPTS):
        EvolutionConfig(hermes_agent_path=None)


@pytest.mark.parametrize("raw", ["abc", "0.49", "1.01", "nan", "inf"])
def test_invalid_ratio_raises(monkeypatch, raw):
    monkeypatch.setenv(RATIO, raw)
    with pytest.raises(ValueError, match=RATIO):
        EvolutionConfig(hermes_agent_path=None)

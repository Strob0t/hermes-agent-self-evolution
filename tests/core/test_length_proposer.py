"""Bounded shorten loop of the length-bounded proposer. No LM call."""

import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evolution.core.length_proposer import LengthBoundedInstructionProposer

MAX_CHARS = 100


class FakeCompress:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, instruction, length_limit):
        self.calls.append((instruction, length_limit))
        return SimpleNamespace(shortened_instruction=self.outputs[len(self.calls) - 1])


def _proposer(*outputs, **kwargs):
    proposer = LengthBoundedInstructionProposer(max_chars=MAX_CHARS, **kwargs)
    proposer.compress = FakeCompress(*outputs)
    return proposer


def test_valid_draft_needs_no_compress():
    proposer = _proposer()
    assert proposer._enforce_length("short") == "short"
    assert proposer.compress.calls == []


def test_accepted_on_attempt_2(caplog):
    caplog.set_level(logging.INFO)
    proposer = _proposer("y" * 120, "z" * 80)
    assert proposer._enforce_length("x" * 150) == "z" * 80
    assert len(proposer.compress.calls) == 2
    assert proposer.compress.calls[1][0] == "y" * 120
    assert "shorten attempt 1: 150 -> 120 chars (limit 100)" in caplog.text
    assert "shorten attempt 2: 120 -> 80 chars (limit 100)" in caplog.text


def test_accepted_on_attempt_3():
    proposer = _proposer("y" * 130, "y" * 110, "z" * 90)
    assert proposer._enforce_length("x" * 150) == "z" * 90
    assert len(proposer.compress.calls) == 3


def test_still_too_long_raises_after_3_attempts():
    proposer = _proposer("y" * 130, "y" * 120, "y" * 110)
    with pytest.raises(ValidationError):
        proposer._enforce_length("x" * 150)
    assert len(proposer.compress.calls) == 3


def test_longer_result_is_not_used_as_next_input():
    proposer = _proposer("y" * 200, "z" * 90)
    assert proposer._enforce_length("x" * 150) == "z" * 90
    assert proposer.compress.calls[1][0] == "x" * 150


def test_length_limit_text_has_length_limit_and_target():
    proposer = _proposer("z" * 90)
    proposer._enforce_length("x" * 150)
    instruction, text = proposer.compress.calls[0]
    assert instruction == "x" * 150
    assert "150 characters" in text
    assert "hard limit is 100 characters" in text
    assert "at most 85 characters" in text
    assert "at least 65 characters" in text


def test_custom_attempts_and_ratio():
    proposer = _proposer("y" * 130, "y" * 120, "y" * 110, "y" * 105, "z" * 50,
                         max_shorten_attempts=5, shorten_target_ratio=0.5)
    assert proposer._enforce_length("x" * 150) == "z" * 50
    assert "at most 50 characters" in proposer.compress.calls[0][1]
    assert len(proposer.compress.calls) == 5


@pytest.mark.parametrize("kwargs", [{"max_shorten_attempts": 0}, {"shorten_target_ratio": 0.4},
                                    {"shorten_target_ratio": 1.1}])
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        LengthBoundedInstructionProposer(max_chars=MAX_CHARS, **kwargs)

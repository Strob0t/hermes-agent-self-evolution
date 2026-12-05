"""Bounded shorten loop of the length-bounded proposer. No LM call."""

import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evolution.core.length_proposer import LengthBoundedInstructionProposer

MAX_CHARS = 100
LOGGER = "evolution.core.length_proposer"


@pytest.fixture(autouse=True)
def _propagate_evolution_logs(monkeypatch):
    # main() sets propagate False on "evolution"; caplog listens on the root logger.
    monkeypatch.setattr(logging.getLogger("evolution"), "propagate", True)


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
    assert "shorten attempt 1/3: 150 -> 120 chars (limit 100, target 85) result=still_too_long" in caplog.text
    assert "shorten attempt 2/3: 120 -> 80 chars (limit 100, target 70) result=accepted" in caplog.text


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
                                    {"shorten_target_ratio": 1.1}, {"shorten_ratio_step": -0.01},
                                    {"shorten_ratio_step": 0.31}])
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        LengthBoundedInstructionProposer(max_chars=MAX_CHARS, **kwargs)


def _messages(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


def test_log_reasons_grew_unchanged_still_too_long_and_failed(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    proposer = _proposer("y" * 200, "x" * 150, "y" * 120)
    with pytest.raises(ValidationError):
        proposer._enforce_length("x" * 150)
    assert _messages(caplog) == [
        "shorten start: draft 150 chars (limit 100, target 85)",
        "shorten attempt 1/3: 150 -> 200 chars (limit 100, target 85) result=grew",
        "shorten attempt 2/3: 150 -> 150 chars (limit 100, target 70) result=unchanged",
        "shorten attempt 3/3: 150 -> 120 chars (limit 100, target 55) result=still_too_long",
        "shorten failed: best 120 chars after 3 attempts (limit 100)",
    ]


def test_log_accepted_has_no_failed_line(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    proposer = _proposer("z" * 90)
    assert proposer._enforce_length("x" * 150) == "z" * 90
    assert _messages(caplog) == [
        "shorten start: draft 150 chars (limit 100, target 85)",
        "shorten attempt 1/3: 150 -> 90 chars (limit 100, target 85) result=accepted",
    ]


def test_log_valid_draft_has_no_shorten_lines(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    _proposer()._enforce_length("short")
    assert _messages(caplog) == []


def test_log_skipped_without_compress(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    proposer = _proposer()
    proposer.compress = None
    with pytest.raises(ValidationError):
        proposer._enforce_length("x" * 150)
    assert _messages(caplog) == ["shorten skipped: no compress module"]


def test_targets_drop_per_attempt_and_later_requests_are_stricter():
    proposer = _proposer("y" * 130, "y" * 120, "y" * 110)
    with pytest.raises(ValidationError):
        proposer._enforce_length("x" * 150)
    texts = [text for _, text in proposer.compress.calls]
    assert f"at most {int(MAX_CHARS * 0.85)} characters" in texts[0]
    assert "compact list" not in texts[0]
    assert f"at most {int(MAX_CHARS * 0.70)} characters" in texts[1]
    assert "previous attempt removed only 20 characters" in texts[1]
    assert "not enough" in texts[1]
    assert "hard limit is 100 characters" in texts[1]
    assert "compact list" in texts[1]
    assert "merge rules that say the same thing" in texts[1]
    assert "drop all examples and explanations" in texts[1]
    assert "keep every distinct rule" in texts[1]
    assert f"at most {int(MAX_CHARS * 0.55)} characters" in texts[2]
    assert "previous attempt removed only 10 characters" in texts[2]


def test_target_ratio_never_below_half():
    proposer = _proposer(*(["y" * 120] * 6), max_shorten_attempts=6)
    with pytest.raises(ValidationError):
        proposer._enforce_length("x" * 150)
    targets = [proposer._target(k) for k in range(1, 7)]
    assert targets == [85, 70, 55, 50, 50, 50]
    for text in [text for _, text in proposer.compress.calls][3:]:
        assert "at most 50 characters" in text


def test_zero_ratio_step_keeps_target():
    proposer = _proposer("y" * 130, "y" * 120, "y" * 110, shorten_ratio_step=0.0)
    with pytest.raises(ValidationError):
        proposer._enforce_length("x" * 150)
    assert all("at most 85 characters" in text for _, text in proposer.compress.calls)

"""main() makes INFO lines of the "evolution" logger visible on stderr."""

import importlib
import logging
import sys

from click.testing import CliRunner

module = importlib.import_module("evolution.skills.evolve_skill")


def test_main_handler_shows_length_proposer_info(monkeypatch, capsys):
    log = logging.getLogger("evolution")
    monkeypatch.setattr(log, "handlers", [])
    root_handlers = list(logging.getLogger().handlers)
    dspy_handlers = list(logging.getLogger("dspy").handlers)
    monkeypatch.setattr(module, "evolve", lambda **kw: None)
    result = CliRunner().invoke(module.main, ["--skill", "demo"])
    assert result.exit_code == 0, result.output
    assert len(log.handlers) == 1 and isinstance(log.handlers[0], logging.StreamHandler)
    assert log.handlers[0].level == logging.INFO
    assert log.propagate is False
    assert logging.getLogger().handlers == root_handlers
    assert logging.getLogger("dspy").handlers == dspy_handlers

    # Bind the handler to the stderr that capsys captures, like a real CLI run.
    log.handlers[0].setStream(sys.stderr)
    logging.getLogger("evolution.core.length_proposer").info("shorten start: draft %d chars", 150)
    err = capsys.readouterr().err
    assert "INFO evolution.core.length_proposer: shorten start: draft 150 chars" in err


def test_setup_keeps_existing_handler(monkeypatch):
    log = logging.getLogger("evolution")
    existing = logging.NullHandler()
    monkeypatch.setattr(log, "handlers", [existing])
    module._setup_evolution_logging()
    assert log.handlers == [existing]

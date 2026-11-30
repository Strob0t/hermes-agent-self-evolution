"""--eval-only and --candidate-path: holdout scoring without any optimizer. No LM call."""

import hashlib
import importlib
import json
from types import SimpleNamespace

import dspy
import pytest
from click.testing import CliRunner

from evolution.core.dataset_builder import EvalDataset, EvalExample

module = importlib.import_module("evolution.skills.evolve_skill")

BASELINE = "---\nname: demo\ndescription: Demo skill\n---\n\n# Demo\nAnswer the task accurately and directly.\n"
CANDIDATE = "---\nname: demo\ndescription: Demo skill\n---\n\n# Demo\nAnswer the task correctly and directly.\n"


class _FakeSkillModule:
    calls: list = []

    def __init__(self, skill_text):
        self.skill_text = skill_text

    def __call__(self, task_input):
        _FakeSkillModule.calls.append((self.skill_text, task_input))
        return dspy.Prediction(output=f"answer {task_input}", skill_text=self.skill_text)


class _FakeJudge:
    def __init__(self, config):
        pass

    def score(self, task_input, expected_behavior, agent_output, skill_text):
        composite = 0.9 if "correctly" in skill_text else 0.6
        return SimpleNamespace(composite=composite, feedback="")


def _no_optimizer(*args, **kwargs):
    raise AssertionError("optimizer must not be constructed in eval-only mode")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    _FakeSkillModule.calls = []
    monkeypatch.chdir(tmp_path)
    made = []
    monkeypatch.setattr(module, "make_lm", lambda model: made.append(model) or object())
    monkeypatch.setattr(module.dspy, "configure", lambda **kw: None)
    monkeypatch.setattr(module, "SkillModule", _FakeSkillModule)
    monkeypatch.setattr(module, "LLMJudge", _FakeJudge)
    monkeypatch.setattr(module.dspy, "GEPA", _no_optimizer)
    monkeypatch.setattr(module.dspy, "MIPROv2", _no_optimizer)
    skill = tmp_path / "SKILL.md"
    skill.write_text(BASELINE)
    holdout = [EvalExample(task_input=f"h{i}", expected_behavior="Explain") for i in range(3)]
    example = EvalExample(task_input="t", expected_behavior="Explain")
    dataset = tmp_path / "dataset"
    EvalDataset(train=[example], val=[example], holdout=holdout).save(dataset)
    kwargs = dict(skill_name="demo", skill_path=str(skill), hermes_repo=str(tmp_path),
                  eval_source="golden", dataset_path=str(dataset), eval_only=True)
    return tmp_path, kwargs, made


def _metrics(root):
    out = next((root / "output").rglob("metrics.json")).parent
    return json.loads((out / "metrics.json").read_text()), out


def test_eval_only_without_candidate_scores_baseline_once(setup, monkeypatch):
    root, kwargs, made = setup
    monkeypatch.setattr(module, "_evaluate_holdout", _no_optimizer)
    module.evolve(optimizer_model="openai/opt", eval_model="openai/eval", **kwargs)
    metrics, out = _metrics(root)
    assert made == ["openai/eval"]
    assert [task for _, task in _FakeSkillModule.calls] == ["h0", "h1", "h2"]
    assert metrics["mode"] == "eval-only"
    assert metrics["improvement"] == 0.0
    assert metrics["baseline_score"] == metrics["evolved_score"]
    assert metrics["applied"] is False
    assert metrics["candidate_path"] is None and metrics["candidate_sha256"] is None
    assert (out / "evolved_skill.md").read_text() == BASELINE


def test_eval_only_with_candidate_scores_both(setup, capsys):
    root, kwargs, made = setup
    cand = root / "cand.md"
    cand.write_text(CANDIDATE)
    module.evolve(candidate_path=str(cand), optimizer_model="openai/opt", eval_model="openai/eval", **kwargs)
    metrics, out = _metrics(root)
    assert made == ["openai/eval"]
    texts = {text for text, _ in _FakeSkillModule.calls}
    assert len(texts) == 2 and len(_FakeSkillModule.calls) == 6
    assert (out / "evolved_skill.md").read_text() == CANDIDATE
    assert metrics["candidate_sha256"] == hashlib.sha256(cand.read_bytes()).hexdigest()
    assert metrics["candidate_path"] == str(cand.resolve())
    assert metrics["mode"] == "eval-only" and metrics["applied"] is False
    assert metrics["improvement"] == pytest.approx(0.3)
    printed = capsys.readouterr().out
    assert "Mode: eval-only (no optimization)" in printed
    assert f"sha256={metrics['candidate_sha256']}" in printed


def test_optimize_mode_metrics_keys(setup, monkeypatch):
    root, kwargs, _ = setup
    kwargs["eval_only"] = False

    class _Gepa:
        def __init__(self, **kw):
            pass

        def compile(self, student, **kw):
            return student

    monkeypatch.setattr(module.dspy, "GEPA", _Gepa)
    module.evolve(iterations=0, **kwargs)
    metrics, _ = _metrics(root)
    assert metrics["mode"] == "optimize"
    assert metrics["candidate_path"] is None and metrics["candidate_sha256"] is None


@pytest.mark.parametrize("extra, message", [
    (["--eval-only", "--apply"], "--eval-only cannot be used with --apply"),
    (["--candidate-path", "{cand}"], "--candidate-path needs --eval-only"),
    (["--eval-only", "--candidate-path", "{missing}"], "--candidate-path file not found"),
])
def test_cli_usage_errors(tmp_path, monkeypatch, extra, message):
    cand = tmp_path / "cand.md"
    cand.write_text(CANDIDATE)
    monkeypatch.setattr(module, "evolve", _no_optimizer)
    args = [a.format(cand=cand, missing=tmp_path / "missing.md") for a in extra]
    result = CliRunner().invoke(module.main, ["--skill", "demo", *args])
    assert result.exit_code == 2
    assert message in result.output


def test_cli_forwards_eval_only_and_candidate(tmp_path, monkeypatch):
    cand = tmp_path / "cand.md"
    cand.write_text(CANDIDATE)
    seen = {}
    monkeypatch.setattr(module, "evolve", lambda **kw: seen.update(kw))
    result = CliRunner().invoke(module.main, ["--skill", "demo", "--eval-only", "--candidate-path", str(cand)])
    assert result.exit_code == 0, result.output
    assert seen["eval_only"] is True and seen["candidate_path"] == str(cand)

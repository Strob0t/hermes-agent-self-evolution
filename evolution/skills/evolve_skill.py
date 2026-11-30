"""Evolve a Hermes Agent skill using DSPy + GEPA.

Usage:
    python -m evolution.skills.evolve_skill --skill github-code-review --iterations 10
    python -m evolution.skills.evolve_skill --skill arxiv --eval-source golden --dataset datasets/skills/arxiv/
"""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional

import click
import dspy
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evolution.core.lm import make_lm
from evolution.core.config import EvolutionConfig, resolve_hermes_agent_path
from evolution.core.dataset_builder import SyntheticDatasetBuilder, EvalDataset, GoldenDatasetLoader
from evolution.core.external_importers import build_dataset_from_external
from evolution.core.fitness import LLMJudge
from evolution.core.constraints import ConstraintValidator
from evolution.skills.skill_module import (
    SkillModule,
    load_skill,
    find_skill,
    reassemble_skill,
)

console = Console()


def _apply_evolved(source: Path, baseline: str, evolved: str) -> bool:
    """Replace an unchanged source skill under an exclusive per-skill lock."""
    body = evolved.split("---", 2)[-1].strip() if evolved.startswith("---") else evolved.strip()
    if not body:
        raise ValueError("refusing to apply evolved skill with empty body")
    if not re.search(r"^name:\s*\S+", evolved, re.M) or not re.search(r"^description:\s*\S+", evolved, re.M):
        raise ValueError("refusing to apply evolved skill without name and description")
    lock = source.with_name(f".{source.name}.evolution.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"source is already being evolved: {source}") from exc
    tmp_name = None
    try:
        os.close(fd)
        if source.read_text(encoding="utf-8") != baseline:
            raise RuntimeError(f"source changed during evolution: {source}")
        mode = source.stat().st_mode
        fd, tmp_name = tempfile.mkstemp(prefix=f".{source.name}.", suffix=".tmp", dir=source.parent)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(evolved)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, source)
        tmp_name = None
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        lock.unlink(missing_ok=True)
    return True


def _tokens(usage: dict) -> dict:
    """Collapse dspy usage ({model: provider-specific dict}) to input/output/total per model."""
    out = {}
    for model, u in usage.items():
        i = u.get("prompt_tokens", u.get("input_tokens")) or 0
        o = u.get("completion_tokens", u.get("output_tokens")) or 0
        out[model] = {"input": i, "output": o, "total": u.get("total_tokens") or i + o}
    return out


@contextmanager
def _phase(store: dict, name: str):
    """Record wall seconds and per-model tokens (cache hits excluded) for one phase.

    Tokens are split per model, so optimizer vs eval needs different models.
    """
    t = time.time()
    with dspy.track_usage() as u:
        try:
            yield
        finally:
            store[name] = {"seconds": round(time.time() - t, 2), "tokens": _tokens(u.get_total_tokens())}


def _sum_tokens(per_model: dict) -> dict:
    return {k: sum(m[k] for m in per_model.values()) for k in ("input", "output", "total")}


def _merge_tokens(phases: dict) -> dict:
    merged = {}
    for ph in phases.values():
        for model, t in ph["tokens"].items():
            m = merged.setdefault(model, {"input": 0, "output": 0, "total": 0})
            for k in m:
                m[k] += t[k]
    return merged


def _evaluate_holdout(holdout_examples, baseline_module, optimized_module, judge_metric, lm):
    """Score both modules per example; one failing example scores 0.0 instead of aborting the run."""
    baseline_scores = []
    evolved_scores = []
    holdout_errors = {"baseline": 0, "evolved": 0}
    for i, ex in enumerate(holdout_examples):
        with dspy.context(lm=lm):
            try:
                baseline_pred = baseline_module(task_input=ex.task_input)
                baseline_scores.append(judge_metric(ex, baseline_pred))
            except Exception as exc:
                baseline_scores.append(0.0)
                holdout_errors["baseline"] += 1
                console.print(f"  [yellow]holdout example {i}: baseline failed ({type(exc).__name__})[/yellow]")

            try:
                evolved_pred = optimized_module(task_input=ex.task_input)
                evolved_scores.append(judge_metric(ex, evolved_pred))
            except Exception as exc:
                evolved_scores.append(0.0)
                holdout_errors["evolved"] += 1
                console.print(f"  [yellow]holdout example {i}: evolved failed ({type(exc).__name__})[/yellow]")

    console.print(f"  Holdout errors: baseline={holdout_errors['baseline']}, evolved={holdout_errors['evolved']}")
    total = len(baseline_scores)
    if total and holdout_errors["baseline"] == total and holdout_errors["evolved"] == total:
        raise click.ClickException("holdout evaluation failed for all examples")
    return baseline_scores, evolved_scores, holdout_errors


def _evaluate_baseline_only(holdout_examples, baseline_module, judge_metric, lm):
    """Score the baseline once; the evolved side reuses the same scores (eval-only without candidate)."""
    scores = []
    errors = 0
    for i, ex in enumerate(holdout_examples):
        with dspy.context(lm=lm):
            try:
                scores.append(judge_metric(ex, baseline_module(task_input=ex.task_input)))
            except Exception as exc:
                scores.append(0.0)
                errors += 1
                console.print(f"  [yellow]holdout example {i}: baseline failed ({type(exc).__name__})[/yellow]")
    console.print(f"  Holdout errors: baseline={errors}, evolved={errors}")
    if scores and errors == len(scores):
        raise click.ClickException("holdout evaluation failed for all examples")
    return scores, list(scores), {"baseline": errors, "evolved": errors}


STYLE_RULES_MAX_CHARS = 12000


def _build_style_instructions() -> Optional[str]:
    """Build a mandatory STE style section from EVOLUTION_STYLE_RULES_FILES.

    Returns None when the env is not set or any listed file is missing, so the
    default proposer behaviour stays unchanged.
    """
    raw = os.environ.get("EVOLUTION_STYLE_RULES_FILES", "").strip()
    if not raw:
        return None
    paths = [p.strip() for p in raw.split(",") if p.strip()]
    if not paths:
        return None
    texts: list[str] = []
    for p in paths:
        try:
            texts.append(Path(p).read_text(encoding="utf-8"))
        except OSError as exc:
            console.print(
                f"[yellow]⚠ Style rules file missing or unreadable, using default proposer: {p} ({exc})[/yellow]"
            )
            return None
    # Cut to a maximum of STYLE_RULES_MAX_CHARS characters in total.
    chunks: list[str] = []
    total = 0
    for text in texts:
        remaining = STYLE_RULES_MAX_CHARS - total
        if remaining <= 0:
            break
        text = text[:remaining]
        chunks.append(text)
        total += len(text)
    console.print(f"Style rules: {len(chunks)} files, {total} chars")
    rules = "\n\n".join(chunks)
    return (
        "Write the new instructions in ASD-STE100 Simplified Technical English. "
        "Use these rules:\n" + rules
    )


def _proposer_max_chars(skill: dict, config: EvolutionConfig) -> int:
    """Return the proposer body limit and warn when it can break the growth limit."""
    body_len = len(skill["body"])
    budget = config.proposer_growth_budget
    max_chars = max(1, int(body_len * (1 + budget)))
    console.print(
        f"Proposer max_chars: {max_chars} (body {body_len}, budget +{budget * 100:g}%), "
        f"shorten attempts {config.shorten_attempts}, target ratio {config.shorten_target_ratio:g}"
    )
    if budget >= config.max_prompt_growth:
        console.print(
            f"[yellow]⚠ proposer_growth_budget {budget:g} >= max_prompt_growth "
            f"{config.max_prompt_growth:g}: proposals can fail the growth limit[/yellow]"
        )
    baseline_len = len(skill["raw"])
    max_full = len(reassemble_skill(skill["frontmatter"], "")) + max_chars
    growth = (max_full - baseline_len) / max(1, baseline_len)
    if growth > config.max_prompt_growth:
        console.print(
            f"[yellow]⚠ Frontmatter + max_chars = {max_full} chars, growth {growth:+.1%} "
            f"exceeds max_prompt_growth {config.max_prompt_growth:+.1%}[/yellow]"
        )
    return max_chars


def evolve(
    skill_name: Optional[str] = None,
    iterations: int = 10,
    eval_source: str = "synthetic",
    dataset_path: Optional[str] = None,
    optimizer_model: str = "openai/gpt-4.1",
    eval_model: str = "openai/gpt-4.1-mini",
    hermes_repo: Optional[str] = None,
    run_tests: bool = False,
    dry_run: bool = False,
    skill_path: Optional[str] = None,
    apply: bool = False,
    eval_only: bool = False,
    candidate_path: Optional[str] = None,
):
    """Main evolution function — orchestrates the full optimization loop."""

    run_start = time.time()
    phases: dict = {}
    config = EvolutionConfig(
        hermes_agent_path=resolve_hermes_agent_path(hermes_repo),
        iterations=iterations,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        judge_model=eval_model,  # Use same model for dataset generation
        run_pytest=run_tests,
    )

    # ── 1. Find and load the skill ──────────────────────────────────────
    console.print(f"\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving skill: [bold]{skill_name or skill_path}[/bold]\n")

    if skill_path:
        # Explicit path: a SKILL.md file or a skill directory, anywhere on disk
        found = Path(skill_path).expanduser().resolve()
        if found.is_dir():
            found = found / "SKILL.md"
        if not found.is_file():
            console.print(f"[red]✗ Skill file not found: {found}[/red]")
            sys.exit(1)
        skill_name = skill_name or found.parent.name
    else:
        found = find_skill(skill_name, config.hermes_agent_path)
        if not found:
            console.print(f"[red]✗ Skill '{skill_name}' not found in {config.hermes_agent_path / 'skills'}[/red]")
            sys.exit(1)

    skill = load_skill(found)
    try:
        shown = found.relative_to(config.hermes_agent_path)
    except ValueError:
        shown = found
    console.print(f"  Loaded: {shown}")
    console.print(f"  Name: {skill['name']}")
    console.print(f"  Size: {len(skill['raw']):,} chars")
    console.print(f"  Description: {skill['description'][:80]}...")

    if dry_run:
        console.print(f"\n[bold green]DRY RUN — setup validated successfully.[/bold green]")
        console.print(f"  Would generate eval dataset (source: {eval_source})")
        console.print(f"  Would run GEPA optimization ({iterations} iterations)")
        console.print(f"  Would validate constraints and create PR")
        return

    # ── 2. Build or load evaluation dataset ─────────────────────────────
    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")

    with _phase(phases, "dataset"):
        if eval_source == "golden" and dataset_path:
            dataset = GoldenDatasetLoader.load(Path(dataset_path))
            console.print(f"  Loaded golden dataset: {len(dataset.all_examples)} examples")
        elif eval_source == "sessiondb":
            save_path = Path(dataset_path) if dataset_path else Path("datasets") / "skills" / skill_name
            dataset = build_dataset_from_external(
                skill_name=skill_name,
                skill_text=skill["raw"],
                sources=["claude-code", "copilot", "hermes"],
                output_path=save_path,
                model=eval_model,
            )
            if not dataset.all_examples:
                console.print("[red]✗ No relevant examples found from session history[/red]")
                sys.exit(1)
            console.print(f"  Mined {len(dataset.all_examples)} examples from session history")
        elif eval_source == "synthetic":
            builder = SyntheticDatasetBuilder(config)
            dataset = builder.generate(
                artifact_text=skill["raw"],
                artifact_type="skill",
            )
            # Save for reuse
            save_path = Path("datasets") / "skills" / skill_name
            dataset.save(save_path)
            console.print(f"  Generated {len(dataset.all_examples)} synthetic examples")
            console.print(f"  Saved to {save_path}/")
        elif dataset_path:
            dataset = EvalDataset.load(Path(dataset_path))
            console.print(f"  Loaded dataset: {len(dataset.all_examples)} examples")
        else:
            console.print("[red]✗ Specify --dataset-path or use --eval-source synthetic[/red]")
            sys.exit(1)

    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")

    # ── 3. Validate constraints on baseline ─────────────────────────────
    console.print(f"\n[bold]Validating baseline constraints[/bold]")
    validator = ConstraintValidator(config)
    baseline_constraints = validator.validate_all(skill["raw"], "skill")
    all_pass = True
    for c in baseline_constraints:
        icon = "✓" if c.passed else "✗"
        color = "green" if c.passed else "red"
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if not c.passed:
            all_pass = False

    if not all_pass:
        console.print("[yellow]⚠ Baseline skill has constraint violations — proceeding anyway[/yellow]")

    # Configure DSPy
    lm = make_lm(eval_model)
    dspy.configure(lm=lm)

    # Create the baseline skill module
    baseline_module = SkillModule(skill["body"])

    judge = LLMJudge(config)

    def judge_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        if not getattr(pred, "output", "").strip():
            return 0.0
        key = (gold.task_input, gold.expected_behavior, pred.output, pred.skill_text)
        # GEPA requests feedback again for the same captured trajectory.
        if getattr(pred, "_evolution_grade_key", None) != key:
            pred._evolution_grade = judge.score(
                task_input=gold.task_input,
                expected_behavior=gold.expected_behavior,
                agent_output=pred.output,
                skill_text=pred.skill_text,
            )
            pred._evolution_grade_key = key
        return pred._evolution_grade.composite

    candidate_file = None
    candidate_sha256 = None
    if eval_only:
        console.print("\nMode: eval-only (no optimization)", markup=False, highlight=False, soft_wrap=True)
        elapsed = 0.0
        if candidate_path:
            candidate_file = Path(candidate_path).expanduser().resolve()
            candidate_sha256 = hashlib.sha256(candidate_file.read_bytes()).hexdigest()
            candidate = load_skill(candidate_file)
            console.print(f"Candidate: {candidate_file} sha256={candidate_sha256} body={len(candidate['body'])} chars",
                          markup=False, highlight=False, soft_wrap=True)
            optimized_module = SkillModule(candidate["body"])
            evolved_body = candidate["body"]
            evolved_full = candidate["raw"]
        else:
            optimized_module = baseline_module
            evolved_body = skill["body"]
            evolved_full = skill["raw"]
    else:
        # ── 4. Set up DSPy + GEPA optimizer ─────────────────────────────────
        console.print(f"\n[bold]Configuring optimizer[/bold]")
        console.print(f"  Optimizer: GEPA ({iterations} iterations)")
        console.print(f"  Optimizer model: {optimizer_model}")
        console.print(f"  Eval model: {eval_model}")

        # Prepare DSPy examples
        trainset = dataset.to_dspy_examples("train")
        valset = dataset.to_dspy_examples("val")

        # ── 5. Run GEPA optimization ────────────────────────────────────────
        console.print(f"\n[bold cyan]Running GEPA optimization ({iterations} iterations)...[/bold cyan]\n")

        start_time = time.time()

        def optimization_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
            candidate = reassemble_skill(skill["frontmatter"], pred.skill_text)
            violations = [c for c in validator.validate_all(candidate, "skill", baseline_text=skill["raw"]) if not c.passed]
            if violations:
                score = 0.0
                feedback = "Hard constraints failed; repair these before optimizing quality: " + "; ".join(
                    f"{c.constraint_name}: {c.message}" for c in violations
                )
            else:
                score = judge_metric(gold, pred, trace)
                feedback = getattr(getattr(pred, "_evolution_grade", None), "feedback", "") or f"Quality score: {score}. Preserve required behavior."
            if pred_name is not None:
                return dspy.Prediction(score=score, feedback=feedback)
            return score

        reflection_lm = make_lm(optimizer_model)
        style_instructions = _build_style_instructions()
        gepa = getattr(dspy, "GEPA", None)
        if gepa is not None:
            gepa_kwargs = dict(
                metric=optimization_metric,
                # Bound the budget by metric calls, not optimizer steps.
                max_metric_calls=max(1, iterations) * max(1, len(valset)) + len(valset),
                reflection_lm=reflection_lm,
            )
            from evolution.core.length_proposer import LengthBoundedInstructionProposer

            # GEPA catches proposer exceptions (an over-limit ValidationError
            # included) and skips that candidate, so the run continues.
            gepa_kwargs["instruction_proposer"] = LengthBoundedInstructionProposer(
                additional_instructions=style_instructions,
                max_chars=_proposer_max_chars(skill, config),
                max_shorten_attempts=config.shorten_attempts,
                shorten_target_ratio=config.shorten_target_ratio,
            )
            optimizer = gepa(**gepa_kwargs)
        else:
            console.print("[yellow]GEPA not available, falling back to MIPROv2[/yellow]")
            # MIPROv2 has no single parameter to inject mandatory proposal
            # instructions, so the style section is not applied to this fallback.
            if style_instructions is not None:
                console.print(
                    "[yellow]⚠ Style rules not applied: MIPROv2 fallback has no instruction parameter[/yellow]"
                )
            optimizer = dspy.MIPROv2(
                metric=optimization_metric,
                prompt_model=reflection_lm,
                task_model=lm,
                auto="light",
            )
        with _phase(phases, "optimize"):
            optimized_module = optimizer.compile(
                baseline_module,
                trainset=trainset,
                valset=valset,
            )

        elapsed = time.time() - start_time
        console.print(f"\n  Optimization completed in {elapsed:.1f}s")

        # ── 6. Extract evolved skill text ───────────────────────────────────
        # The optimized module's instructions contain the evolved skill text
        evolved_body = optimized_module.skill_text
        evolved_full = reassemble_skill(skill["frontmatter"], evolved_body)

    # ── 7. Validate evolved skill ───────────────────────────────────────
    if eval_only and candidate_file is None:
        # The evolved text is the baseline; its constraints were reported in step 3.
        all_pass = all(c.passed for c in baseline_constraints)
    else:
        console.print(f"\n[bold]Validating evolved skill[/bold]")
        evolved_constraints = validator.validate_all(evolved_full, "skill", baseline_text=skill["raw"])
        if run_tests:
            test_result = validator.run_test_suite(repo)
            evolved_constraints.append(test_result)
        all_pass = True
        for c in evolved_constraints:
            icon = "✓" if c.passed else "✗"
            color = "green" if c.passed else "red"
            console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
            if not c.passed:
                all_pass = False

        if not all_pass:
            console.print("[red]✗ Evolved skill FAILED constraints — not deploying[/red]")
            # Still save for inspection
            output_path = Path("output") / skill_name / "evolved_FAILED.md"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(evolved_full)
            console.print(f"  Saved failed variant to {output_path}")
            raise click.ClickException("Evolved skill failed hard constraints")

    # ── 8. Evaluate on holdout set ──────────────────────────────────────
    console.print(f"\n[bold]Evaluating on holdout set ({len(dataset.holdout)} examples)[/bold]")

    holdout_examples = dataset.to_dspy_examples("holdout")

    with _phase(phases, "holdout"):
        if eval_only and candidate_file is None:
            baseline_scores, evolved_scores, holdout_errors = _evaluate_baseline_only(
                holdout_examples, baseline_module, judge_metric, lm)
        else:
            baseline_scores, evolved_scores, holdout_errors = _evaluate_holdout(
                holdout_examples, baseline_module, optimized_module, judge_metric, lm)

    avg_baseline = sum(baseline_scores) / max(1, len(baseline_scores))
    avg_evolved = sum(evolved_scores) / max(1, len(evolved_scores))
    improvement = avg_evolved - avg_baseline

    # ── 9. Report results ───────────────────────────────────────────────
    table = Table(title="Evolution Results")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Evolved", justify="right")
    table.add_column("Change", justify="right")

    change_color = "green" if improvement > 0 else "red"
    table.add_row(
        "Holdout Score",
        f"{avg_baseline:.3f}",
        f"{avg_evolved:.3f}",
        f"[{change_color}]{improvement:+.3f}[/{change_color}]",
    )
    table.add_row(
        "Skill Size",
        f"{len(skill['body']):,} chars",
        f"{len(evolved_body):,} chars",
        f"{len(evolved_body) - len(skill['body']):+,} chars",
    )
    table.add_row("Time", "", f"{elapsed:.1f}s", "")
    table.add_row("Iterations", "", str(iterations), "")

    console.print()
    console.print(table)

    # ── 10. Save output ─────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("output") / skill_name / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save evolved skill
    (output_dir / "evolved_skill.md").write_text(evolved_full)

    # Save baseline for comparison
    (output_dir / "baseline_skill.md").write_text(skill["raw"])

    # Save metrics
    metrics = {
        "skill_name": skill_name,
        "timestamp": timestamp,
        "mode": "eval-only" if eval_only else "optimize",
        "candidate_path": str(candidate_file) if candidate_file else None,
        "candidate_sha256": candidate_sha256,
        "iterations": iterations,
        "optimizer_model": optimizer_model,
        "eval_model": eval_model,
        "baseline_score": avg_baseline,
        "evolved_score": avg_evolved,
        "improvement": improvement,
        "baseline_size": len(skill["body"]),
        "evolved_size": len(evolved_body),
        "train_examples": len(dataset.train),
        "val_examples": len(dataset.val),
        "holdout_examples": len(dataset.holdout),
        "elapsed_seconds": elapsed,
        "constraints_passed": all_pass,
        "holdout_errors_baseline": holdout_errors["baseline"],
        "holdout_errors_evolved": holdout_errors["evolved"],
        "apply_requested": apply,
        "applied": False,
        "source_path": str(found),
        "duration_seconds": round(time.time() - run_start, 2),
        "phases": phases,
        "tokens": {"total": _sum_tokens(_merge_tokens(phases)), "by_model": _merge_tokens(phases)},
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if apply and not eval_only and improvement > 0 and all_pass:
        metrics["applied"] = _apply_evolved(found, skill["raw"], evolved_full)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"METRICS_PATH={output_dir / 'metrics.json'}")

    console.print(f"\n  Output saved to {output_dir}/")

    if improvement > 0:
        console.print(f"\n[bold green]✓ Evolution improved skill by {improvement:+.3f} ({improvement/max(0.001, avg_baseline)*100:+.1f}%)[/bold green]")
        console.print(f"  Review the diff: diff {output_dir}/baseline_skill.md {output_dir}/evolved_skill.md")
    else:
        console.print(f"\n[yellow]⚠ Evolution did not improve skill (change: {improvement:+.3f})[/yellow]")
        console.print("  Try: more iterations, better eval dataset, or different optimizer model")


def _folder_summary(results: list, wall: float):
    """Print and save total/per-skill duration and tokens (dataset, optimize, holdout)."""
    rows = {n: m for n, _, m in results if m}
    by_model: dict = {}
    for m in rows.values():
        for model, t in m["tokens"]["by_model"].items():
            b = by_model.setdefault(model, {"input": 0, "output": 0, "total": 0})
            for k in b:
                b[k] += t[k]
    summary = {
        "wall_seconds": round(wall, 2),
        "skills_with_metrics": len(rows),
        "skill_seconds_sum": round(sum(m["duration_seconds"] for m in rows.values()), 2),
        "tokens": {"total": _sum_tokens(by_model), "by_model": by_model},
        "skills": {n: {"duration_seconds": m["duration_seconds"], "phases": m["phases"], "tokens": m["tokens"]}
                   for n, m in rows.items()},
    }
    table = Table(title="Run metrics")
    for c in ("Skill", "Seconds", "Dataset s", "Optimize s", "Holdout s", "Tokens"):
        table.add_column(c, justify="right" if c != "Skill" else "left")
    for n, m in sorted(rows.items()):
        ph = m["phases"]
        table.add_row(n, f"{m['duration_seconds']:.0f}", *(f"{ph.get(k, {}).get('seconds', 0):.0f}" for k in ("dataset", "optimize", "holdout")),
                      f"{m['tokens']['total']['total']:,}")
    table.add_row("TOTAL", f"{wall:.0f} wall", "", "", "", f"{summary['tokens']['total']['total']:,}")
    console.print(table)
    for model, t in by_model.items():
        console.print(f"  {model}: in {t['input']:,} / out {t['output']:,} / total {t['total']:,}")
    out = Path("output") / f"run_summary_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    console.print(f"  Summary saved to {out}")


def _evolve_folder(paths: list, max_concurrent: int, opts: dict):
    """Evolve every skill under the given paths in parallel (one subprocess each, capped; extras queue).

    Each path is a folder of skills or a single skill (dir or SKILL.md). Overlapping
    paths are deduped. Subprocesses because dspy.configure is global/thread-bound.
    """
    found = {}
    for p in paths:
        candidates = ([p] if p.is_file() or (p / "SKILL.md").exists()
                      else sorted(f.parent for f in p.rglob("SKILL.md")))
        for candidate in candidates:
            d = candidate.parent if candidate.is_file() else candidate
            found.setdefault(d.name, d)
    skills = list(found.values())
    if not skills:
        raise click.ClickException("No SKILL.md found under " + ", ".join(map(str, paths)))
    console.print(f"Evolving {len(skills)} skills, max {max_concurrent} concurrent")
    t0 = time.time()

    def run(d: Path):
        cmd = [sys.executable, "-m", "evolution.skills.evolve_skill", "--skill-path", str(d)]
        for k, v in opts.items():
            if v is None or v is False:
                continue
            cmd.append("--" + k.replace("_", "-"))
            if v is not True:
                cmd.append(str(v))
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        console.print(f"[{'green' if r.returncode == 0 else 'red'}]{d.name}: exit {r.returncode}[/]")
        if r.returncode:
            console.print((r.stdout + r.stderr)[-1500:], markup=False)
        m = re.search(r"^METRICS_PATH=(.+)$", r.stdout, re.M)
        return d.name, r.returncode, json.loads(Path(m.group(1).strip()).read_text()) if m else None

    with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
        results = list(pool.map(run, skills))
    failed = [n for n, rc, _ in results if rc]
    console.print(f"Done: {len(results) - len(failed)} ok, {len(failed)} failed")
    _folder_summary(results, time.time() - t0)
    if failed:
        raise click.ClickException("Failed: " + ", ".join(failed))


def _setup_evolution_logging() -> None:
    """Send INFO lines of the "evolution" logger to stderr; root and dspy loggers stay unchanged."""
    log = logging.getLogger("evolution")
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


@click.command()
@click.option("--skill", default=None, help="Name of the skill to evolve (looked up in hermes-agent repo)")
@click.option("--skill-path", default=None, help="Path to a SKILL.md, a skill directory, or a folder of skills; comma-separate several paths")
@click.option("--iterations", default=10, help="Number of GEPA iterations")
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden", "sessiondb"]),
              help="Source for evaluation dataset")
@click.option("--dataset-path", default=None, help="Path to existing eval dataset (JSONL)")
@click.option("--optimizer-model", default="openai/gpt-4.1", envvar="EVOLUTION_OPTIMIZER_MODEL", show_default=True,
              help="Model for GEPA reflections (litellm name, or copilot/<model>)")
@click.option("--eval-model", default="openai/gpt-4.1-mini", envvar="EVOLUTION_EVAL_MODEL", show_default=True,
              help="Model for evaluations, judging and dataset generation (litellm name, or copilot/<model>)")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo")
@click.option("--run-tests", is_flag=True, help="Run full pytest suite as constraint gate")
@click.option("--dry-run", is_flag=True, help="Validate setup without running optimization")
@click.option("--apply", is_flag=True, help="Replace source SKILL.md only when holdout improves and constraints pass")
@click.option("--eval-only", is_flag=True, help="Score the baseline (and --candidate-path) on the holdout; no optimizer runs")
@click.option("--candidate-path", default=None, help="Full SKILL.md (with frontmatter) to score against the baseline; needs --eval-only")
@click.option("--max-concurrent", default=4, type=click.IntRange(min=1), envvar="EVOLUTION_MAX_CONCURRENT",
              show_default=True, help="Max parallel evolutions when --skill-path is a folder of skills; the rest queue")
def main(skill, iterations, eval_source, dataset_path, optimizer_model, eval_model, hermes_repo, run_tests, dry_run, apply,
         eval_only, candidate_path, skill_path, max_concurrent):
    """Evolve a Hermes Agent skill using DSPy + GEPA optimization."""
    _setup_evolution_logging()
    if not skill and not skill_path:
        raise click.UsageError("Provide --skill or --skill-path")
    if eval_only and apply:
        raise click.UsageError("--eval-only cannot be used with --apply")
    if candidate_path and not eval_only:
        raise click.UsageError("--candidate-path needs --eval-only")
    if candidate_path and not Path(candidate_path).expanduser().is_file():
        raise click.UsageError(f"--candidate-path file not found: {candidate_path}")
    if skill_path:
        # ponytail: comma split, so a path containing a comma is unsupported
        paths = [Path(x.strip()).expanduser().resolve() for x in skill_path.split(",") if x.strip()]
        if len(paths) > 1 or (paths[0].is_dir() and not (paths[0] / "SKILL.md").exists()):
            _evolve_folder(paths, max_concurrent, dict(
                iterations=iterations, eval_source=eval_source, dataset_path=dataset_path,
                optimizer_model=optimizer_model, eval_model=eval_model, hermes_repo=hermes_repo,
                run_tests=run_tests, dry_run=dry_run, apply=apply,
                eval_only=eval_only, candidate_path=candidate_path))
            return
    evolve(
        skill_name=skill,
        iterations=iterations,
        eval_source=eval_source,
        dataset_path=dataset_path,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        hermes_repo=hermes_repo,
        run_tests=run_tests,
        dry_run=dry_run,
        skill_path=skill_path,
        apply=apply,
        eval_only=eval_only,
        candidate_path=candidate_path,
    )


if __name__ == "__main__":
    main()

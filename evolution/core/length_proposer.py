"""GEPA instruction proposer with a bounded shorten loop and length feedback."""

import logging

import dspy
from dspy.teleprompt.gepa.instruction_proposal import InstructionProposer
from pydantic import ValidationError

logger = logging.getLogger(__name__)


class LengthBoundedInstructionProposer(InstructionProposer):
    """Retry the shorten call with the measured length before the hard check fails.

    The hard limit stays. The text is never cut here: if it is still too long
    after the last attempt, the pydantic ValidationError is raised.
    """

    def __init__(
        self,
        *args,
        max_shorten_attempts: int = 3,
        shorten_target_ratio: float = 0.85,
        shorten_ratio_step: float = 0.15,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if isinstance(max_shorten_attempts, bool) or not isinstance(max_shorten_attempts, int) or max_shorten_attempts < 1:
            raise ValueError(f"max_shorten_attempts must be an int >= 1, got {max_shorten_attempts!r}.")
        if not 0.5 <= shorten_target_ratio <= 1.0:
            raise ValueError(f"shorten_target_ratio must be in 0.5..1.0, got {shorten_target_ratio!r}.")
        if not 0.0 <= shorten_ratio_step <= 0.3:
            raise ValueError(f"shorten_ratio_step must be in 0.0..0.3, got {shorten_ratio_step!r}.")
        self.max_shorten_attempts = max_shorten_attempts
        self.shorten_target_ratio = shorten_target_ratio
        self.shorten_ratio_step = shorten_ratio_step

    def _target(self, attempt: int) -> int:
        # round() keeps 0.85 - 2 * 0.15 at 0.55 instead of 0.5499...
        ratio = max(0.5, round(self.shorten_target_ratio - (attempt - 1) * self.shorten_ratio_step, 6))
        return int(self.max_chars * ratio)

    def _shorten_request(self, current: str, target: int, attempt: int = 1, removed: int = 0) -> str:
        if attempt >= 2:
            return (
                f"The previous attempt removed only {removed} characters. This was not enough. "
                f"The instruction is {len(current)} characters. "
                f"The hard limit is {self.max_chars} characters. "
                f"The result must be at most {target} characters, "
                f"so remove at least {len(current) - target} characters. "
                "Rewrite the instruction as a compact list: merge rules that say the same thing, "
                "drop all examples and explanations, keep every distinct rule."
            )
        return (
            f"The instruction is {len(current)} characters. "
            f"The hard limit is {self.max_chars} characters. "
            f"Shorten it to at most {target} characters, "
            f"so remove at least {len(current) - target} characters. "
            "Keep every rule; cut repetition and examples first."
        )

    def _enforce_length(self, draft: str) -> str:
        try:
            return self._instruction_validator.validate_python(draft)
        except ValidationError:
            if self.compress is None:
                logger.info("shorten skipped: no compress module")
                raise

        logger.info(
            "shorten start: draft %d chars (limit %d, target %d)", len(draft), self.max_chars, self._target(1)
        )
        current = draft
        removed = 0
        error: ValidationError | None = None
        for attempt in range(1, self.max_shorten_attempts + 1):
            target = self._target(attempt)
            with dspy.context(adapter=self.adapter):
                shortened = self.compress(
                    instruction=current,
                    length_limit=self._shorten_request(current, target, attempt, removed),
                ).shortened_instruction
            removed = max(0, len(current) - len(shortened))
            try:
                accepted = self._instruction_validator.validate_python(shortened)
            except ValidationError as exc:
                accepted = None
                error = exc
            if accepted is not None:
                result = "accepted"
            elif len(shortened) > len(current):
                result = "grew"
            elif len(shortened) == len(current):
                result = "unchanged"
            else:
                result = "still_too_long"
            logger.info(
                "shorten attempt %d/%d: %d -> %d chars (limit %d, target %d) result=%s",
                attempt, self.max_shorten_attempts, len(current), len(shortened), self.max_chars, target, result,
            )
            if accepted is not None:
                return accepted
            if len(shortened) < len(current):
                current = shortened
        logger.info(
            "shorten failed: best %d chars after %d attempts (limit %d)",
            len(current), self.max_shorten_attempts, self.max_chars,
        )
        raise error

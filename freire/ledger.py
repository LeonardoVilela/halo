"""Historical Halo db5cca3f strict reward and correctness-arm preprocessing from 7525e394."""

from collections.abc import Callable, Sequence
from typing import Any

Grader = Callable
_BOXED_TOKEN = "\\boxed{"


def extract_last_boxed(text: str) -> str | None:
    """Content of the last balanced ``\\boxed{...}``, or ``None`` when none closes.

    Braces match by depth so nested groups survive; a backslash escapes the next character, while a doubled backslash
    still introduces the token (models emit escaped LaTeX). One left-to-right pass: degenerate rollouts repeat
    ``\\boxed{`` thousands of times, and rescanning per candidate would be quadratic.
    """
    open_braces: list[int | None] = []  # content start per open brace; None for a brace that opens no box
    best_start = -1
    best: str | None = None

    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            if text.startswith(_BOXED_TOKEN, index):
                index += len(_BOXED_TOKEN)
                open_braces.append(index)
            elif text.startswith(_BOXED_TOKEN, index + 1):
                index += 1
            else:
                index += 2
            continue
        if char == "{":
            open_braces.append(None)
        elif char == "}" and open_braces:
            start = open_braces.pop()
            # Rightmost opening wins, so a box nested inside another reads as the inner one.
            if start is not None and start > best_start and text[start:index].strip():
                best_start, best = start, text[start:index]
        index += 1

    return best


def completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def accuracy_reward(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
    """1.0 where the completion's last ``\\boxed{}`` equals the ground truth, else 0.0.

    Strict on purpose, unlike :func:`halo.rewards.graders.matching.is_correct_answer`: it strips a GSM8K ``####``
    rationale prefix and ``,``/``$`` from both sides and requires string equality. Swapping in that chain would
    silently re-grade every shipped RLVR recipe (``0.5`` vs ``.5`` and ``7 \\boxed{42}`` vs ``42`` flip verdicts).
    """
    # strict: a short answer column would otherwise score a different set of rows than was generated.
    rewards = []
    for completion, gt in zip(completions, answer, strict=True):
        extracted = (extract_last_boxed(completion_text(completion)) or "").strip()
        # GSM8K stores the rationale plus "#### <final>"; keep only the final answer.
        gt_normalized = str(gt)
        if "####" in gt_normalized:
            gt_normalized = gt_normalized.rsplit("####", 1)[-1]
        gt_normalized = gt_normalized.strip().replace(",", "").replace("$", "")
        extracted = extracted.replace(",", "").replace("$", "")
        # An empty extraction is never correct, even against a blank ground truth: a missing answer
        # column would otherwise pay full reward for every box-less completion.
        rewards.append(1.0 if extracted and extracted == gt_normalized else 0.0)
    return rewards


ARMS = ("correct", "efficient")


def arm_reward(arm: str, correct: bool, complete: bool, tokens: int, budget: int, lam: float) -> float:
    """``correct``: 1 for a correct, EOS-terminated answer. ``efficient``: that plus ``lam * (1 - tokens/budget)``.
    Both pay 0 to an incorrect or truncated completion, so the efficiency term can never outrank correctness."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
    if not (correct and complete):
        return 0.0
    if arm == "correct":
        return 1.0
    return 1.0 + lam * (1.0 - min(tokens, budget) / budget)


def _clean(text: str) -> bool:
    """A non-thinking completion that carries a think tag would be re-split by the Qwen3.5 template at training."""
    return "<think>" not in text and "</think>" not in text


def offline_rows(
    rollouts: Sequence[dict], arm: str, grader: Grader, budget: int, lam: float, drop_truncated: bool = False
) -> tuple[list[dict], dict]:
    """Rollout groups -> Halo offline-GRPO rows (``prompt``, ``completions``, ``rewards``, in rollout order, so row
    ``i`` is rollout ``i``'s task) plus exposure stats. ``drop_truncated`` removes every completion that did not end
    on EOS within ``budget`` from its group (overlong filtering), and a group left with fewer than two completions;
    the filter ignores rewards, so every arm keeps the same rows."""
    rows, stats = (
        [],
        {
            "groups": 0,
            "completions": 0,
            "correct": 0,
            "complete": 0,
            "paid": 0,
            "tied_groups": 0,
            "completion_tokens": 0,
            "dropped_truncated": 0,
            "dropped_groups": 0,
        },
    )
    for g in rollouts:
        samples = g["samples"]
        if drop_truncated:
            kept = [s for s in samples if s["finish_reason"] == "stop" and s["tokens"] <= budget]
            stats["dropped_truncated"] += len(samples) - len(kept)
            if len(kept) < 2:
                stats["dropped_groups"] += 1
                continue
            samples = kept
        texts = [s["text"] for s in samples]
        verdicts = grader(texts, [g["answer"]] * len(texts))
        rewards = []
        for s, v in zip(samples, verdicts, strict=True):
            correct = v == 1.0 and _clean(s["text"])
            complete = s["finish_reason"] == "stop" and s["tokens"] <= budget
            r = arm_reward(arm, correct, complete, s["tokens"], budget, lam)
            rewards.append(r)
            stats["correct"] += correct
            stats["complete"] += complete
            stats["paid"] += r > 0
            stats["completion_tokens"] += s["tokens"]
        stats["groups"] += 1
        stats["completions"] += len(texts)
        stats["tied_groups"] += len(set(rewards)) == 1
        # Qwen3.5's template trims assistant content; strip here so the row is the text it renders
        rows.append(
            {
                "prompt": g["prompt"],
                "completions": [[{"role": "assistant", "content": t.strip()}] for t in texts],
                "rewards": rewards,
            }
        )
    return rows, stats

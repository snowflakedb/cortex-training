"""The SFT runner's lr_multiplier: its defaults keep every schedule's rates; the start and floor factors."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

runner = pytest.importorskip("recipes.sft_quickstart.runner")


def _before(step, total_steps, *, schedule="linear", warmup_ratio=0.0):
    """lr_multiplier as it was before warmup_start_ratio and min_lr_ratio."""
    warmup_steps = math.ceil(warmup_ratio * total_steps)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(0.0, 1.0 - progress)


@pytest.mark.parametrize("schedule", ["linear", "cosine", "constant"])
@pytest.mark.parametrize("warmup_ratio", [0.0, 0.013, 0.05, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("total_steps", [1, 7, 50, 240])
def test_the_defaults_give_the_same_rates_as_before(schedule, warmup_ratio, total_steps):
    for step in range(total_steps + 3):
        assert runner.lr_multiplier(
            step, total_steps, schedule=schedule, warmup_ratio=warmup_ratio
        ) == _before(step, total_steps, schedule=schedule, warmup_ratio=warmup_ratio)


def test_the_warmup_starts_at_warmup_start_ratio_and_the_decay_ends_at_min_lr_ratio():
    rates = [
        runner.lr_multiplier(
            step, 50, schedule="linear", warmup_ratio=0.1, warmup_start_ratio=0.05, min_lr_ratio=0.1
        )
        for step in range(51)
    ]
    assert rates[:6] == pytest.approx([0.05, 0.24, 0.43, 0.62, 0.81, 1.0])
    assert rates[50] == pytest.approx(0.1)
    cosine_end = runner.lr_multiplier(50, 50, schedule="cosine", warmup_ratio=0.1, min_lr_ratio=0.1)
    assert cosine_end == pytest.approx(0.1)
    assert runner.lr_multiplier(3, 50, schedule="constant", min_lr_ratio=0.1) == 1.0


def test_an_examples_overrides_full_json_applies_to_full_runs_only(tmp_path, monkeypatch):
    for name in ("overrides.json", "overrides-full.json"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(runner.inspect, "getfile", lambda cls: str(tmp_path / "train.py"))
    lora = runner._example_overrides(SimpleNamespace(lora=True))
    full = runner._example_overrides(SimpleNamespace(lora=False))
    assert [path.name for path in lora] == ["overrides.json"]
    assert [path.name for path in full] == ["overrides.json", "overrides-full.json"]
    (tmp_path / "overrides-full.json").unlink()
    assert [path.name for path in runner._example_overrides(SimpleNamespace(lora=False))] == ["overrides.json"]
    assert all(isinstance(path, Path) for path in full)

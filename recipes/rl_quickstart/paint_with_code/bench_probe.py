# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Seconds per image for the CPU HPSv3 probe over N renders.

    python -m recipes.rl_quickstart.paint_with_code.bench_probe n=8
"""

from __future__ import annotations

import time

import chz

from recipes.rl_quickstart.paint_with_code.probe import HPSv3Probe
from recipes.rl_quickstart.paint_with_code.task import render_sketch

# A small valid sketch for the bench; the probe cost does not depend on the painting.
BENCH_SKETCH = """function setup() {
  createCanvas(600, 600, WEBGL);
  brush.scaleBrushes(3);
  angleMode(DEGREES);
  noLoop();
}
function draw() {
  background(235, 225, 205);
  brush.set("marker", "#c0392b", 1);
  brush.circle(0, 0, 120);
}
"""


@chz.chz
class Config:
    n: int = 8
    threads: int | None = None


def main(config: Config) -> None:
    png, meta = render_sketch(BENCH_SKETCH)
    if png is None:
        raise SystemExit(f"render failed: {meta}")
    probe = HPSv3Probe(threads=config.threads)
    if probe(png) is None:  # warm-up: loads the checkpoint
        raise SystemExit("the HPSv3 probe failed to load")
    start = time.perf_counter()
    for _ in range(config.n):
        probe(png)
    elapsed = time.perf_counter() - start
    print(f"{elapsed / config.n:.3f} s/image over {config.n} images")


if __name__ == "__main__":
    chz.nested_entrypoint(main)

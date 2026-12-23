# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time the CPU HPSv3 probe: renders a sketch N times, then prints seconds per image.

    PAINT_PROBE_PYTHON=/path/to/hpsv3-venv/bin/python \\
        python -m recipes.rl_quickstart.paint_with_code.bench_probe n=8 threads=8
"""

from __future__ import annotations

import time

import chz

from recipes.rl_quickstart.paint_with_code.probe import HPSv3Probe
from recipes.rl_quickstart.paint_with_code.task import render_sketch
from recipes.rl_quickstart.paint_with_code.task import setup_renderer

BENCH_SKETCH = """async function setup() {
  createCanvas(600, 600, WEBGL);
  brush.scaleBrushes(3);
  angleMode(DEGREES);
  noLoop();
}

function draw() {
  translate(-width / 2, -height / 2);
  background("#f1e4cf");
  brush.noStroke();
  brush.fillBleed(0.25);
  brush.fill("#2f7a3b", 200);
  brush.beginShape(0.2);
  brush.vertex(292, 330);
  brush.vertex(308, 330);
  brush.vertex(312, 590);
  brush.vertex(288, 590);
  brush.endShape(true);
  for (let i = 0; i < 5; i++) {
    const a = i * 72;
    brush.fill("#d94a5a", 210);
    brush.circle(300 + 120 * cos(a), 300 + 120 * sin(a), 110, 0.3);
  }
  brush.fill("#5a1a22", 220);
  brush.circle(300, 300, 40, 0.2);
}
"""


@chz.chz
class Config:
    n: int = 8
    threads: int | None = None


def main(config: Config) -> None:
    setup_renderer()
    pngs = []
    start = time.perf_counter()
    for _ in range(config.n):
        png, meta = render_sketch(BENCH_SKETCH)
        if png is None:
            raise SystemExit(f"render failed: {meta}")
        pngs.append(png)
    render_s = (time.perf_counter() - start) / config.n
    probe = HPSv3Probe(threads=config.threads)
    try:
        if probe(pngs[0]) is None:  # warm-up: starts the server and loads the checkpoint
            raise SystemExit("the HPSv3 probe failed to start; see the warning above")
        start = time.perf_counter()
        mus = probe.score_many(pngs)
        probe_s = (time.perf_counter() - start) / config.n
    finally:
        probe.close()
    print(f"render {render_s:.2f} s/image, HPSv3 probe {probe_s:.2f} s/image over {config.n} images (mu {mus[0]:.3f})")


if __name__ == "__main__":
    chz.nested_entrypoint(main)

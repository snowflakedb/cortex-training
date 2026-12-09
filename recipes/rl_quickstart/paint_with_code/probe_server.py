# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""HPSv3 on CPU behind stdin/stdout, run by a Python that has ``hpsv3`` installed.

hpsv3 1.0.0 pins an older transformers than the training environment allows,
so ``probe.HPSv3Probe`` starts this file with ``$PAINT_PROBE_PYTHON``. It reads
one JSON request per line, ``{"images": [<base64 png>, ...], "prompt": str}``,
and answers one line, ``{"mu": [float, ...]}`` or ``{"error": str}``. Torch's
CPU threads come from ``$PAINT_PROBE_THREADS``. Standalone: it imports nothing
from this repository.
"""

import base64
import json
import os
import sys
import tempfile


def main() -> None:
    # hpsv3 and torch print to stdout; keep the real stdout for the protocol only.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    import torch
    from hpsv3 import HPSv3RewardInferencer

    threads = os.environ.get("PAINT_PROBE_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    inferencer = HPSv3RewardInferencer(device="cpu")
    protocol.write(json.dumps({"ready": True}) + "\n")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            with tempfile.TemporaryDirectory(prefix="paint-probe-") as workdir:
                paths = []
                for i, image in enumerate(request["images"]):
                    path = os.path.join(workdir, f"{i}.png")
                    with open(path, "wb") as f:
                        f.write(base64.b64decode(image))
                    paths.append(path)
                with torch.no_grad():
                    rewards = inferencer.reward(prompts=[request["prompt"]] * len(paths), image_paths=paths)
            answer = {"mu": [float(row[0].item()) for row in rewards]}
        except Exception as err:  # noqa: BLE001 - reported to the caller, which drops the batch
            answer = {"error": f"{type(err).__name__}: {err}"}
        protocol.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()

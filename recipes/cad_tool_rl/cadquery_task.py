"""The CadQuery task (``renderer="cadquery"``): prompts, the per-episode tool, and the reward.

The first user message shows the target part's text (``target_text``: its full description, its bounding box only,
or nothing; see :func:`recipes.cad_tool_rl.targets.target_text`) and its four rendered views, whose axis views carry
a millimetre grid and rulers. Each turn the policy writes
a CadQuery program in ``<program>...</program>`` (a fenced code block inside the tags is fine); the tool runs it in
the sandbox (:mod:`recipes.cad_tool_rl.cadquery_render`) and replies with the solid's views, drawn in the
target's frame so sizes and positions compare, and the volume IoU with the target; a failed program gets its named
error back as text. The episode's reward is the volume IoU of its last program with the target (0 when it failed).

Importing this module does not import CadQuery; the worker processes do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from recipes.cad_tool_rl import cadquery_render
from recipes.cad_tool_rl.loop import Episode
from recipes.cad_tool_rl.render import RenderError
from recipes.cad_tool_rl.targets import TARGET_TEXTS, Target, make_target, target_text

SYSTEM = (
    "You write CadQuery (Python) programs that build a 3D part. Start with `import cadquery as cq`; you may also "
    "import `math` and `numpy`, nothing else. The program must assign the final solid to a variable named `result` "
    "(a `cq.Workplane` or a `cq.Shape`). Units are millimetres. Put the program in <program>...</program>. The tool "
    "runs it and shows you four views of your solid (iso, front from -Y, top from +Z, right from +X) at the same "
    "scale as the target views, with the volume IoU against the target, or the error if the program failed. The "
    "front, top and right views are orthographic and carry scale on their background: a faint grid line every 10 mm, "
    "a brighter one every 50 mm and the brightest through the origin, plus rulers on the bottom and left edges with "
    "a tick every 1 mm (5 mm on large parts), longer every 5 mm and longest every 10 mm. Revise until your part "
    "matches the target, then reply without a program block."
)


def strip_fence(program: str) -> str:
    """The code inside a fenced block (```python ... ```) when the program is one, else the program unchanged."""
    text = program.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        body = text[first_newline + 1:] if first_newline >= 0 else ""
        end = body.rfind("```")
        return body[:end] if end >= 0 else body
    return program


@dataclass
class CadQueryTool:
    """The per-episode tool: runs a program against the episode's target and keeps the last result for the reward."""

    target: Target
    timeout_s: float = cadquery_render.DEFAULT_TIMEOUT_S
    image_size: int = cadquery_render.DEFAULT_IMAGE_SIZE
    allow_unsandboxed: bool = False
    score_timeout_s: float = cadquery_render.DEFAULT_SCORE_TIMEOUT_S
    results: list = field(default_factory=list)
    programs: list = field(default_factory=list)  # the text of each program run, in step with ``results``

    def render(self, program: str) -> list[bytes]:
        """The views of the program's solid; raises ``RenderError`` with the named error when it fails.

        Returns:
            One PNG per view in ``cadquery_render.VIEWS``.

        Raises:
            RenderError: The program did not run or did not produce a valid solid.
        """
        program = strip_fence(program)
        result = cadquery_render.run_program(
            program,
            timeout_s=self.timeout_s,
            target_brep=self.target["solid"],
            frame=self.target["frame"],
            image_size=self.image_size,
            allow_unsandboxed=self.allow_unsandboxed,
            score_timeout_s=self.score_timeout_s,
        )
        result.brep = None  # scored already; a step's BREPs would otherwise add up to gigabytes
        self.programs.append(program)
        self.results.append(result)
        if not result.ok:
            raise RenderError(result.error)
        return list(result.images)

    def note(self) -> str:
        """Text appended to a successful tool reply.

        Returns:
            The last program's IoU with the target, as a clause, or an empty string when it failed.
        """
        if not self.results or not self.results[-1].ok:
            return ""
        return f"; volume IoU with the target {self.results[-1].reward:.3f}"

    def reward(self) -> float:
        """The last program's score against the target: its volume IoU, or 0 if it failed or none ran."""
        return self.results[-1].reward if self.results else 0.0


def make_problem(seed: int, *, image_size: int = cadquery_render.DEFAULT_IMAGE_SIZE,
                 allow_unsandboxed: bool = False, salt: str = "") -> dict:
    """The CadQuery problem for ``seed``: the built :class:`Target` and its views (``problem["target"]``).

    ``salt`` keys the target generator (see :func:`recipes.cad_tool_rl.targets.make_target`).

    Returns:
        A problem dict with ``seed``, ``renderer`` (``"cadquery"``), ``program`` (the reference source),
        ``description``, ``target`` (the target views) and ``target_part`` (the :class:`Target`).
    """
    target = make_target(seed, salt).build(image_size=image_size, allow_unsandboxed=allow_unsandboxed)
    return {
        "seed": seed,
        "renderer": "cadquery",
        "program": target.program,
        "description": target.description,
        "target": list(target.views),
        "target_part": target,
    }


def new_episode(problem: dict, *, timeout_s: float = cadquery_render.DEFAULT_TIMEOUT_S,
                image_size: int = cadquery_render.DEFAULT_IMAGE_SIZE,
                allow_unsandboxed: bool = False,
                score_timeout_s: float = cadquery_render.DEFAULT_SCORE_TIMEOUT_S,
                target_text_mode: str = "bbox") -> Episode:
    """An episode whose first user message gives the target's text (per ``target_text_mode``) and views."""
    parts: list[dict] = [{"type": "text", "text": prompt_text(problem["target_part"], target_text_mode)}]
    parts.extend({"type": "image", "data": image} for image in problem["target"])
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}]
    tool = CadQueryTool(
        problem["target_part"],
        timeout_s=timeout_s,
        image_size=image_size,
        allow_unsandboxed=allow_unsandboxed,
        score_timeout_s=score_timeout_s,
    )
    return Episode(problem=problem, messages=messages, image_turns=[0] * len(problem["target"]), tool=tool)


def prompt_text(target: Target, mode: str = "bbox") -> str:
    """The first user message's text for ``target``, before its views; ``mode`` is one of ``TARGET_TEXTS``.

    Returns:
        ``"Build this part: <description> Target views (...):"`` for ``"full"``, the same with the bounding-box text
        for ``"bbox"``, and ``"Build the part in these target views (...):"`` for ``"none"``.

    Raises:
        ValueError: ``mode`` is not one of ``TARGET_TEXTS``.
    """
    if mode not in TARGET_TEXTS:
        raise ValueError(f"target_text must be one of {TARGET_TEXTS}, got {mode!r}")
    views = ", ".join(cadquery_render.VIEWS)
    text = target_text(target, mode)
    if not text:
        return f"Build the part in these target views ({views}):"
    return f"Build this part: {text} Target views ({views}):"


def program_records(episodes) -> list[dict]:
    """One record per program the episodes' tools ran: the text that ran, its result kind, reward and error.

    Returns:
        Dicts with ``seed``, ``episode`` (index in ``episodes``), ``call`` (the tool call's index in its episode),
        ``program``, ``ok``, ``error_kind``, ``reward``, ``error`` and ``seconds``.
    """
    records = []
    for index, episode in enumerate(episodes):
        tool = episode.tool
        if tool is None:
            continue
        for call, (program, result) in enumerate(zip(tool.programs, tool.results, strict=False)):
            records.append({
                "seed": episode.problem.get("seed"),
                "episode": index,
                "call": call,
                "program": program,
                "ok": bool(result.ok),
                "error_kind": result.error_kind,
                "reward": result.reward,
                "error": result.error,
                "seconds": round(float(result.seconds), 3),
            })
    return records


def episode_stats(episodes) -> dict[str, float]:
    """Over every program the episodes' tools ran: how many, the share that ran, and the mean IoU of those that ran.

    ``scorer_timeouts`` counts programs that ran but whose scoring took longer than its deadline (they score 0). A
    program can cause one on purpose (a solid that is slow to fuse or intersect), so a nonzero value means the
    scorer needs more time or fewer workers, or the policy has found slow solids.

    Returns:
        ``programs``, ``program_ok_rate``, ``iou_mean_ok`` (0 when none ran) and ``scorer_timeouts``.
    """
    results = [result for episode in episodes if episode.tool is not None for result in episode.tool.results]
    ok = [result for result in results if result.ok]
    return {
        "programs": float(len(results)),
        "program_ok_rate": len(ok) / len(results) if results else 0.0,
        "iou_mean_ok": sum(result.reward for result in ok) / len(ok) if ok else 0.0,
        "scorer_timeouts": float(sum(result.error_kind == "scorer_timeout" for result in results)),
    }

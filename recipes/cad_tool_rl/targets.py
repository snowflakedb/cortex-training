"""Seeded target parts for the CadQuery task: our own parametric generator, no external data.

``make_target(seed, salt)`` picks a part family and its dimensions from a ``random.Random`` keyed by the seed and a
salt (the empty salt gives ``random.Random(seed)``; training passes a per-run secret), in integer millimetres so
the source text is the same on every platform. It returns a :class:`Target` holding the reference CadQuery
program, two texts for the prompt (the full description, and the bounding box alone: see :func:`target_text`), and,
once built, its rendered views and its solid. Families, each with variants so the family is not obvious from its size:

- ``plate``: a rectangular plate with one hole, a grid of holes, a bolt circle of 3 to 8 holes (with or without a
  centre hole) or one to three slots; holes plain or counterbored; corners plain, rounded or top edges chamfered.
- ``l_bracket``: an L-shaped bracket with one or two holes in each leg, with or without two corner ribs.
- ``flange``: a round flange with a hub, a bore and a bolt circle of 3 to 8 plain or counterbored holes, with or
  without a chamfered rim.
- ``stepped_shaft``: a shaft of two to four coaxial cylinders, with or without a chamfered end and a through bore.

Every feature parameter changes at least one view. Seeds from :data:`EVAL_SEED_START` on are the held-out split
(whatever the salt); training uses seeds below it.
"""

from __future__ import annotations

import copy
import hashlib
import random

FAMILIES = ("plate", "l_bracket", "flange", "stepped_shaft")
# Seeds at or above this are held out for evaluation.
EVAL_SEED_START = 1_000_000


def is_eval_seed(seed: int) -> bool:
    """Whether ``seed`` belongs to the held-out split."""
    return int(seed) >= EVAL_SEED_START


class Target(dict):
    """A target part, as a ``dict``: its reference program and description, and its views and solid once built.

    Keys: ``seed``, ``family``, ``program``, ``description`` (every feature), ``bbox_text`` (the bounding box only),
    ``size`` (the bounding box's X, Y and Z extents in mm), ``params`` and ``split`` are set at once; ``views``
    (one PNG per view), ``solid`` (a BREP string), ``frame`` (``(cx, cy, cz, radius)``) and ``volume`` are added by
    :meth:`build`, which reading any of them (by key, :meth:`get` or attribute) runs first. Every key is also an
    attribute (``target.program``).
    """

    _LAZY = ("views", "solid", "frame", "volume")

    def __init__(self, *, seed: int, family: str, program: str, description: str, params: dict,
                 size: tuple = (), bbox_text: str = ""):
        """The unbuilt target for ``seed``."""
        super().__init__(
            seed=int(seed), family=family, program=program, description=description, params=params,
            size=tuple(size), bbox_text=bbox_text, split="eval" if is_eval_seed(seed) else "train",
        )

    def __missing__(self, key: str):
        """Build the part for a lazy key; any other missing key is a ``KeyError``.

        Raises:
            KeyError: ``key`` is not a key of a target.
        """
        if key not in self._LAZY:
            raise KeyError(key)
        self.build()
        return dict.__getitem__(self, key)

    def __contains__(self, key: object) -> bool:
        """Whether ``key`` is a key of a target (the lazy keys count before the part is built)."""
        return key in self._LAZY or dict.__contains__(self, key)

    def __getattr__(self, name: str):
        """``self[name]`` for a key.

        Raises:
            AttributeError: ``name`` is not a key of a target.
        """
        if name.startswith("_") or name not in self:
            raise AttributeError(name)
        return self[name]

    def get(self, key, default=None):
        """``self[key]`` (building the part for a lazy key), or ``default`` for an unknown key."""
        return self[key] if key in self else default  # noqa: SIM401 (self.get is this method)

    @property
    def built(self) -> bool:
        """Whether the views and solid are there."""
        return dict.__contains__(self, "solid")

    def build(self, *, timeout_s: float = 60.0, image_size: int = 256, allow_unsandboxed: bool = False):
        """Run the reference program in the sandbox and keep its views, solid, frame and volume.

        Returns:
            This target.

        Raises:
            RuntimeError: The reference program did not run (a bug in the generator or a broken install).
        """
        if self.built:
            return self
        from recipes.cad_tool_rl import cadquery_render

        result = cadquery_render.run_program(
            self["program"],
            timeout_s=timeout_s,
            image_size=image_size,
            allow_unsandboxed=allow_unsandboxed,
            _reference=True,  # its own worker: no policy program's process ever holds a reference program
        )
        if not result.ok:
            raise RuntimeError(f"target seed {self['seed']} ({self['family']}) did not build: {result.error}")
        xmin, ymin, zmin, xmax, ymax, zmax = result.bbox
        radius = 0.5 * ((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2) ** 0.5
        self.update(
            views=result.images,
            solid=result.brep,
            frame=((xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2, radius),
            volume=result.volume,
        )
        return self


_HEADER = "import cadquery as cq\n\n"
# What the prompt says about the target: "full" (every feature and dimension), "bbox" (the bounding box's extents
# and where it sits, nothing about the features) or "none" (nothing; the views alone).
TARGET_TEXTS = ("full", "bbox", "none")
_AXIS_PLACEMENT = {"centre": "centred on {axis}=0", "start": "from {axis}=0 to {axis}={size}"}


def _hole_text(p: dict, d: int, count: str, noun: str = "through-hole") -> str:
    """``"<count> <noun>s of <d> mm diameter"`` (``"one <d> mm diameter <noun>"`` for one), with any counterbore."""
    text = f"one {d} mm diameter {noun}" if count == "one" else f"{count} {noun}s of {d} mm diameter"
    if p["cbore_d"]:
        text += f", counterbored {p['cbore_d']} mm in diameter and {p['cbore_depth']} mm deep"
    return text


def _hole_call(p: dict, d: int) -> str:
    return f"cboreHole({d}, {p['cbore_d']}, {p['cbore_depth']})" if p["cbore_d"] else f"hole({d})"


def _cbore(rng: random.Random, d: int, thickness: int, chance: float, widen: tuple[int, int], keep: int) -> dict:
    """Counterbore parameters (``cbore_d`` 0 for a plain hole).

    The depth is at most half the counterbore's diameter, so the iso view (about 35 degrees above the horizontal)
    still sees part of its floor and the depth shows.
    """
    if thickness >= keep + 3 and rng.random() < chance:
        cbore_d = d + 2 * rng.randint(*widen)
        return {"cbore_d": cbore_d, "cbore_depth": rng.randint(2, max(2, min(thickness - keep, cbore_d // 2)))}
    return {"cbore_d": 0, "cbore_depth": 0}


# Each family: a sampler draws the parameters from the seeded generator, a builder writes the program and texts from
# them (so a test can change one parameter and rebuild), and FEATURES lists the parameters that shape the part.


def _plate_params(rng: random.Random) -> dict:
    p: dict = {"pattern": rng.choice(("single", "grid", "grid", "bolt_circle", "slots"))}
    p["thickness"] = rng.randint(4, 14)
    p["d"] = rng.randint(3, 8)
    p.update(_cbore(rng, p["d"], p["thickness"], 0.4 if p["pattern"] != "slots" else 0.0, (2, 4), 3))
    head = p["cbore_d"] or p["d"]
    if p["pattern"] == "bolt_circle":
        p["n"] = rng.randint(3, 8)
        p["pcd_r"] = head // 2 + rng.randint(6, 20) + p["n"]
        p["centre_d"] = rng.randint(4, max(4, p["pcd_r"] - head)) if rng.random() < 0.5 else 0
        p["margin_x"], p["margin_y"] = rng.randint(5, 12), rng.randint(5, 12)
    elif p["pattern"] == "slots":
        p["n"] = rng.randint(1, 3)
        p["slot_w"] = rng.randint(4, 10)
        p["slot_len"] = p["slot_w"] + rng.randint(8, 30)
        p["pitch"] = p["slot_w"] + rng.randint(6, 16)
        p["margin_x"], p["margin_y"] = rng.randint(6, 14), rng.randint(6, 14)
    else:
        p["nx"], p["ny"] = (1, 1) if p["pattern"] == "single" else (rng.randint(1, 4), rng.randint(2, 3))
        p["sx"], p["sy"] = rng.randint(head + 6, head + 18), rng.randint(head + 6, head + 18)
        p["margin_x"] = rng.randint(head // 2 + 6, head // 2 + 14)
        p["margin_y"] = rng.randint(head // 2 + 6, head // 2 + 14)
    p["edge"] = rng.choice(("none", "none", "fillet", "chamfer"))
    p["edge_size"] = {"none": 0, "fillet": rng.randint(2, 5), "chamfer": rng.randint(1, min(2, p["thickness"] - 2))}[
        p["edge"]
    ]
    return p


def _plate(p: dict) -> tuple[str, str, tuple, tuple]:
    thickness, d = p["thickness"], p["d"]
    head = p["cbore_d"] or d
    if p["pattern"] == "bolt_circle":
        n, pcd_r, centre_d = p["n"], p["pcd_r"], p["centre_d"]
        length = 2 * (pcd_r + head // 2 + p["margin_x"])
        width = 2 * (pcd_r + head // 2 + p["margin_y"])
        cut = f"    .faces(\">Z\").workplane().polarArray({pcd_r}, 0, 360, {n}).{_hole_call(p, d)}\n"
        features = (
            f"{_hole_text(p, d, str(n))} along Z, equally spaced on a {pcd_r} mm radius circle around the centre "
            "starting on the +X axis"
        )
        if centre_d:
            cut += f"    .faces(\">Z\").workplane().hole({centre_d})\n"
            features += f", and a {centre_d} mm diameter through-hole at the centre"
    elif p["pattern"] == "slots":
        n, slot_w, slot_len, pitch = p["n"], p["slot_w"], p["slot_len"], p["pitch"]
        length = slot_len + 2 * p["margin_x"]
        width = (n - 1) * pitch + slot_w + 2 * p["margin_y"]
        cut = f"    .faces(\">Z\").workplane().rarray(1, {pitch}, 1, {n}).slot2D({slot_len}, {slot_w}).cutThruAll()\n"
        spacing = f", spaced {pitch} mm apart in Y and centred on the plate" if n > 1 else " at the plate's centre"
        features = (
            f"{'one through-slot' if n == 1 else f'{n} through-slots'} along X, {'each ' if n > 1 else ''}"
            f"{slot_len} mm long overall and {slot_w} mm wide with round ends{spacing}"
        )
    else:
        nx, ny, sx, sy = p["nx"], p["ny"], p["sx"], p["sy"]
        length = (nx - 1) * sx + 2 * p["margin_x"]
        width = (ny - 1) * sy + 2 * p["margin_y"]
        cut = f"    .faces(\">Z\").workplane().rarray({sx}, {sy}, {nx}, {ny}).{_hole_call(p, d)}\n"
        if nx == ny == 1:
            features = f"{_hole_text(p, d, 'one')}, along Z at its centre"
        else:
            features = (
                f"a {nx} x {ny} grid (X by Y) of {_hole_text(p, d, 'many')[5:]} along Z, spaced {sx} mm in X and "
                f"{sy} mm in Y, the grid centred on the plate"
            )
    if p["cbore_d"]:
        features += ", the counterbores in the top (+Z) face"
    shape = f"    cq.Workplane(\"XY\").box({length}, {width}, {thickness})\n"
    corners = ""
    if p["edge"] == "fillet":
        shape += f"    .edges(\"|Z\").fillet({p['edge_size']})\n"
        corners = f", its four vertical corners rounded to a {p['edge_size']} mm radius"
    elif p["edge"] == "chamfer":
        shape += f"    .edges(\">Z\").chamfer({p['edge_size']})\n"
        corners = f", its top outer edges chamfered {p['edge_size']} mm"
    program = _HEADER + "result = (\n" + shape + cut + ")\n"
    description = (
        f"A rectangular plate {length} mm long (X), {width} mm wide (Y) and {thickness} mm thick (Z), centred on the "
        f"origin{corners}, with {features}."
    )
    p.update(length=length, width=width)
    return program, description, (length, width, thickness), ("centre", "centre", "centre")


def _plate_features(p: dict) -> list[str]:
    keys = ["thickness", "margin_x", "margin_y"]
    if p["pattern"] != "slots":
        keys.append("d")
    if p["cbore_d"]:
        keys += ["cbore_d", "cbore_depth"]
    keys += {
        "bolt_circle": ["n", "pcd_r"] + (["centre_d"] if p.get("centre_d") else []),
        "slots": ["n", "slot_w", "slot_len"] + (["pitch"] if p.get("n", 1) > 1 else []),
        "grid": ["nx", "ny", "sx", "sy"],
        "single": [],
    }[p["pattern"]]
    if p["pattern"] == "grid":
        keys = [k for k in keys if not (k == "sx" and p["nx"] == 1) and not (k == "sy" and p["ny"] == 1)]
    if p["edge"] != "none":
        keys.append("edge_size")
    return keys


def _l_bracket_params(rng: random.Random) -> dict:
    p: dict = {"base": rng.randint(30, 80), "height": rng.randint(25, 70), "width": rng.randint(20, 56)}
    p["t"] = rng.randint(4, 10)
    p["rib_t"] = rng.randint(3, 5) if p["width"] >= 30 and rng.random() < 0.5 else 0
    p["d"] = rng.randint(4, min(10, p["width"] - 8 - 2 * p["rib_t"]))
    width, d, rib_t = p["width"], p["d"], p["rib_t"]
    p["pair"] = int(width // 4 - d // 2 >= 2 and d <= width // 2 - 2 * rib_t - 2 and rng.random() < 0.5)
    if rib_t:
        p["rib_x"] = rng.randint(8, p["base"] - p["t"] - 4)
        p["rib_z"] = rng.randint(8, p["height"] - p["t"] - 4)
    return p


def _l_bracket(p: dict) -> tuple[str, str, tuple, tuple]:
    base, height, width, t, d, rib_t = p["base"], p["height"], p["width"], p["t"], p["d"], p["rib_t"]
    ys = (-(width // 4), width // 4) if p["pair"] else (0,)
    base_hole_x = t + (base - t) // 2
    wall_hole_z = t + (height - t) // 2
    lines = [
        f"base = cq.Workplane(\"XY\").box({base}, {width}, {t}, centered=(False, True, False))\n",
        f"wall = cq.Workplane(\"XY\").box({t}, {width}, {height}, centered=(False, True, False))\n",
        "result = base.union(wall)\n",
    ]
    rib_text = ""
    if rib_t:
        rib_x, rib_z = p["rib_x"], p["rib_z"]
        y_rib = width / 2 - rib_t / 2
        lines.append(
            f"rib = cq.Workplane(\"XZ\").polyline([({t}, {t}), ({t + rib_x}, {t}), ({t}, {t + rib_z})]).close()"
            f".extrude({rib_t} / 2, both=True)\n"
        )
        lines.append(f"result = result.union(rib.translate((0, {y_rib}, 0))).union(rib.translate((0, -{y_rib}, 0)))\n")
        rib_text = (
            f" Two triangular ribs {rib_t} mm thick, flush with the bracket's two Y faces, fill the inside corner: "
            f"each runs {rib_x} mm along the base and {rib_z} mm up the upright from the inner faces."
        )
    for y in ys:
        lines.append(f"result = result.cut(cq.Workplane(\"XY\").center({base_hole_x}, {y}).circle({d} / 2).extrude({t}))\n")
        lines.append(f"result = result.cut(cq.Workplane(\"YZ\").center({y}, {wall_hole_z}).circle({d} / 2).extrude({t}))\n")
    program = _HEADER + "".join(lines)
    where = "on the Y=0 line" if len(ys) == 1 else f"at Y={ys[0]} and Y={ys[1]}"
    count, plural = ("one", "") if len(ys) == 1 else ("two", "s")
    description = (
        f"An L-bracket of {t} mm thick plate, {width} mm wide in Y and centred on Y=0: a base leg {base} mm long "
        f"along +X lying on Z=0 to Z={t}, and an upright leg {height} mm tall along +Z standing at X=0 to X={t}. "
        f"Each leg has {count} {d} mm through-hole{plural} {where}: the base hole{plural} at X={base_hole_x}, the "
        f"upright hole{plural} at Z={wall_hole_z}.{rib_text}"
    )
    p["hole_ys"] = list(ys)
    return program, description, (base, width, height), ("start", "centre", "start")


def _l_bracket_features(p: dict) -> list[str]:
    return ["base", "height", "width", "t", "d"] + (["rib_t", "rib_x", "rib_z"] if p["rib_t"] else [])


def _flange_params(rng: random.Random) -> dict:
    p: dict = {"bolt_d": rng.randint(4, 10), "hub_r": rng.randint(10, 30)}
    p["bore"] = rng.randint(6, 2 * p["hub_r"] - 8)
    p["thickness"] = rng.randint(5, 14)
    p.update(_cbore(rng, p["bolt_d"], p["thickness"], 0.4, (2, 3), 4))
    head = p["cbore_d"] or p["bolt_d"]
    p["pcd_r"] = p["hub_r"] + head // 2 + rng.randint(4, 12)
    p["outer_r"] = p["pcd_r"] + head // 2 + rng.randint(4, 12)
    p["hub_h"] = rng.randint(5, 25)
    p["n"] = rng.randint(3, 8)
    p["chamfer"] = rng.randint(1, 2) if rng.random() < 0.4 else 0
    return p


def _flange(p: dict) -> tuple[str, str, tuple, tuple]:
    outer_r, thickness, hub_r, hub_h = p["outer_r"], p["thickness"], p["hub_r"], p["hub_h"]
    bore, n, bolt_d, pcd_r, chamfer = p["bore"], p["n"], p["bolt_d"], p["pcd_r"], p["chamfer"]
    lines = [f"    cq.Workplane(\"XY\").circle({outer_r}).extrude({thickness})"]
    if chamfer:
        lines.append(f"    .faces(\">Z\").edges().chamfer({chamfer})")
    # The bolt holes (and any counterbores) go in from the disc's top face, before the hub, so the iso view shows
    # them; a counterbore from the underside would be seen by no view.
    lines.append(f"    .faces(\">Z\").workplane().polarArray({pcd_r}, 0, 360, {n}).{_hole_call(p, bolt_d)}")
    lines.append(f"    .faces(\">Z\").workplane().circle({hub_r}).extrude({hub_h})")
    lines.append(f"    .faces(\">Z\").workplane().hole({bore})")
    program = _HEADER + "result = (\n" + "\n".join(lines) + "\n)\n"
    holes = _hole_text(p, bolt_d, str(n), "bolt hole")
    if p["cbore_d"]:
        holes += " from the disc's top face,"
    description = (
        f"A round flange: a disc of radius {outer_r} mm and thickness {thickness} mm on Z=0 to Z={thickness}, "
        f"centred on the Z axis{f', its top outer edge chamfered {chamfer} mm' if chamfer else ''}, with a hub of "
        f"radius {hub_r} mm rising {hub_h} mm above it, a {bore} mm diameter bore through both along Z, and "
        f"{holes} through the disc, equally spaced on a {pcd_r} mm radius circle starting on the +X axis."
    )
    return program, description, (2 * outer_r, 2 * outer_r, thickness + hub_h), ("centre", "centre", "start")


def _flange_features(p: dict) -> list[str]:
    keys = ["outer_r", "thickness", "hub_r", "hub_h", "bore", "n", "bolt_d", "pcd_r"]
    if p["cbore_d"]:
        keys += ["cbore_d", "cbore_depth"]
    return keys + (["chamfer"] if p["chamfer"] else [])


def _stepped_shaft_params(rng: random.Random) -> dict:
    steps = rng.randint(2, 4)
    radii, lengths = [], []
    radius = rng.randint(10, 25)
    for _ in range(steps):
        radii.append(radius)
        lengths.append(rng.randint(8, 40))
        radius = max(4, radius - rng.randint(2, 6))
    p: dict = {"radii": radii, "lengths": lengths}
    p["chamfer"] = rng.randint(1, min(2, radii[-1] - 2, lengths[-1] - 2)) if rng.random() < 0.5 else 0
    # A bore runs right through (a blind bore's depth would show in no view).
    p["bore"] = rng.randint(2, max(2, 2 * min(radii) - 6)) if rng.random() < 0.4 else 0
    return p


def _stepped_shaft(p: dict) -> tuple[str, str, tuple, tuple]:
    radii, lengths, chamfer, bore = p["radii"], p["lengths"], p["chamfer"], p["bore"]
    lines = [f"    cq.Workplane(\"XY\").circle({radii[0]}).extrude({lengths[0]})"]
    for r, length in zip(radii[1:], lengths[1:]):
        lines.append(f"    .faces(\">Z\").workplane().circle({r}).extrude({length})")
    if chamfer:
        lines.append(f"    .faces(\">Z\").chamfer({chamfer})")
    if bore:
        lines.append(f"    .faces(\">Z\").workplane().hole({bore})")
    program = _HEADER + "result = (\n" + "\n".join(lines) + "\n)\n"
    sections = ", then ".join(f"radius {r} mm for {length} mm" for r, length in zip(radii, lengths))
    extra = f" Its top end is chamfered {chamfer} mm." if chamfer else ""
    if bore:
        extra += f" A {bore} mm diameter bore runs through it along the axis."
    description = (
        f"A stepped shaft of {len(radii)} coaxial cylinders along +Z starting at Z=0, centred on the Z axis: "
        f"{sections}.{extra}"
    )
    return program, description, (2 * radii[0], 2 * radii[0], sum(lengths)), ("centre", "centre", "start")


def _stepped_shaft_features(p: dict) -> list[str]:
    keys = [f"radii.{i}" for i in range(len(p["radii"]))] + [f"lengths.{i}" for i in range(len(p["lengths"]))]
    return keys + (["chamfer"] if p["chamfer"] else []) + (["bore"] if p["bore"] else [])


_SAMPLERS = {
    "plate": _plate_params, "l_bracket": _l_bracket_params, "flange": _flange_params,
    "stepped_shaft": _stepped_shaft_params,
}
_BUILDERS = {"plate": _plate, "l_bracket": _l_bracket, "flange": _flange, "stepped_shaft": _stepped_shaft}
_FEATURES = {
    "plate": _plate_features, "l_bracket": _l_bracket_features, "flange": _flange_features,
    "stepped_shaft": _stepped_shaft_features,
}


def _bbox_text(size: tuple, placement: tuple) -> str:
    axes = "; ".join(
        f"{axis}: {extent} mm, {_AXIS_PLACEMENT[where].format(axis=axis, size=extent)}"
        for axis, extent, where in zip("XYZ", size, placement)
    )
    return f"The part's bounding box is {axes}. Read its shape and features from the views."


def target_text(target: Target, mode: str) -> str:
    """What the prompt says about ``target`` for ``mode`` in :data:`TARGET_TEXTS`.

    ``"full"`` is the description of every feature and dimension; ``"bbox"`` gives only the bounding box's extents
    in X, Y and Z and, per axis, whether the part is centred on 0 or starts at 0; ``"none"`` is empty.

    Returns:
        The text (no trailing space).

    Raises:
        ValueError: ``mode`` is not one of :data:`TARGET_TEXTS`.
    """
    if mode == "full":
        return target["description"]
    if mode == "bbox":
        return target["bbox_text"]
    if mode == "none":
        return ""
    raise ValueError(f"target_text must be one of {TARGET_TEXTS}, got {mode!r}")


def _rng(seed: int, salt: str) -> random.Random:
    if not salt:
        return random.Random(seed)
    digest = hashlib.sha256(f"{salt}\0{seed}".encode()).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def make_target(seed: int, salt: str = "") -> Target:
    """The target part for ``seed`` (and ``salt``): the same seed and salt give the same program and texts everywhere.

    ``salt`` keys the generator: training passes a secret drawn at the start of each run (see ``train.py``), so a
    policy that knows this generator still can't rebuild a target from its seed range or its bounding box. The
    empty salt (the default, used by the tests) is the public generator. Seeds at or above
    :data:`EVAL_SEED_START` are the held-out split whatever the salt. The part's views and solid are built (in the
    sandbox) the first time they are read, or by :meth:`Target.build`.

    Returns:
        The :class:`Target`.
    """
    seed = int(seed)
    rng = _rng(seed, salt)
    family = FAMILIES[rng.randrange(len(FAMILIES))]
    return target_from_params(seed, family, _SAMPLERS[family](rng))


def target_from_params(seed: int, family: str, params: dict) -> Target:
    """The target of ``family`` built from ``params`` (as :func:`make_target` draws them; a test may change one).

    Returns:
        The :class:`Target`.
    """
    params = copy.deepcopy(params)
    program, description, size, placement = _BUILDERS[family](params)
    return Target(
        seed=seed, family=family, program=program, description=description, params=params,
        size=size, bbox_text=_bbox_text(size, placement),
    )


def feature_keys(target: Target) -> list[str]:
    """The parameters that shape ``target``'s part (``"radii.0"`` names a list item); each changes some view.

    Returns:
        The keys of ``target["params"]``.
    """
    return _FEATURES[target["family"]](target["params"])

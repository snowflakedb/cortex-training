# Licenses: the CadQuery task

What the CadQuery task (`renderer="cadquery"`) uses, and under which license. The stub task (the default) imports
none of these beyond Pillow, which the recipe already used.

| Name | Kind | License |
| --- | --- | --- |
| cadquery | dependency | Apache-2.0 |
| OCP | dependency | Apache-2.0 |
| cadquery-ocp | dependency | Apache-2.0 |
| OpenCascade Technology (bundled in the cadquery-ocp wheel) | dependency | LGPL-2.1-only WITH OCCT-exception-1.0 |
| numpy | dependency | BSD-3-Clause |
| PIL | dependency | MIT-CMU |
| pillow | dependency | MIT-CMU |
| scipy | dependency | BSD-3-Clause |
| casadi (installed by cadquery, not imported here) | dependency | LGPL-3.0-or-later |
| ezdxf (installed by cadquery) | dependency | MIT |
| nlopt (installed by cadquery) | dependency | LGPL-2.1-or-later |
| multimethod (installed by cadquery) | dependency | Apache-2.0 |
| runtype (installed by cadquery) | dependency | MIT |
| pyparsing (installed by cadquery) | dependency | MIT |
| numba (installed by cadquery) | dependency | BSD-2-Clause |
| llvmlite (installed by cadquery) | dependency | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| trame, trame-components (installed by cadquery) | dependency | Apache-2.0 |
| trame-vtk (installed by cadquery) | dependency | BSD-3-Clause |
| trame-vuetify (installed by cadquery) | dependency | MIT |
| vtk (installed by cadquery) | dependency | BSD-3-Clause |
| Target parts (`targets.py`, our own seeded generator) | data | Apache-2.0 |

Rows named `OCP` and `PIL` are the import names of the cadquery-ocp and Pillow distributions.

What each file imports:

- `cadquery_render.py`: `cadquery` and `OCP` (from cadquery-ocp), `numpy` and `PIL` (Pillow) for the renderer, and
  `scipy` for the optional Chamfer fallback, all in its worker processes only; the rest is the standard library.
- `targets.py` and `cadquery_task.py`: the standard library and this recipe's own modules.

Notes:

- The license strings come from each package's PyPI metadata (license expression or classifier) for the versions
  `cadquery==2.8.0` installs (cadquery-ocp 7.9.3.1.1, numpy 2.5.5, Pillow 13.0.0, scipy 1.18.1, numba 0.68.1,
  llvmlite 0.50.0). Where the metadata gives only a classifier ("BSD License"), the id is from the package's license
  file. numpy is BSD-3-Clause for its own code; its full expression is
  `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` (bundled components). scipy bundles other permissive
  (BSD-style) code.
- OpenCascade Technology is LGPL-2.1 with the OCCT exception, casadi is LGPL-3.0-or-later and nlopt is
  LGPL-2.1-or-later (the nlopt wheel's metadata says MIT, which covers only parts of it). All three are installed from
  PyPI as dependencies, not redistributed by this repository. matplotlib's license is its own PSF-based text, so it
  is listed as `LicenseRef-matplotlib`.
- No package or data here is under a non-commercial, no-derivatives or share-alike license.
- Data: there is no external data. Every target part is a parametric program written by `targets.make_target(seed)`
  from `random.Random` (keyed by the seed and, in training, a per-run salt), released with this repository under its Apache-2.0 license. No CAD corpus or public
  CAD collection is used, read or downloaded.

## Everything `pip install cadquery==2.8.0` installs

The full set of packages a fresh `pip install cadquery==2.8.0` brings in (cadquery and its required dependencies,
followed recursively; no extras), with the versions resolved on 2026-12-25 and the SPDX id of each. Where the
metadata gives only a classifier or a license text, the id is from the package's license file. None is imported by
the stub task; the CadQuery task imports only the packages in the first table.

| Package (version) | License (SPDX) |
| --- | --- |
| aiohappyeyeballs (2.7.1) | PSF-2.0 |
| aiohttp (3.14.5) | Apache-2.0 AND MIT |
| aiosignal (1.4.0) | Apache-2.0 |
| attrs (26.1.0) | MIT |
| cadquery (2.8.0) | Apache-2.0 |
| cadquery-ocp (7.9.3.1.1) | Apache-2.0 (bundles OpenCascade Technology: LGPL-2.1-only WITH OCCT-exception-1.0) |
| cadquery-ocp-proxy (7.9.3.1.1) | Apache-2.0 |
| casadi (3.8.2) | LGPL-3.0-or-later |
| contourpy (1.4.0) | BSD-3-Clause |
| cycler (0.12.1) | BSD-3-Clause |
| ezdxf (1.4.5) | MIT |
| fonttools (4.69.1) | MIT |
| frozenlist (1.8.0) | Apache-2.0 |
| idna (3.22) | BSD-3-Clause |
| kiwisolver (1.5.1) | BSD-3-Clause |
| llvmlite (0.50.0) | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| matplotlib (3.11.2) | LicenseRef-matplotlib (PSF-based, not PSF-2.0 itself) |
| more-itertools (11.2.1) | MIT |
| msgpack (1.2.4) | Apache-2.0 |
| multidict (7.3.0) | Apache-2.0 |
| multimethod (1.12) | Apache-2.0 |
| nlopt (2.11.0) | LGPL-2.1-or-later (its wheel metadata says MIT; the library is LGPL) |
| numba (0.68.1) | BSD-2-Clause |
| numpy (2.5.5) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| packaging (26.4) | Apache-2.0 OR BSD-2-Clause |
| pillow (13.0.0) | MIT-CMU |
| propcache (0.5.4) | Apache-2.0 |
| pyparsing (3.3.4) | MIT |
| python-dateutil (4.0.0) | BSD-3-Clause |
| PyYAML (6.0.5) | MIT |
| runtype (0.5.3) | MIT |
| scipy (1.18.1) | BSD-3-Clause |
| trame (4.0.0) | Apache-2.0 |
| trame-client (4.1.5) | MIT |
| trame-common (1.3.2) | Apache-2.0 |
| trame-components (2.5.0) | Apache-2.0 |
| trame-server (4.2.0) | Apache-2.0 |
| trame-vtk (2.11.17) | BSD-3-Clause |
| trame-vuetify (3.3.0) | MIT |
| typing_extensions (4.16.0) | PSF-2.0 |
| tzdata (2026.6) | Apache-2.0 |
| vtk (9.6.2) | BSD-3-Clause |
| wslink (2.7.0) | BSD-3-Clause |
| yarl (1.25.1) | Apache-2.0 |

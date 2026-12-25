# CAD tool-loop GRPO (experimental)

Train a vision-language model to write a CAD program in a multi-turn tool loop. Each turn the policy writes a
program in `<program>...</program>`; the tool renders it and returns the PNG views inside the tool message, so later
turns see images. The episode ends when the policy replies without a program or after `max_turns`.

The default task is [CadQuery](#the-cadquery-task-renderercadquery) (`renderer="cadquery"`, needs
`pip install 'cortex-training[cad]'`): the policy writes a CadQuery program for a seeded 3D part, and the reward is
the volume IoU of its solid with the target's. `renderer="stub"` keeps the toy task described next, which needs no
CAD package: a small box/circle/line language rendered by `render.py` (a deterministic pure-Python stub renderer
with PIL), rewarded by the mean pixel IoU of the last render with the target views.

It sends image prompts, so it runs on the same models and media-capable serving image as
[Geometry3K GRPO](../rl_quickstart/geometry_grpo/README.md): Qwen3.6-35B-A3B (the default) and Qwen3.8-27B get its
`EXAMPLE_IMAGE_TAG` as a per-job debug image unless you pass `debug_image_tag=`. It has not run against a live
server yet (`last_validated: null`).

## Why a top-level recipe with its own loop

The shared RL loop in [`rl_quickstart/runner.py`](../rl_quickstart/runner.py) samples one completion per prompt and
scores it: it has no turns, no tool and no rows that grow across turns. Like
[distillation](../distillation/README.md), whose episodes also play several tool turns, this recipe needs its own
episode loop and row building, so it lives at `recipes/cad_tool_rl/` next to `distillation/` rather than as an
`rl_quickstart/<task>/` folder. It still builds its job and batches with the runner's public `job_body`,
`processing_block`, `should_eval` and `should_save` and the helpers in `recipes/utils.py`, so the job and the train
step match an RL quickstart run.

## Default model, data and hardware

- Model: Qwen3.6-35B-A3B with LoRA (`model=Qwen/Qwen3.8-27B` for the dense model, `lora=false` for full weight).
- Data: synthetic. The CadQuery task's targets are seeded parts (`targets.py`, below). With `renderer=stub`, each
  problem is a seeded random target program of `views` views (`task.make_problem`), rendered by the stub renderer.
  Either way `n_train` seeds train, and held-out problems use seeds from 1,000,000 on.
- Hardware: `hardware=h200` by default. The job is built from the model catalog, `rl/overrides.json` and this
  folder's `overrides.json` (see [How a recipe builds its job](../README.md#how-a-recipe-builds-its-job)), so it
  takes the catalog's standard layouts listed in
  [Geometry3K GRPO](../rl_quickstart/geometry_grpo/README.md) (for the default, 8 training GPUs with EP4 and 8
  sampling GPUs with TP1). Pass `job_config=` to use a job file as is.

The prompts come from the model's Hugging Face processor (its chat template and image token); when the full
processor can't load (a missing optional package), the recipe uses the tokenizer and the chat template the model
ships. Each image is an inline PNG chunk that the sampler expands into the model's image tokens.

## Run

```bash
pip install 'cortex-training[cad]'                                   # the default CadQuery task
python -m recipes.cad_tool_rl.train max_turns=5
python -m recipes.cad_tool_rl.train renderer=stub max_turns=5 views=2  # the toy task, no CAD package
```

Without the `cad` extra the default task stops at startup with an error that names the install command and
`renderer=stub`.

Each step plays `group_size` episodes for each of `problems_per_batch` problems (16 by default), turn by turn.

## Program language (`renderer="stub"`)

`box X Y W H`, `circle X Y R` and `line X1 Y1 X2 Y2` on a 64x64 canvas; a line `---` starts a new view, and each
view with a shape is one PNG. So a tool reply holds zero, one or several images. A program that does not parse
returns the error to the policy as text.

## The CadQuery task (`renderer="cadquery"`)

The default task. Instead of the toy language above (`renderer="stub"`), the
policy writes a [CadQuery](https://github.com/CadQuery/cadquery) (Python) program that builds a 3D part, the tool runs
it in a sandbox and returns shaded views of the solid, and the reward is the solid's volume IoU with a
seeded target part. `renderer` names the task; it is a different field from `renderer_name` (the chat-template
renderer). Both are in the run's `config.json` (with `target_text`, below), and a CadQuery run also logs
`task/renderer_cadquery=1` and `task/target_text_<value>=1` each step.

Install it:

```bash
pip install 'cortex-training[cad]'      # or: pip install cadquery==2.8.0 (about 1.3 GB installed)
python -m recipes.cad_tool_rl.train max_turns=5
```

On Linux, CadQuery's OpenCascade bindings (OCP) load `libGL.so.1` at import, so install the system's GL library
first (`mesa-libGL` on RHEL, Rocky or Fedora; `libgl1` on Debian or Ubuntu). The sandbox needs bubblewrap
(`bwrap`) with unprivileged user namespaces: `dnf install bubblewrap` or `apt install bubblewrap`. On Ubuntu 23.10
and later AppArmor refuses user namespaces to programs without a profile (`kernel.apparmor_restrict_unprivileged_userns`
is 1), so add an AppArmor profile for `bwrap` or set that sysctl to 0. In a container, user namespaces must be
allowed (Docker's default seccomp profile refuses the calls that make them). The trainer checks the sandbox before it
starts any job and, if none works, stops with the cause and the fix; `allow_unsandboxed=true` skips the check and
runs programs without a sandbox. macOS needs nothing extra (`sandbox-exec` ships with it).

- **Targets** (`targets.py`): `make_target(seed, salt)` picks a family and its variant and integer millimetre
  dimensions from a `random.Random` keyed by the seed and the salt, so a seed and salt give the same program and text
  everywhere. Training draws a fresh secret salt at the start of each run unless `target_salt_file` names a file
  holding one, and logs only its hash (the salt never reaches the prompt, config.json or the workers), so a policy
  that knows the generator can't rebuild a target from its seed range; the tests use the empty salt. Families: a plate (one hole, a
  grid, a bolt circle of 3 to 8 holes with or without a centre hole, or one to three slots; plain or counterbored
  holes; plain, rounded or chamfered edges), an L-bracket (one or two holes per leg, with or without corner ribs), a
  flange (a hub, a bore, 3 to 8 plain or counterbored bolt holes, with or without a chamfered rim) and a stepped
  shaft (two to four steps, with or without a chamfered end and a through bore). Every feature shows in some view:
  counterbores open on a face the iso view sees and are at most half as deep as they are wide, and moving any
  feature parameter by 1 mm changes at least one view (tested). Training uses seeds below 1,000,000; the held-out
  eval uses seeds from 1,000,000 on, whatever the salt. No external data; see [LICENSES.md](LICENSES.md).
- **Prompt** (`target_text`): the first message shows the target's four views and, by `target_text`, `"bbox"` (the
  default): only the bounding box, its X, Y and Z extents and whether each axis is centred on 0 or starts at 0
  ("X: 66 mm, from X=0 to X=66; Y: 36 mm, centred on Y=0; ..."), with no feature, count, size or position named
  (the placement pattern differs between families, so it can hint at one; the views show the family anyway);
  `"none"`: no text about the part; or `"full"`: a description of every feature and dimension, from which the part
  can be written without the views (kept for comparison runs).
- **Program contract**: the program imports only `cadquery`, `math` and `numpy`, and assigns the final solid to
  `result` (a `cq.Workplane` or a `cq.Shape`), inside `<program>...</program>` (a fenced code block inside is fine).
  Anything else fails with a named error (`syntax_error`, `disallowed_import`, `missing_result`, `no_solid`,
  `runtime_error`, `timeout`, ...) that goes back to the policy as the tool's text.
- **Views** (`cadquery_render.py`): a pure-numpy z-buffer rasteriser over `Shape.tessellate()` (no GL, no display):
  iso, front (from -Y), top (from +Z) and right (from +X), Lambert-shaded, 256 px (`cadquery_image_size`). A program's
  views are drawn in the target's frame, so sizes and positions compare with the target's. The front, top and right
  views carry scale on their background, in world millimetres: a grid line every 10 mm (grey 24), a brighter one
  every 50 mm (40) and the lines through the origin (52), and rulers on the bottom and left edges with a tick every
  1 mm (every 5 mm when 1 mm is under 3 pixels), longer every 5 mm and longest every 10 mm (52). The part is drawn
  from grey 60 up, so the marks never hide it. The same solid gives the same PNG bytes. The CadQuery task always shows all four views; `views` applies to the stub task only.
- **Reward**: volume IoU = vol(A ∩ B) / vol(A ∪ B), the intersection by an OpenCascade boolean and the union as
  vol(A) + vol(B) - vol(A ∩ B), after moving both solids so their bounding-box centres meet (a result of several
  solids is fused into one first, so overlaps count once). Scale and orientation
  are not aligned: a part twice the size or turned 90 degrees scores below 1. Both solids must be valid; a failed
  program or a failed boolean scores 0 (`chamfer_fallback=True` in `cadquery_render` scores a failed boolean by
  surface Chamfer distance instead, reported as `metric="chamfer"`). The episode's reward is its last program's IoU,
  computed from its solid, so it counts even when the image cap withholds the render. The tool's reply also tells
  the policy the IoU.
- **Metrics**: each step logs `reward/mean`, `cadquery/programs` (programs run), `cadquery/program_ok_rate` (the
  share that ran), `cadquery/iou_mean_ok` (mean IoU of those that ran) and `cadquery/scorer_timeouts` (programs
  whose scoring ran out of time). A held-out eval (`eval/reward_mean` and
  `eval/cadquery/...` over `n_test` problems) runs before the first step and after the last one (logged at step
  `max_steps` as an eval-only line, without `progress/batch`), besides any `eval_every`. Every eval in a run uses the same
  `n_test` held-out seeds and `eval_temperature` (0, greedy). The salt picks the parts behind those seeds, so eval
  numbers compare only within a run or between runs given the same `target_salt_file`: with a fresh salt each run
  gets a different eval set (at `n_test=8` even the family mix moves).

### Sandbox and its limits

`cadquery_render.run_program` never raises: every failure is `ok=False` with a named error. Three long-lived worker
processes import CadQuery once each (about 2 s warm; a first import can take a minute, under `import_timeout_s`) and
fork a fresh child per request, at most one per CPU at a time. Each worker is a fork server that never holds a
request: the trainer sends it only the request's id and deadline, with two pipes attached, and the forked child
reads its request from one and writes its result to the other, with the trainer at both ends. So a child starts
from a process that has held no program, target or result, and nothing carries over from one program to the next:

- The **program worker**'s child runs the policy's program and sends back only the solid, as a BREP string of at
  most 8 MB. Nothing it sends is trusted: types and sizes are checked, and a malformed result is `child_failed`.
- The **reference worker** runs the targets' own programs (`Target.build`), so no process that runs policy code ever
  holds a target's program. A test scans a program's whole memory for the target's program and for an earlier
  program's text and finds neither.
- The **scorer worker** never runs policy code. Its child reads the BREP back, checks the solid, fuses a result of
  several solids into one, measures it, computes the IoU with the target and draws the views. A program that patches
  CadQuery (`cq.Shape.Volume = ...`) changes only its own child. The scorer runs all of its code once before it
  forks, so its children import nothing from disk, and the OS sandbox keeps programs from writing the installed
  packages in the first place.

Results travel over pipes only, and no program can write a file anywhere, so one program can't change another's
input, output or score. At its deadline the worker kills the child itself and its process group, answers at once and
reaps it later without waiting, so a program that leaves its group and sleeps can't hold up the others. A worker
that dies is started again and its requests in flight are sent once more, so one bad program fails only itself.

| Layer | Linux | macOS |
| --- | --- | --- |
| OS sandbox | `bwrap`: only the paths below bound, read-only; new user, PID, network, IPC and UTS namespaces; killed when the trainer process exits (each worker is started by a thread of its own that lives as long as it, so a trainer thread that ends can't take a worker down) | `sandbox-exec` deny-default profile |
| File reads | the Python prefix, the venv, the system libraries and the worker's runtime directory (a read-only copy of `cadquery_render.py`) | same, plus `/System`, `/usr/lib`, `/usr/share`, dyld's cache and four `/dev` nodes (`null`, `zero`, `random`, `urandom`): no terminal, no `/dev/ptmx`, not `/usr/local` |
| Not readable | the contents of the recipe (`targets.py`), the repo, the user's home and the logs | the same contents; but **the name of every file on the volume can be listed** (by object id, `fsgetpath`) and any path's size and times read (`stat`, `readlink`); directory listings and contents are refused |
| File writes | none: bwrap's root (so `/tmp` and every path not bound), `/dev` and `/dev/shm` remounted read-only; a policy program's `openat`/`open` are refused unless read-only (no `O_WRONLY`, `O_RDWR`, `O_CREAT` or `O_TRUNC`), so it can't write `/proc` (its own entries or bwrap's init's knobs); `/dev/pts` is an empty read-only mount, so there is no pty to open (an open of `/dev/ptmx` allocates one whatever the access mode) | none (only `/dev/null`); no terminal or pty can be opened (not readable) |
| Environment | an allow-list: `PATH`, `HOME`/`TMPDIR` at the runtime directory, locale, thread counts | same |
| No network | network namespace with no interfaces; a policy program can't make a socket at all (the allow-list below), so siblings that share the worker's namespace can't reach each other through the network (other channels between running siblings: see the residual risk below) | denied by default |
| Other requests in memory | none: each child is a blank fork of a worker that never held a request; targets' programs run in their own worker | same |
| A program that leaves its process group | killed by pid at its deadline; the worker never waits on it | same |
| System calls of a policy program | an allow-list (seccomp, default `EPERM`): read-only file calls (`openat` only read-only), memory, time, ids, signals to itself, private futexes, `write` and exit; no sockets, pipes, eventfds, memfds, timers, SysV or POSIX IPC, keyrings, io_uring, bpf, userfaultfd or `perf_event_open`. Derived from traces of honest programs on aarch64; a test runs honest programs of every kind under it, on aarch64 and x86_64 | the profile (no system-call filter) |
| Shared memory and IPC | refused to a policy program by the allow-list, and each policy program has an IPC namespace of its own that dies with it; scorer and reference children refuse the IPC calls | `shm_open`, `sem_open`, `shmat` and `msgsnd` denied, but **`shmget`, `msgget` and `semget` work and their objects outlive the run** (no profile rule gates them) |
| Kernel keyrings | `add_key`, `request_key` and `keyctl` refused to every child | no keyrings |
| Open files and kernel memory | at most 64 open files per policy program, every one it opens read-only, and no pty, socket, pipe or memfd to fill; no locked memory (`RLIMIT_MEMLOCK` 0); kernel memory in memory mappings (VMAs) is bounded by `vm.max_map_count`, not `RLIMIT_AS`: about 140 MB per program at 524,288 (about 270 B per VMA; see below) | at most 64 open files and no locked memory per policy program |
| Other processes by pid (signals, limits, scheduling) | each policy program runs as pid 2 of a user, PID and IPC namespace of its own, under an init that holds nothing, so no other process has a pid it can name (about 21 ms more per program); behind that a seccomp filter refuses with `EPERM` `kill`, `tgkill` and the `sigqueue` calls, `process_vm_readv`/`writev`, `prlimit64`, `sched_setaffinity`/`setscheduler`/`setparam`/`setattr`, `setpriority` and `ioprio_set` on any pid but its own; and in all cases `ptrace`, `pidfd_send_signal`, `fcntl` `F_SETOWN`/`F_SETOWN_EX`/`F_SETSIG`, the `FIOSETOWN`/`SIOCSPGRP` ioctls, and new namespaces and mounts. The scorer and reference children get the filter and the capability drop but no namespace of their own | `kill` and `setpriority` are refused for any other pid, and every process-info route to another process (`proc_pidinfo`, `proc_listpids`, `task_for_pid`, the `kern.proc` sysctls) is denied, while a program's own process info works (tested); but live pids can still be probed and watched for exit, fork and exec through kqueue (`EVFILT_PROC`; no names, arguments or paths), and no profile rule blocks it; `F_SETOWN` works but can only send `SIGIO`/`SIGURG`, which the workers ignore (macOS has no `F_SETSIG`) |
| Command lines and environments of processes outside the sandbox | hidden (bwrap's PID namespace); `/proc` still lists the worker's namespace: the worker, a program's own chain and its siblings are non-dumpable (their environments are unreadable); bwrap's init is dumpable, and a policy program can read its entries (its command line: the bwrap command with the venv path) but not write them | hidden: `sysctl(KERN_PROCARGS2)` of another pid (the trainer, a worker, pid 1), the process table and other processes' working directories and open files are denied (tested); pids alone can be probed through kqueue (row above) |
| Wall-clock kill of the child's process group (`timeout`) | `cadquery_timeout_s` from the fork | same |
| `RLIMIT_CPU` (`cpu_limit`) | `cadquery_timeout_s` CPU seconds | same |
| `RLIMIT_NPROC` 0: the program can't fork or spawn a process | yes | yes |
| Output from the child | an 8 MB BREP (`output_too_large`); the trainer reads at most about 16 MB from a program child and refuses, before parsing, a result that isn't one flat JSON object (more than 512 `{`/`[`), so a program can't make it build millions of objects (`child_failed`); stdout and stderr go to `/dev/null` | same |
| Result size (`too_complex`) | at most 256 solids and 20,000 faces, checked before any boolean | same |
| Error text to the policy | one line, at most 300 characters, paths as `<path>` | same |
| `RLIMIT_AS` (memory) | 4 GB beyond the worker's mappings | **not enforced by macOS: no memory limit** (a program can swap the machine and starve its siblings) |
| Source check | see below | same |

A child that can't set its CPU, NPROC, file-size or (for a policy program) open-file limit, or under bwrap its
seccomp filter (64-bit x86_64 and aarch64 only), its capability drop or (for a policy program) its namespaces,
refuses to run (`sandbox_failed`). If `bwrap` is installed but can't start Python, the run warns with bwrap's own
error before it falls back to `sandbox_unavailable`. Where no OS sandbox works
(no `bwrap` on Linux, or user namespaces turned off), every program fails with `sandbox_unavailable` unless you pass
`allow_unsandboxed=true`, which runs programs with network, file and signal access and warns once.

**On macOS a program has no memory limit and can read file names and metadata**: it can list the name of every
file on the volume (by object id, `fsgetpath`, which no profile rule gates) and read any path's size and times, though
not directory listings or contents. It can also probe and watch live pids (kqueue `EVFILT_PROC`) and make SysV IPC
objects (below); the run warns once. For untrusted or adversarial
policies, use the Linux path (bubblewrap) or run the trainer in a container.

**Residual risk: the scorer parses each program's BREP in OpenCascade's C++ code** (under the same sandbox, but with
no memory limit on macOS). A program that found a memory-safety bug in OCCT's BREP reader could run code in a scorer
child and set its own score. The scorer child holds only that program's solid and the target's, and its views and
score are the only things it returns.

**Residual risk on Linux: kernel memory in memory mappings.** A program can split one mapping inside its
`RLIMIT_AS` into as many VMAs as `vm.max_map_count` allows (e.g. `mprotect` on every other page); each costs the
kernel about 270 bytes of unreclaimable memory until the program ends (its deadline at most). Measured on a 16-CPU
aarch64 host with `vm.max_map_count` 524,288: 141 MB of `SUnreclaim` for one program, 567 MB for 4 at once, 1.17 GB
for 8 and 2.41 GB for 16 (about 140 MB per program), all freed at exit. So the bound is about `vm.max_map_count` x
270 B per program (about 18 MB at the kernel default 65,530), times the programs running at once (the program worker
runs up to one per CPU). A memory cgroup per worker would bound it (VMAs are charged to it) and is not set up here.

**Residual risk on Linux: channels between running siblings.** A program can read its siblings' `/proc/<pid>/stat`
timings and bwrap's init's entries while they run. Policy programs refuse shared futexes, IPC, sockets and pipes, so
none of these carries data from one request to a later one.

**Residual risk on macOS: SysV IPC objects.** A program can create SysV shared memory segments, message queues and
semaphores that stay on the Mac after the run (`ipcs` lists them, `ipcrm` removes them); it can't attach the memory
or send messages, so there is no data path, but an object's existence and size carry a few bits from one program to
a later one, and macOS's small defaults (`kern.sysv.shmmni` 32 segments, `shmall` 4 MB) let one program use up SysV
shared memory for every app until reboot.

**Leftover runtime directories.** Each trainer process copies `cadquery_render.py` into a read-only
`cadq-run-<pid>-*` directory under the temp directory and removes it at exit. A trainer killed with `SIGKILL` (or
`os._exit`) leaves its directory behind (one 100 KB file); the next trainer of the same user removes the ones whose
pid is gone and that are more than 5 minutes old (the age check keeps the directory of a trainer that shares `/tmp`
from another PID namespace, where its pid means nothing, while it starts). Its workers don't outlive it: on Linux
bwrap kills them with the trainer, and on both systems each worker checks once a second whether its parent changed
and exits if so (tested with a trainer killed by `SIGKILL`). A startup check (`require_sandbox`) runs one trivial
program through the sandbox before any job is created, so a sandbox that starts but can't run a program stops the
run then, with the program's error (where a worker never starts, only after the 180 s import timeout).

The source check refuses imports outside `cadquery`, `math` and `numpy`, `from` imports of modules
(`from cadquery.occ_impl.exporters import os`) and star imports, dunder names and attributes (`__import__`),
attributes named like system modules (`os`, `sys`, `subprocess`, ...) or numpy's file and pickle routes (`load`,
`memmap`, `fromfile`, ...), the `allow_pickle` and `mmap_mode` keywords, and calls of `eval`, `exec`, `open`,
`getattr`, `setattr` and similar builtins, all by name. It is a speed bump, not a boundary: Python has many ways
around a static check, and CadQuery's own modules reach the operating system (`cq.occ_impl.exporters.os` is the full
`os` module). The design assumes any Python runs inside the sandbox: the OS sandbox, the process limits and what
each process holds are what hold. The tests run each sandbox against the routes listed in the table above: on macOS
(`sandbox-exec`) and on Linux with bubblewrap 0.13 (aarch64, Rocky Linux 9, unprivileged user namespaces), where a
program tries to kill, limit, pin, renice and take `SIGIO` ownership of its worker, its siblings, the trainer and an
outside process while honest siblings run; on Linux a running program reads its own seccomp, `no_new_privs`,
capability and IPC-namespace state, tries IPC, keyrings, io_uring, sockets, pipes, memfds, write opens (its own and bwrap's init's `/proc`), read-only opens of `/dev/ptmx` and `/dev/pts/ptmx`, and shared futexes, and leaves IPC objects
and keys for a later program to find. On both, a program tries to open a terminal the test made, the host's terminals and `/dev/ptmx`. A program also tries to write bwrap's init's `/proc` knobs and leave values there for the next one,
and a worker is started from a thread that exits while another request is in flight. Both filters are checked
instruction by instruction for x86_64 and aarch64; the allow-list was traced on aarch64 and
the test suite, honest programs included, passes under bwrap on Linux aarch64 and x86_64.

Scoring has its own deadline, `cadquery_score_timeout_s` (120 s from the scorer child's fork). A program whose solid
takes longer scores 0 with `scorer_timeout`, counted in `cadquery/scorer_timeouts`, so slow scoring shows up as such
rather than as a failed program.

Speed: on a 10-core laptop, a program scored against its target and drawn at 256 px takes about 0.35 s, and 16
programs at once run at about 12 programs per second. A turn's programs run on `tool_workers` threads (default
min(8, CPU count)), so a 40-step run (4 problems, 4 episodes each, 5 turns: up to 3,200 programs) spends about 5
minutes in the tool, or about 20 minutes one at a time.

## Rows: the prefix merge rule

`trajectory.trajectory_to_rows(turns, *, drop_images_older_than=None)` turns a trajectory into rows of `tokens`,
`loss_mask` (1 on action tokens, 0 on observation tokens) and `images` (in placeholder order). A turn merges into
the previous row when that row's tokens (previous observation plus action) are an exact token prefix of the turn's
sampled `prompt_token_ids` and its images are a prefix of the turn's images; otherwise a new row starts. Each step
logs `cad/rows_merged` (rows holding more than one turn) and `cad/rows_new_fallback` (turns that started a new row
because the prefix rule failed). To keep the prefix, a later turn's prompt is the previous prompt plus the sampled
action tokens plus the chat template's rendering of the new messages, rather than a fresh rendering.

`drop_images_older_than=K` replaces tool renders drawn more than K turns ago with a text note: turn T's prompt keeps
the renders of turns T-K to T-1, so K=1 keeps only the latest. The target views in the first user message are the task specification and are never dropped. That changes
earlier tokens, so the prefix breaks and the turn takes the new-row fallback (logged); a row is never
stitched from two different contexts.

A row with several images trains as a `RowMedia` (any number of items); `MediaPrompt` holds one.

## Options

| Config field | Default | What it does |
| --- | --- | --- |
| `max_turns` | 5 | Turns per episode. |
| `views` | 1 | Target views per problem, and the most views a tool render shows: a program that draws more (up to `render.MAX_VIEWS`, 16) shows its first `views`, and the tool says so. |
| `problems_per_batch` | 4 | Problems per step. |
| `group_size` | 4 | Episodes per problem; GRPO advantages are taken within a group. |
| `max_tokens` | 1024 | Sampled tokens per turn (both renderers). A truncated `<program>` block gives no program and reward 0; reasoning models that think before writing the program may need 2048. |
| `n_train` | 1024 | Distinct training problems (seeds); steps cycle through them. |
| `n_test` | `None` (8) | Held-out problems for `eval_every`. |
| `drop_images_older_than` | `None` | Keep every image when `None`; otherwise keep the renders of the last K turns (never dropping the target views). |
| `max_images_per_prompt` | 64 | The server's per-prompt image cap. A config under which a prompt could pass it (target views plus `views` per kept render, `views * (1 + min(max_turns - 1, drop_images_older_than))`) raises `TooManyImagesPerPrompt` before anything is sent. |
| `max_images_per_request` | 256 | The server's per-request image cap. A turn's prompts are split into as many generate requests as it takes; only a config under which one prompt could pass it on its own raises `TooManyImagesPerRequest`, before anything is sent. |
| `use_sampler_logprobs` | `True` | Request the sampler's per-token logprobs and send them as `old_log_probs_shifted`, at each row's action tokens. At a `temperature` other than 1.0 the sampling sub-job then gets `vllm_config.extra_engine_kwargs.logprobs_mode=processed_logprobs`, so they are taken at that temperature, as the trainer's are; another `logprobs_mode` in a job file, or `top_p` below 1, is refused. At 1.0 the job is left as is. An attached job (`job_id=`) keeps the mode it was created with, and the run logs a warning saying so. |
| `renderer` | `"cadquery"` | The task: `"cadquery"` (CadQuery programs, volume IoU; needs `cortex-training[cad]`) or `"stub"` (the toy language, pixel IoU, no CAD package). Not the chat renderer (`renderer_name`). |
| `cadquery_timeout_s` | 20.0 | CadQuery task: wall-clock and CPU seconds per program, from its fork (CadQuery is imported once, by the worker). |
| `cadquery_image_size` | 256 | CadQuery task: pixels per side of each view. |
| `target_text` | `"bbox"` | CadQuery task: what the prompt says about the target besides its views: `"bbox"` (extents and placement only), `"none"` or `"full"` (every feature and dimension). |
| `cadquery_score_timeout_s` | 120.0 | CadQuery task: seconds to score and draw one program's solid; a timeout scores 0 and counts in `cadquery/scorer_timeouts`. |
| `target_salt_file` | `""` | CadQuery task: a file holding the secret that keys the targets. Empty: a fresh secret each run, so eval numbers compare only within the run. Give the same file to runs you want to compare. Only its hash is logged. |
| `allow_unsandboxed` | `False` | CadQuery task: run programs without the OS sandbox (with network, file and signal access) where none is available (warns once); otherwise the trainer stops at startup, before any job, naming the cause and the fix. |
| `cadquery_program_log` | `True` | CadQuery task: write every program the tool ran (its text, result kind, reward, error, step and train/eval split) as one JSON line to `<log_path>/cadquery_programs.jsonl`, so what ran can be checked later (for example against a sandbox hole found after the run). About 1-4 KB per program. |
| `cadquery_program_log_max_mb` | `256` | CadQuery task: the program log stops growing at this size (whole lines only; a warning says so once). About 250k programs of 1 KB. 0: no cap; a negative value is refused. |
| `tool_workers` | 0 | CadQuery task: programs run at once within a turn; 0 means min(8, CPU count). |
| `eval_every` | 0 | Every N steps, log `eval/reward_mean` over `n_test` held-out problems. |
| `save_every` | 0 | Save a checkpoint every N steps; a checkpoint is always saved at the end. |

The job fields (`model`, `context`, `hardware`, `lora`, `job_config`, `lr`, `train_batch_size`, `max_seq_len`,
`renderer_name`, `debug_image_tag`) work as in [Geometry3K GRPO](../rl_quickstart/geometry_grpo/README.md).

So what the policy writes never stops the run: views are clamped, so a run whose config passes the check never builds
an oversized prompt, and a turn over the request cap is split. (Called without a view limit, `loop.run_episodes`
withholds a render that would overrun a cap and tells the policy in a render error.) Both cap errors subclass `ImageCapExceeded`. After each request the loop checks
that every result's `prompt_token_ids` holds one image placeholder run per image the prompt carried, and raises
`PlaceholderMismatch` otherwise; the same check runs on each row before it is batched.

## Expected results and metrics

No live run has been recorded yet (`last_validated: null`), so there are no reference reward curves. What a healthy
run logs each step:

- `reward/mean`: mean volume IoU of each episode's last program with its target (the CadQuery default; the stub task:
  pixel IoU of its last render), in [0, 1]; it should rise over steps.
  `eval/reward_mean` is the same on held-out problems, sampled at `eval_temperature`.
- `cad/rows_merged` and `cad/rows_new_fallback`: without `drop_images_older_than`, every multi-turn episode should be
  one merged row and `cad/rows_new_fallback` should be 0. With it set, expect about one fallback per drop.
- `rows/trained`, `rows/padding`, `train/avg_loss`, `optim/lr`, `time/total`.

## Checkpoint and evaluation

`save_every=N` saves every N steps and a checkpoint is always saved at the end (`save_example_checkpoints`);
`eval_every=N` logs `eval/reward_mean`. To serve or evaluate a saved checkpoint, see the
[inference endpoint](../inference/README.md).

## Troubleshooting

- `TooManyImagesPerPrompt` / `TooManyImagesPerRequest` at start: a prompt could overrun a cap under this config.
  Set `drop_images_older_than`, lower `max_turns` or `views`; the cap defaults are the server's.
- `cad/rows_new_fallback` above 0 without `drop_images_older_than`: the chat template does not re-render earlier turns
  as sampled (for example it rewrites thinking blocks), so turns can't merge. Training stays correct, on more rows;
  the INFO log names each turn that started a new row.
- `PlaceholderMismatch`: the sampler expanded a different number of images than the prompt carried, usually a
  serving image without media support for the model. For the models in `EXAMPLE_MODELS`, keep the default
  `debug_image_tag` (geometry's media-capable image).
- An image straddling a sequence-parallel cut: see this folder's `overrides.json` (32768-token micro-batches).

## Provenance

Written for cortex-training. The prefix merge rule follows Tinker's `trajectory_to_data`; tools that return images
follow Fireworks' `visual_toolbench`.

## Files

- `train.py`: config and the training loop. It reuses `rl_quickstart/runner.py`'s `job_body`, `processing_block`,
  `should_eval` and `should_save`; the runner's own loop samples once per problem, so it can't run a tool loop.
  A step shorter than the data-parallel ranks is padded with loss-free rows from dropped groups, as the runner does.
- `loop.py`: the tool loop, caps, placeholder check and row conversion.
- `trajectory.py`: `Turn`, `Row` and `trajectory_to_rows`.
- `render.py`: the stub renderer and scorer. `task.py`: synthetic target problems.
- `cadquery_render.py`: the CadQuery task's sandboxed runner, renderer and volume IoU. `targets.py`: its seeded
  target parts. `cadquery_task.py`: its prompt, per-episode tool and metrics. `LICENSES.md`: what it uses.
- `env.py`: `example_action(i)`, a well-formed reply that calls the render tool (a different program per `i`).
- `overrides.json`: packs micro-batches up to 32768 tokens.

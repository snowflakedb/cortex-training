# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The job preview's pieces: its facts, elapsed time, lifecycle and callout, the
sub-job table's status badges, and the dashboard's identity line."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import MagicMock

import pytest

pytest.importorskip("textual")

from textual.content import Content  # noqa: E402
from textual.widgets import Static  # noqa: E402

from cortex_training.tui import views as v  # noqa: E402
from cortex_training.tui.app import CortexTrainingLogTUI  # noqa: E402
from cortex_training.tui.screens import JobSummaryScreen  # noqa: E402
from cortex_training.tui.screens import status_text  # noqa: E402
from cortex_training.tui.widgets import fit_line  # noqa: E402

NOW = datetime(2026, 7, 20, 18, 0, tzinfo=timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _job(status="RUNNING", *, created=timedelta(hours=2), changed=timedelta(minutes=30), **extra) -> dict:
    job = {"job_id": "JOB_ID", "status": status, "sub_jobs": []}
    if created is not None:
        job["created_at"] = _iso(NOW - created)
    if changed is not None:
        job["state_changed_at"] = _iso(NOW - changed)
    return {**job, **extra}


# ─── facts and elapsed time ──────────────────────────────────────────────────


def test_preview_facts_leave_the_hero_and_lifecycle_out():
    labels = [label for label, _value in v.preview_facts(_job(), NOW)]
    assert labels == ["Model", "Type", "GPUs", "Owner", "Created", "Last update"]
    located = _job(database_name="CORTEX_TRAINING_DB", schema_name="PUBLIC")
    assert [label for label, _value in v.preview_facts(located, NOW)][-1] == "Schema"


EXPERIMENT_RUN = {"experiment_name": "DB.SCHEMA.EXPERIMENT", "experiment_run_name": "RUN"}


def _get_prints(job: dict) -> list:
    """The lines `cortex-training get JOB_ID` prints for ``job``, in EXPERIMENT_RUN's experiment."""
    import io

    import cortex_training.cli.commands as cli

    client = MagicMock()
    client.get_job.return_value = job
    client.get_experiment_run.return_value = EXPERIMENT_RUN
    stdout = io.StringIO()
    assert cli.main(["--base-url", "http://test.local", "--database", "DB", "get", "JOB_ID"],
                    client_factory=lambda _args: client, stdout=stdout) == 0
    return stdout.getvalue().splitlines()


def test_job_config_json_is_what_ct_get_prints():
    sj = {"sub_job_id": "JOB_ID:training:0", "status": "RUNNING", "job_type": "TRAINING",
          "model_name": "Qwen/Qwen3-8B", "dtype": "bfloat16", "seed": 42.0,
          "training_config": {"n_gpus": 8.0, "max_seq_len": 4096.0, "gradient_checkpointing": True,
                              "optimizer": {"type": "AdamW", "params": {"lr": 1e-5, "beta2": 0.95}}}}
    job = _job(hardware="H200", sub_jobs=[sj])
    lines = v.job_config_json(job, experiment_name="DB.SCHEMA.EXPERIMENT")
    # What `cortex-training get` prints: a body submit takes as it is, every
    # field that can be set, without the fields the service adds.
    assert lines == _get_prints(job)
    body = json.loads("\n".join(lines))
    assert body["hardware"] == "H200" and body["pending_timeout_seconds"] == 86400
    assert body["experiment_name"] == "DB.SCHEMA.EXPERIMENT"
    shown = "\n".join(lines)
    assert '"n_gpus": 8,' in shown and '"gradient_checkpointing": true' in shown and '"type": "AdamW"' in shown
    assert "sub_job_id" not in shown and "RUNNING" not in shown and "JOB_ID" not in shown
    with pytest.raises(ValueError, match="no hardware"):
        v.job_config_json(_job(sub_jobs=[sj]))  # the service could not read the job


def test_job_config_json_for_a_sub_job_has_it_alone():
    training = {"sub_job_id": "JOB_ID:training:0", "job_type": "training", "training_config": {"n_gpus": 1}}
    sampling = {"job_type": "sampling", "label": "config #1", "inference_config": {"n_gpus": 1}}
    job = _job(hardware="B200", sub_jobs=[training, sampling])
    body = json.loads("\n".join(v.job_config_json(job, sampling)))
    assert body["hardware"] == "B200"
    assert [sj["job_type"] for sj in body["sub_job_configs"]] == ["sampling"]
    assert "label" not in body["sub_job_configs"][0]  # the TUI's own, not the service's


def test_job_config_json_is_what_ct_get_prints_without_the_status_history():
    sj = {"sub_job_id": "JOB_ID:training:0", "status": "RUNNING", "job_type": "TRAINING",
          "training_config": {"n_gpus": 8}}
    job = _job(hardware="H200", sub_jobs=[sj], status_history=[{"status": "RUNNING", "entered_at": _iso(NOW)}])
    printed = json.loads("\n".join(_get_prints(job)))
    assert printed.pop("status_history") == job["status_history"]  # get adds it beside the config
    assert v.job_config_json(job, experiment_name="DB.SCHEMA.EXPERIMENT") == json.dumps(
        printed, indent=2, sort_keys=True).splitlines()


def test_job_config_json_escapes_what_a_terminal_would_act_on():
    job = _job(hardware="H200", sub_jobs=[{"job_type": "training", "training_config": {"a\nb": "x\x1b[2Jy\u2028z"}}])
    lines = v.job_config_json(job)
    assert '"a\\nb"' in "".join(lines) and not any(ch in "".join(lines) for ch in "\n\x1b\u2028")


def test_multiplexed_sub_job_shows_its_source():
    target = "JOB_ID:training:0"
    shared = {"sub_job_id": "JOB_ID:sampling:0", "job_type": "sampling", "status": "RUNNING",
              "inference_config": {"max_seq_len": 4096.0, "n_gpus": 2.0, "multiplex_job_id": target}}
    job = _job(hardware="H200", sub_jobs=[{"sub_job_id": target, "job_type": "training", "status": "RUNNING",
                                           "training_config": {"n_gpus": 4.0}}, shared])
    assert f'"multiplex_job_id": "{target}",' in "\n".join(v.job_config_json(job, shared))
    rows = dict(JobSummaryScreen(MagicMock(), "JOB_ID", job=job)._subjob_rows(job))
    # The table has no Config column: the config card shows it.
    assert len(rows["sj-1"]) == 5 and "multiplex_job_id" not in "".join(c.plain for c in rows["sj-1"])


def test_elapsed_text_runs_from_creation():
    assert v.elapsed_text(_job("RUNNING"), NOW) == "2h 00m so far"
    # Ended: to when it entered its last state, and "lasted", since it may never have run.
    assert v.elapsed_text(_job("FAILED"), NOW) == "lasted 1h 30m"
    assert v.elapsed_text(_job("RUNNING", created=None), NOW) == ""


def _history(*entries) -> list:
    """A ``status_history``: each ``(status, how long before NOW the job entered it)``."""
    return [{"status": status, "entered_at": _iso(NOW - ago)} for status, ago in entries]


# How a job created two hours ago came up: queued, placed, warmed up, then ran.
CAME_UP = (("PENDING", timedelta(hours=2)), ("PLACING", timedelta(hours=1, minutes=58)),
           ("INITIALIZING", timedelta(hours=1, minutes=57, seconds=25)), ("RUNNING", timedelta(hours=1, minutes=45)))


def test_elapsed_text_of_a_job_with_a_status_history_ends_when_it_stopped():
    # Cancelled 40 minutes ago, and cleaned up for ten minutes after, which its history doesn't
    # record: it lasted until it stopped, where its lifecycle ends, not until its cleanup ended.
    stopped = _job("CANCELLED", status_history=_history(*CAME_UP, ("CANCELLED", timedelta(minutes=40))))
    assert v.elapsed_text(stopped, NOW) == "lasted 1h 20m"
    assert v.elapsed_text(_job("CANCELLED"), NOW) == "lasted 1h 30m"  # no history: to state_changed_at
    # The job list's Duration still ends at state_changed_at, with or without a history.
    assert v.job_elapsed(stopped, NOW) == v.job_elapsed(_job("CANCELLED"), NOW) == 5400
    # A live job's runs to now either way.
    live = _job("RUNNING", changed=timedelta(hours=1, minutes=45), status_history=_history(*CAME_UP))
    assert v.elapsed_text(live, NOW) == "2h 00m so far"


def test_a_job_still_being_cleaned_up_counts_up_on_its_card_but_not_in_the_list():
    # The service already says how it ended; its history ends in the cleanup, begun 30 minutes ago.
    cleaning = _job("CANCELLED", status_history=_history(*CAME_UP, ("CANCELLING", timedelta(minutes=30))))
    assert v.time_runs_on(cleaning) and v.elapsed_text(cleaning, NOW) == "2h 00m so far"
    # The job list draws it ended: its Duration stays at state_changed_at, history or not.
    assert v.job_elapsed(cleaning, NOW) == v.job_elapsed(_job("CANCELLED"), NOW) == 5400
    # So does a job the service reports as CANCELLING, which isn't live either.
    assert v.job_elapsed(_job("CANCELLING"), NOW) == 5400 and v.elapsed_text(_job("CANCELLING"), NOW) == "2h 00m so far"


def test_short_time_drops_the_date_only_on_the_same_day():
    assert v.short_time(_iso(NOW), NOW) == v.format_created_at(_iso(NOW))[11:]
    assert v.short_time(_iso(NOW - timedelta(days=3)), NOW) == v.format_created_at(_iso(NOW - timedelta(days=3)))
    assert v.short_time(None, NOW) == "—"


# ─── lifecycle ───────────────────────────────────────────────────────────────


def test_lifecycle_of_a_live_job_runs_to_now():
    steps = v.lifecycle(_job("RUNNING"), NOW)
    assert [(s.status, s.label) for s in steps] == [("created", "Created"), ("running", "Running since"),
                                                    ("now", "now")]
    assert steps[0].then == "1h 30m"  # its time pending and placing, which has no step of its own
    assert steps[1].then == "30m 00s so far"


def test_lifecycle_of_an_ended_job_says_how_long_ago_it_ended():
    steps = v.lifecycle(_job("FAILED"), NOW)
    assert [s.label for s in steps] == ["Created", "Failed"]
    assert steps[-1].at.endswith("(30m 00s ago)") and not steps[-1].then


def test_lifecycle_invents_no_time_the_record_lacks():
    # No state_changed_at: the current state has no time, and no duration leads to it.
    steps = v.lifecycle(_job("PENDING", changed=None), NOW)
    assert [(s.label, s.at, s.then) for s in steps] == [("Created", v.short_time(_iso(NOW - timedelta(hours=2)), NOW),
                                                         ""), ("Pending", "", "")]
    # UNKNOWN: the service couldn't read the state, so it has no time either.
    steps = v.lifecycle(_job("UNKNOWN"), NOW)
    assert [s.label for s in steps] == ["Created", "status unavailable"] and not steps[0].then
    assert [s.label for s in v.lifecycle(_job("RUNNING", created=None), NOW)] == ["Running since", "now"]
    # A live state entered at creation is one step; an ended one has no duration before it.
    assert [s.label for s in v.lifecycle(_job("PENDING", changed=timedelta(hours=2)), NOW)] == [
        "Created, pending since", "now"]
    assert v.lifecycle(_job("FAILED", changed=timedelta(hours=2)), NOW)[0].then == ""


def test_lifecycle_with_a_status_history_has_a_step_for_each_status():
    job = _job("CANCELLED", changed=timedelta(minutes=29, seconds=31),
               status_history=_history(*CAME_UP, ("CANCELLED", timedelta(minutes=30))))
    steps = v.lifecycle(job, NOW)
    # It was created pending, so no Created step: each status has its time and how long it lasted.
    assert [(s.status, s.label, s.then) for s in steps] == [
        ("pending", "Pending", "2m 00s"), ("placing", "Placing", "35s"), ("initializing", "Initializing", "12m 25s"),
        ("running", "Running", "1h 15m"), ("cancelled", "Cancelled", "")]
    assert steps[0].at == v.short_time(_iso(NOW - timedelta(hours=2)), NOW)
    # It ended when it stopped, not when its cleanup ended (state_changed_at), and that has no duration.
    assert steps[-1].at == f"{v.short_time(_iso(NOW - timedelta(minutes=30)), NOW)} (30m 00s ago)"
    assert [s.current for s in steps] == [False, False, False, False, True]
    # A status it skipped has no step; one that lasted under a second says so.
    skipped = _job("FAILED", status_history=_history(
        ("PENDING", timedelta(hours=2)), ("PLACING", timedelta(hours=2)), ("RUNNING", timedelta(hours=1)),
        ("FAILED", timedelta(minutes=30))))
    assert [(s.label, s.then) for s in v.lifecycle(skipped, NOW)] == [
        ("Pending", "0s"), ("Placing", "1h 00m"), ("Running", "30m 00s"), ("Failed", "")]


def test_lifecycle_with_a_status_history_runs_the_current_status_to_now():
    job = _job("RUNNING", changed=timedelta(hours=1, minutes=45), status_history=_history(*CAME_UP))
    steps = v.lifecycle(job, NOW)
    assert [(s.label, s.then, s.current) for s in steps] == [
        ("Pending", "2m 00s", False), ("Placing", "35s", False), ("Initializing", "12m 25s", False),
        ("Running since", "1h 45m so far", True), ("now", "", False)]
    still_pending = _job("PENDING", changed=timedelta(hours=2), status_history=_history(CAME_UP[0]))
    assert [(s.label, s.then) for s in v.lifecycle(still_pending, NOW)] == [
        ("Pending since", "2h 00m so far"), ("now", "")]


def test_lifecycle_of_an_incomplete_status_history_keeps_the_created_step_and_its_gap():
    # The service did not record the statuses before INITIALIZING: their time is one gap, as without a history.
    job = _job("RUNNING", changed=timedelta(hours=1, minutes=45), status_history=_history(*CAME_UP[2:]))
    steps = v.lifecycle(job, NOW)
    assert [(s.status, s.label, s.then, s.current) for s in steps] == [
        ("created", "Created", "2m 35s", False), ("initializing", "Initializing", "12m 25s", False),
        ("running", "Running since", "1h 45m so far", True), ("now", "now", "", False)]
    assert steps[0].at == v.short_time(_iso(NOW - timedelta(hours=2)), NOW)
    ended = _job("TERMINATED", status_history=_history(CAME_UP[3], ("TERMINATED", timedelta(minutes=31))))
    assert [(s.label, s.then) for s in v.lifecycle(ended, NOW)] == [
        ("Created", "15m 00s"), ("Running", "1h 14m"), ("Terminated", "")]


def test_lifecycle_without_a_usable_status_history_keeps_today_s_steps():
    jobs = [_job("RUNNING"), _job("FAILED"), _job("PENDING", changed=None), _job("UNKNOWN"),
            _job("PENDING", changed=timedelta(hours=2)), _job("RUNNING", created=None)]
    for job in jobs:
        steps = v.lifecycle(job, NOW)
        # The job's own state is the current step, as each status step was before there were histories.
        assert [s.current for s in steps] == [s.status not in ("created", "now") for s in steps], job
    # A history that is empty, has nothing usable, or is not this record's (it ends in another
    # status, or the job's state can't be read): the steps without one.
    unusable = [[], "RUNNING", ["RUNNING"], [{"status": "RUNNING"}], [{"entered_at": _iso(NOW)}],
                [{"status": "UNKNOWN", "entered_at": _iso(NOW)}], _history(*CAME_UP[:3])]
    for history in unusable:
        assert v.lifecycle(_job("RUNNING", status_history=history), NOW) == v.lifecycle(_job("RUNNING"), NOW), history
    assert v.lifecycle(_job("UNKNOWN", status_history=_history(*CAME_UP)), NOW) == v.lifecycle(_job("UNKNOWN"), NOW)


def test_lifecycle_skips_entries_it_cannot_read_and_never_counts_back():
    history = [{"status": "PENDING", "entered_at": _iso(NOW - timedelta(minutes=10))},
               "PLACING", {"status": "PLACING"}, {"entered_at": _iso(NOW - timedelta(minutes=9))},
               {"status": "PAUSED", "entered_at": _iso(NOW - timedelta(minutes=9))},
               {"status": "INITIALIZING", "entered_at": "not a time"},
               # Two clocks that disagree: it entered INITIALIZING a minute "before" PENDING ...
               {"status": "INITIALIZING", "entered_at": _iso(NOW - timedelta(minutes=11))},
               # ... and RUNNING in the same second, so their order is their place in the list.
               {"status": "running", "entered_at": _iso(NOW - timedelta(minutes=11))}]
    steps = v.lifecycle(_job("RUNNING", changed=timedelta(minutes=11), status_history=history), NOW)
    assert [(s.label, s.then) for s in steps] == [("Pending", "0s"), ("Initializing", "0s"),
                                                  ("Running since", "11m 00s so far"), ("now", "")]


def _bold(rows: list) -> list:
    """The bold text of the preview's Timeline rows."""
    return [row.plain[span.start:span.end] for row in rows for span in row.spans if "bold" in str(span.style)]


def test_only_the_job_s_current_step_is_bold():
    job = _job("RUNNING", changed=timedelta(hours=1, minutes=45), status_history=_history(*CAME_UP))
    screen = JobSummaryScreen(MagicMock(), "JOB_ID", job=job)
    rows = screen._lifecycle_rows(NOW, 300)
    assert "Pending" in rows[0].plain and _bold(rows) == ["Running since"]
    # A job without a history keeps its status step bold, whatever its status.
    for job, label in ((_job("RUNNING"), "Running since"), (_job("FAILED"), "Failed"),
                       (_job("PENDING", changed=None), "Pending"), (_job("UNKNOWN"), "status unavailable")):
        screen._job = job
        assert _bold(screen._lifecycle_rows(NOW, 300)) == [label]


# ─── callout ─────────────────────────────────────────────────────────────────


def test_callout_for_a_failure_always_has_a_reason():
    callout = v.health_callout(_job("FAILED"))
    assert (callout.tone, callout.title, callout.reason) == ("failed", "Why it failed", "not reported")
    assert "Logs" in callout.hint


def test_callout_for_a_job_that_never_got_gpus_points_away_from_logs():
    callout = v.health_callout(_job("FAILED", reason="placement_timeout"))
    assert callout.title == "Failed before it got GPUs" and "never got GPUs" in callout.hint
    cancelled = v.health_callout(_job("CANCELLED", reason="cancelled_by_client",
                                      sub_jobs=[{"sub_job_id": "JOB_ID:training:0", "status": "PENDING"}]))
    assert cancelled.tone == "ended" and "never got GPUs" in cancelled.hint


def test_callout_for_a_waiting_job_says_why_or_what_the_state_means():
    callout = v.health_callout(_job("PENDING", reason="awaiting_fleet_capacity",
                                    reason_details="waiting for capacity to free up"))
    assert (callout.tone, callout.reason, callout.details) == (
        "waiting", "awaiting_fleet_capacity", "waiting for capacity to free up")
    assert v.health_callout(_job("PLACING")).details == v.WAITING_TEXT["placing"]
    assert v.health_callout(_job("INITIALIZING")).tone == "starting"


def test_callout_for_running_and_unknown_jobs():
    assert v.health_callout(_job("RUNNING")) is None  # the status pill says it all
    assert v.health_callout(_job("RUNNING", reason_details="slow node")).details == "slow node"
    unknown = v.health_callout(_job("UNKNOWN", reason="Job status unavailable: Control Plane is unavailable"))
    assert unknown.tone == "unknown" and unknown.details.startswith("Job status unavailable")
    assert unknown.hint == "The job may still be running."
    gone = v.health_callout(_job("UNKNOWN", reason="Job status unavailable: job not found on Control Plane"))
    assert gone.hint == ""


# ─── the sub-job table and the dashboard's identity line ─────────────────────


def test_status_text_is_a_badge():
    assert status_text("JOB_STATE_RUNNING").plain == "● RUNNING"
    assert status_text("FAILED").plain == "× FAILED"
    assert status_text("").plain == "?"


def test_fit_line_draws_chips_and_keeps_content_whole():
    badge = Content("● RUNNING")
    line = fit_line([("name", "bold", None, False), badge, ("train", "", None, True)], 80)
    assert line.plain == "name   ● RUNNING    train "


def test_fit_line_cuts_what_may_be_cut_to_stay_on_one_row():
    segments = [("a long job name", "", 4, False), ("model", "", None, True)]
    line = fit_line(segments, 16)
    assert "\n" not in line.plain and line.plain.endswith(" model ") and "…" in line.plain
    # Too narrow even cut: nothing is cut, and the line wraps between segments.
    assert fit_line(segments, 6).plain.split("\n") == ["a long job name", " model "]


# ─── the preview on screen ───────────────────────────────────────────────────


def _rows(app, selector: str) -> list:
    widget = app.screen.query_one(selector, Static)
    return [strip.text for strip in widget.render_lines(widget.content_region.reset_offset)]


def test_preview_shows_cards_with_the_id_facts_lifecycle_and_callout():
    job = _job("PENDING", reason="awaiting_fleet_capacity",
               reason_details="waiting for capacity to free up", hardware="H200",
               sub_jobs=[{"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "PENDING",
                          "model_name": "org/model", "training_config": {"n_gpus": 16}}])
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen) and "Timeline" in "".join(_rows(app, "#preview")):
                    break
            rows = [row.rstrip() for row in _rows(app, "#preview")]
            # Two columns of facts at this width, and the timeline under them.
            assert any(row.startswith("Model") and "Owner" in row for row in rows)
            assert any(row.startswith("Timeline") and "Pending since" in row for row in rows)
            hero = _rows(app, "#hero")
            assert hero[0].startswith("JOB_ID") and "PENDING" in hero[0] and "so far" in hero[0]
            assert "l Logs" in hero[-1] and "g Resources" in hero[-1]
            # Every tab's key, in the job screen's order.
            assert hero[-1].rstrip().split("   ") == ["l Logs", "g Resources", "m Training metrics", "c Checkpoints"]
            health = app.screen.query_one("#health", Static)
            assert "awaiting_fleet_capacity" in "".join(_rows(app, "#health")) and "waiting" in str(health.border_title)
            assert "opens its Logs" in str(app.screen.query_one("#subjobs-card").border_subtitle)
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_preview_of_a_running_job_has_no_callout_and_one_column_when_narrow():
    job = _job("RUNNING")
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(80, 30)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen) and "Timeline" in "".join(_rows(app, "#preview")):
                    break
            rows = [row.rstrip() for row in _rows(app, "#preview")]
            assert not any(row.startswith("Model") and "Owner" in row for row in rows)
            assert not app.screen.query_one("#health", Static).display
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


async def _until_read(app, pilot) -> None:
    """Wait until the job card's own read of the job has answered."""
    for _ in range(100):
        await pilot.pause(0.02)
        if isinstance(app.screen, JobSummaryScreen) and not app.screen._loading:
            return


def test_the_card_has_no_last_line_once_its_read_answers():
    job = _job("RUNNING")
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            await _until_read(app, pilot)
            assert client.get_job.called and not app.screen._loading
            # No "read from the service at ..." line: the row is hidden.
            assert not app.screen.query_one("#fetch", Static).display
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_the_card_still_says_when_its_read_fails():
    job = _job("RUNNING")
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.side_effect = RuntimeError("HTTP 503")

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            await _until_read(app, pilot)
            fetch = app.screen.query_one("#fetch", Static)
            assert fetch.display
            assert "couldn't read the job" in "".join(_rows(app, "#fetch"))
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def _lifecycle_text(app) -> str:
    """The preview's Timeline row, its wrapped rows joined; ``""`` before it is drawn."""
    rows = _rows(app, "#preview")
    start = next((at for at, row in enumerate(rows) if row.startswith("Timeline")), len(rows))
    return " ".join(row.strip() for row in rows[start:]).removeprefix("Timeline").strip()


def test_the_preview_draws_a_step_per_status_once_get_job_answers_with_a_history():
    # The list's row has no history (lists carry none); the Get job answer has one.
    row = _job("CANCELLED", changed=timedelta(minutes=29), hardware="H200", sub_jobs=[
        {"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "CANCELLED",
         "training_config": {"n_gpus": 8}}])
    answer = {**row, "status_history": _history(*CAME_UP, ("CANCELLED", timedelta(minutes=30)))}
    client = MagicMock()
    client.list_jobs.return_value = [row]
    client.get_job.return_value = answer
    client.get_experiment_run.return_value = EXPERIMENT_RUN
    seen = []

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 60)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=row, on_job=seen.append))
            for _ in range(50):
                await pilot.pause(0.02)
                # The redraw is a row taller: wait for its last step, as well as for the experiment.
                if isinstance(app.screen, JobSummaryScreen) and "Cancelled" in _lifecycle_text(app) \
                        and "DB.SCHEMA.EXPERIMENT" in "".join(_rows(app, "#config")):
                    break
            at = lambda ago: v.short_time(_iso(NOW - ago), datetime.now(timezone.utc))  # noqa: E731
            assert _lifecycle_text(app).startswith(
                f"○ Pending {at(timedelta(hours=2))} ── 2m 00s ─▸ "
                f"◔ Placing {at(timedelta(hours=1, minutes=58))} ── 35s ─▸ ◐ Initializing")
            assert "● Running" in _lifecycle_text(app) and "◇ Created" not in _lifecycle_text(app)
            assert f"− Cancelled {at(timedelta(minutes=30))} (" in _lifecycle_text(app)
            # It lasted until it stopped, as its lifecycle shows; without the history it was a minute longer.
            assert "lasted 1h 30m" in _rows(app, "#hero")[0]
            assert seen[-1]["status_history"] == answer["status_history"]  # the job list gets it too
            # The Config card is still the config alone.
            assert "status_history" not in "\n".join(_rows(app, "#config"))
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_the_preview_adds_a_step_when_a_refresh_finds_the_job_in_its_next_status():
    row = _job("PLACING", changed=CAME_UP[1][1], hardware="H200", sub_jobs=[
        {"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "PLACING",
         "training_config": {"n_gpus": 8}}])
    moved_on = {**row, "status": "INITIALIZING", "state_changed_at": _iso(NOW - CAME_UP[2][1]),
                "status_history": _history(*CAME_UP[:3])}
    client = MagicMock()
    client.list_jobs.return_value = [row]
    client.get_job.return_value = {**row, "status_history": _history(*CAME_UP[:2])}
    client.get_experiment_run.return_value = EXPERIMENT_RUN

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 60)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=row))
            for _ in range(50):
                await pilot.pause(0.02)
                # Its first read answered: the list's copy has no history, so no Pending step.
                if isinstance(app.screen, JobSummaryScreen) and "○ Pending" in _lifecycle_text(app):
                    break
            assert "○ Pending" in _lifecycle_text(app) and "◔ Placing since" in _lifecycle_text(app)
            # The job moved on: the next read closes Placing, and its new status runs to now.
            client.get_job.return_value = moved_on
            await pilot.press("r")
            for _ in range(50):
                await pilot.pause(0.02)
                if "Initializing since" in _lifecycle_text(app):
                    break
            assert "◔ Placing" in _lifecycle_text(app) and "── 35s ─▸ ◐ Initializing since" in _lifecycle_text(app)
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_config_card_follows_the_highlighted_row():
    job = _job("RUNNING", hardware="H200", idle_timeout_seconds=3600, sub_jobs=[
        {"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "RUNNING", "model_name": "org/model",
         "training_config": {"n_gpus": 8.0, "optimizer": {"name": "adamw", "lr": 1e-5}}},
        {"sub_job_id": "JOB_ID:sampling:0", "job_type": "sampling", "status": "RUNNING", "model_name": "org/model",
         "inference_config": {"n_gpus": 2.0, "max_seq_len": 4096.0}}])
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job
    client.get_experiment_run.return_value = EXPERIMENT_RUN

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 60)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen) and "DB.SCHEMA.EXPERIMENT" in "".join(_rows(app, "#config")):
                    break
            card = app.screen.query_one("#config-card")
            # The job's row: the whole job as `cortex-training get` prints it.
            assert "entire job" in str(card.border_title) and "as cortex-training get prints it" in str(card.border_subtitle)
            assert [row.rstrip() for row in _rows(app, "#config")] == _get_prints(job)
            text = "\n".join(_rows(app, "#config"))
            assert '"hardware": "H200"' in text and '"idle_timeout_seconds": 3600' in text
            assert '"experiment_name": "DB.SCHEMA.EXPERIMENT"' in text and '"pending_timeout_seconds": 86400' in text
            assert client.get_experiment_run.call_count == 1
            assert '"max_seq_len": 4096' in text and '"lr": 1e-05' in text
            await pilot.press("down")
            await pilot.pause(0.1)
            # A sub-job's row: the same body with that sub-job alone.
            text = "\n".join(_rows(app, "#config"))
            assert "training #0" in str(card.border_title)
            assert '"name": "adamw"' in text and "max_seq_len" not in text and '"hardware": "H200"' in text
            await pilot.press("down")
            await pilot.pause(0.1)
            assert "sampling #0" in str(card.border_title) and "optimizer" not in "\n".join(_rows(app, "#config"))
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def _experiment_refused() -> Exception:
    """The service's 500 for a job whose Experiment this role can't read."""
    import requests

    response = requests.Response()
    response.status_code, response.reason = 500, "Internal Server Error"
    response._content = json.dumps({"code": "517603", "message": "Linked experiment is not found for job JOB_ID"}).encode()
    return requests.HTTPError("500 Server Error", response=response)


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        pytest.param(RuntimeError("HTTP 503"), "RuntimeError: HTTP 503", id="any-error"),
        # The card's one line keeps its note: the explanation is left to the Logs and Resources tabs.
        pytest.param(_experiment_refused(),
                     "HTTP 500 Internal Server Error (517603): Linked experiment is not found for job JOB_ID",
                     id="experiment-refused"),
    ],
)
def test_config_card_says_when_it_could_not_read_the_experiment(error, shown):
    job = _job("RUNNING", hardware="H200", sub_jobs=[
        {"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "RUNNING", "training_config": {"n_gpus": 8}}])
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job
    client.get_experiment_run.side_effect = error

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen) and "couldn't read" in str(
                        app.screen.query_one("#config-card").border_subtitle):
                    break
            subtitle = str(app.screen.query_one("#config-card").border_subtitle)
            assert f"couldn't read the experiment: {shown}; null gives a copy its own" in subtitle
            assert '"experiment_name": null' in "\n".join(_rows(app, "#config"))
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_config_card_says_why_it_has_no_config():
    # Without hardware the service could not read the job, so there is no body to submit.
    job = _job("RUNNING", sub_jobs=[{"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "RUNNING",
                                     "training_config": {"n_gpus": 8}}])
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen) and "no config" in "".join(_rows(app, "#config")):
                    break
            assert "no config to show: the job record has no hardware" in " ".join(_rows(app, "#config"))
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


UUID = "00000000-0000-4000-8000-000000000008"  # a made-up canonical UUID


def _deployment_job(status="RUNNING") -> dict:
    return _job(status, job_id=UUID, idle_timeout_seconds=0, sub_jobs=[{
        "sub_job_id": f"{UUID}:sampling:0", "job_type": "sampling", "status": status, "model_name": "org/model",
        "inference_config": {"deployment_class": "EVALUATION", "num_replicas": 2.0}}])


def test_a_deployment_s_lifecycle_says_its_statuses_in_deployment_words():
    ready = {**_deployment_job(), "state_changed_at": _iso(NOW - timedelta(hours=1, minutes=45)),
             "status_history": _history(*CAME_UP)}
    steps = v.lifecycle(ready, NOW)
    # PLACING and INITIALIZING are both "initializing" to a deployment: one step, at the first's
    # time and look (the step's status picks its glyph and color, and stays the job's).
    assert [(s.status, s.label, s.then, s.current) for s in steps] == [
        ("pending", "Pending", "2m 00s", False), ("placing", "Initializing", "13m 00s", False),
        ("running", "Ready since", "1h 45m so far", True), ("now", "now", "", False)]
    assert steps[1].at == v.short_time(_iso(NOW - timedelta(hours=1, minutes=58)), NOW)
    dropped = {**_deployment_job("CANCELLED"),
               "status_history": _history(*CAME_UP, ("CANCELLED", timedelta(minutes=30)))}
    assert [s.label for s in v.lifecycle(dropped, NOW)] == ["Pending", "Initializing", "Ready", "Dropped"]
    # Still coming up: the one step is the current one, since it began placing.
    starting = {**_deployment_job("INITIALIZING"),
                "state_changed_at": _iso(NOW - timedelta(hours=1, minutes=57, seconds=25)),
                "status_history": _history(*CAME_UP[:3])}
    assert [(s.label, s.then, s.current) for s in v.lifecycle(starting, NOW)] == [
        ("Pending", "2m 00s", False), ("Initializing since", "1h 58m so far", True), ("now", "", False)]
    # Without a history, its two points say it too.
    assert [s.label for s in v.lifecycle(_deployment_job(), NOW)] == ["Created", "Ready since", "now"]
    assert [s.label for s in v.lifecycle(_deployment_job("CANCELLED"), NOW)] == ["Created", "Dropped"]


# Ready, then dropped: it began cancelling 30 minutes ago and was cancelled five minutes later.
DROPPED = (*CAME_UP, ("CANCELLING", timedelta(minutes=30)), ("CANCELLED", timedelta(minutes=25)))


def test_a_deployment_being_dropped_has_a_dropping_step_that_counts_up():
    dropping = {**_deployment_job("CANCELLING"), "state_changed_at": _iso(NOW - timedelta(minutes=30)),
                "status_history": _history(*DROPPED[:-1])}

    assert [(s.status, s.label, s.then, s.current) for s in v.lifecycle(dropping, NOW)] == [
        ("pending", "Pending", "2m 00s", False), ("placing", "Initializing", "13m 00s", False),
        ("running", "Ready", "1h 15m", False), ("cancelling", "Dropping since", "30m 00s so far", True),
        ("now", "now", "", False)]
    assert v.elapsed_text(dropping, NOW) == "2h 00m so far"
    # Its clock runs, but it is not live: it takes no more work.
    assert v.time_runs_on(dropping) and not v.is_live(dropping)


def test_a_job_being_cancelled_has_a_cancelling_step_that_counts_up():
    cancelling = _job("CANCELLING", changed=timedelta(minutes=30), status_history=_history(*DROPPED[:-1]))

    assert [(s.label, s.then, s.current) for s in v.lifecycle(cancelling, NOW)][-3:] == [
        ("Running", "1h 15m", False), ("Cancelling since", "30m 00s so far", True), ("now", "", False)]
    # Without a history, it counts up from when it began cancelling.
    assert [(s.label, s.then) for s in v.lifecycle(_job("CANCELLING", changed=timedelta(minutes=30)), NOW)] == [
        ("Created", "1h 30m"), ("Cancelling since", "30m 00s so far"), ("now", "")]


@pytest.mark.parametrize(
    ("job", "labels"),
    [
        pytest.param(_deployment_job("CANCELLED"), ["Pending", "Initializing", "Ready", "Dropping", "Dropped"],
                     id="deployment"),
        pytest.param(_job("CANCELLED"), ["Pending", "Placing", "Initializing", "Running", "Cancelling", "Cancelled"],
                     id="job"),
    ],
)
def test_once_cancelled_the_time_spent_cancelling_is_not_running_time(job, labels):
    ended = {**job, "status_history": _history(*DROPPED)}

    steps = v.lifecycle(ended, NOW)

    assert [s.label for s in steps] == labels
    # Running ends where cancelling began; cancelling lasts until the job was cancelled.
    assert [s.then for s in steps][-3:] == ["1h 15m", "5m 00s", ""]
    assert steps[-1].current and v.elapsed_text(ended, NOW) == "lasted 1h 35m"


@pytest.mark.parametrize(("cleanup", "ends_as"),
                         [("CANCELLING", "CANCELLED"), ("TERMINATING", "TERMINATED"), ("FAILING", "FAILED")])
def test_a_job_s_cleanup_has_its_own_step_while_its_status_already_says_how_it_ended(cleanup, ends_as):
    # As the service reports a job being cleaned up: the status it ends in, and a history that ends in the cleanup.
    cleaning_up = _job(ends_as, changed=timedelta(minutes=30),
                       status_history=_history(*CAME_UP, (cleanup, timedelta(minutes=30))))
    assert [(s.label, s.then, s.current) for s in v.lifecycle(cleaning_up, NOW)][-3:] == [
        ("Running", "1h 15m", False), (f"{cleanup.capitalize()} since", "30m 00s so far", True), ("now", "", False)]
    assert v.time_runs_on(cleaning_up) and not v.is_live(cleaning_up)
    assert v.elapsed_text(cleaning_up, NOW) == "2h 00m so far"

    ended = {**cleaning_up, "state_changed_at": _iso(NOW - timedelta(minutes=25)),
             "status_history": _history(*CAME_UP, (cleanup, timedelta(minutes=30)), (ends_as, timedelta(minutes=25)))}
    assert [(s.label, s.then) for s in v.lifecycle(ended, NOW)][-3:] == [
        ("Running", "1h 15m"), (cleanup.capitalize(), "5m 00s"), (ends_as.capitalize(), "")]
    assert not v.time_runs_on(ended) and v.elapsed_text(ended, NOW) == "lasted 1h 35m"


@pytest.mark.parametrize(("job", "rereads"), [
    pytest.param(_job("CANCELLING"), True, id="cancelling"),
    pytest.param(_job("CANCELLED", status_history=_history(*CAME_UP, ("CANCELLING", timedelta(minutes=30)))), True,
                 id="cancelled-history-in-cleanup"),
    pytest.param(_job("RUNNING"), True, id="running"),
    pytest.param(_job("CANCELLED"), False, id="cancelled"),
])
def test_the_card_rereads_a_job_until_its_status_stops_changing(job, rereads):
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            screen = JobSummaryScreen(client, "JOB_ID", job=job)
            app.push_screen(screen)
            await _until_read(app, pilot)
            before = client.get_job.call_count
            screen._refresh_tick()  # what the card's refresh timer calls
            await pilot.pause(0.05)
            await _until_read(app, pilot)
            assert (client.get_job.call_count > before) is rereads
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_a_deployment_s_preview_says_how_to_call_it_and_offers_serving():
    job = _deployment_job()
    client = MagicMock()
    client.model_deployment_base_url = "https://HOST/api/v2/databases/DB/schemas/SCHEMA/cortex-training/inference/v1"
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, UUID, job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen) and "Call as" in "".join(_rows(app, "#preview")):
                    break
            preview = "".join(_rows(app, "#preview"))
            assert "deployment" in preview and "EVALUATION" in preview and f"sf-ct-{UUID}" in preview
            # The base URL is longer than one value column at this width, so it wraps; squeeze out
            # the padding between wrapped rows before checking it reads whole.
            squeezed = "".join(preview.split())
            assert "Base URL" in preview and "/cortex-training/inference/v1" in squeezed
            assert "off" in preview  # idle timeout 0: never reclaimed
            hero_rows = _rows(app, "#hero")
            assert "READY" in "".join(hero_rows) and "RUNNING" not in "".join(hero_rows)  # deployment status words
            hero = hero_rows[-1]
            assert "v Serving" in hero and "l Logs" in hero and "g Resources" in hero and "Checkpoints" not in hero
            assert "Training metrics" not in hero  # a deployment has no Training metrics tab
            screen = app.screen
            assert screen.check_action("open", ("serving",)) is True
            assert not screen.check_action("open", ("checkpoints",))
            assert not screen.check_action("open", ("training",))
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_a_training_job_s_preview_has_no_serving_key():
    job = _job(sub_jobs=[{"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "RUNNING"}])
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen):
                    break
            screen = app.screen
            assert not screen.check_action("open", ("serving",))
            assert screen.check_action("open", ("checkpoints",)) is True
            assert "Call as" not in "".join(_rows(app, "#preview"))
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())


def test_a_refresh_rebuilds_the_footer_only_when_its_keys_change():
    job = _job(sub_jobs=[{"sub_job_id": "JOB_ID:training:0", "job_type": "training", "status": "RUNNING"}])
    deployment = _job(sub_jobs=[{"sub_job_id": "JOB_ID:sampling:0", "job_type": "sampling", "status": "RUNNING",
                                 "inference_config": {"deployment_class": "EVALUATION"}}])
    client = MagicMock()
    client.model_deployment_base_url = "https://HOST/api/v2/databases/DB/schemas/SCHEMA/cortex-training/inference/v1"
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen):
                    break
            screen = app.screen
            app.workers.cancel_all()
            await pilot.pause(0.1)
            calls = []
            screen.refresh_bindings = lambda: calls.append(1)
            screen._refresh_view()
            screen._refresh_view()
            assert calls == []  # Textual rebuilds the footer on every call
            screen._job = deployment  # opened by id, it turned out to be a deployment
            screen._refresh_view()
            assert calls == [1]

    asyncio.run(run())


def test_a_job_without_a_status_keeps_its_unknown_pill():
    job = _job(None, sub_jobs=[{"sub_job_id": "JOB_ID:training:0", "job_type": "training"}])
    client = MagicMock()
    client.list_jobs.return_value = [job]
    client.get_job.return_value = job

    async def run():
        app = CortexTrainingLogTUI(client, poll_interval=0.01)
        async with app.run_test(size=(150, 42)) as pilot:
            app.push_screen(JobSummaryScreen(client, "JOB_ID", job=job))
            for _ in range(50):
                await pilot.pause(0.02)
                if isinstance(app.screen, JobSummaryScreen) and _rows(app, "#hero")[0].strip():
                    break
            assert " ? UNKNOWN " in _rows(app, "#hero")[0]  # the pill reads as it did before deployments
            app.workers.cancel_all()
            await pilot.pause(0.1)

    asyncio.run(run())

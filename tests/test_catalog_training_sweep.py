"""Qwen4-35B-A3B's long B300 training file and the smoke-test training sweep.

Everything here uses fake clients: nothing submits a job.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "model-catalog"))

import smoke_test_catalog as smoke_catalog  # noqa: E402
from smoke_test_catalog import build_catalog_request  # noqa: E402
from smoke_test_catalog import build_forward_backward_probe_spec  # noqa: E402
from smoke_test_catalog import build_training_sweep_plan  # noqa: E402
from smoke_test_catalog import parse_seq_lens  # noqa: E402
from smoke_test_catalog import run_data_plane_probes  # noqa: E402

CATALOG_DIR = REPO_ROOT / "model-catalog" / "models"
QWEN4 = "Qwen/Qwen4-35B-A3B"
QWEN4_DIR = CATALOG_DIR / "qwen4-35b-a3b"
LAYOUT_SOURCE = CATALOG_DIR / "qwen3.6-35b-a3b" / "long" / "b300-training-full.json"
SWEEP = [65536, 131072, 262144]


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _training(body: dict) -> tuple[dict, dict]:
    (sub_job,) = body["sub_job_configs"]
    return sub_job, sub_job["training_config"]


# ─── The new catalog file ────────────────────────────────────────────────────


def test_qwen4_long_b300_training_file_has_the_long_layout():
    body = _load(QWEN4_DIR / "long" / "b300-training-full.json")
    sub_job, training = _training(body)

    assert body["hardware"] == "B300"
    assert sub_job["job_type"] == "training"
    assert sub_job["model_name"] == QWEN4
    assert "peft_config" not in sub_job
    assert (
        training["n_gpus"],
        training["max_seq_len"],
        training["sp_size"],
        training["ep_size"],
        training["train_batch_size"],
    ) == (8, 262144, 8, 4, 1)
    # Logical data parallelism n_gpus / sp_size is the global batch.
    assert training["train_batch_size"] == training["n_gpus"] // training["sp_size"]


def test_qwen4_long_b300_training_file_fits_the_model_geometry():
    info = _load(QWEN4_DIR / "model.json")
    _, training = _training(_load(QWEN4_DIR / "long" / "b300-training-full.json"))

    assert info["moe"] == {"num_moe_layers": 40, "topk": 8, "num_experts": 256}
    assert info["moe"]["num_experts"] % training["ep_size"] == 0
    assert training["n_gpus"] % training["ep_size"] == 0
    assert training["max_seq_len"] % training["sp_size"] == 0


def test_qwen4_long_b300_training_file_keeps_qwen4_model_specific_settings():
    standard_sub_job, standard = _training(_load(QWEN4_DIR / "standard" / "b300-training-full.json"))
    long_sub_job, long = _training(_load(QWEN4_DIR / "long" / "b300-training-full.json"))
    _, layout = _training(_load(LAYOUT_SOURCE))

    # Model-specific values come from Qwen4's own standard file.
    for key in ("model_name", "dtype", "seed"):
        assert long_sub_job[key] == standard_sub_job[key]
    for key in ("attn_implementation", "prime_rl", "model_provider", "model_options", "ds_config"):
        assert long[key] == standard[key], key
    assert long["attn_implementation"] == "qsa_flex"
    assert long["prime_rl"] == {"trust_remote_code": True}

    # Layout values come from the Qwen3.6-35B-A3B long B300 file.
    for key in ("n_gpus", "max_seq_len", "sp_size", "ep_size", "train_batch_size", "ac_config", "optimizer"):
        assert long[key] == layout[key], key

    # Nothing else differs from the standard file.
    expected = copy.deepcopy(standard)
    expected.update(
        {key: layout[key] for key in ("max_seq_len", "sp_size", "ep_size", "train_batch_size", "optimizer")}
    )
    assert long == expected


def test_qwen4_long_b300_training_file_is_registered_and_validated():
    info = _load(QWEN4_DIR / "model.json")

    assert "long/b300-training-full" in info["last_validated"]
    assert info["last_validated"]["long/b300-training-full"] == "2026-12-24"
    # The other entries keep their live-run dates.
    assert info["last_validated"]["standard/b300-training-full"] == "2026-12-17"


def test_qwen4_docs_stay_in_sync_with_the_long_training_file():
    models_yaml = (REPO_ROOT / "docs/_data/models.yaml").read_text()
    entry = models_yaml.split("  - id: Qwen/Qwen4-35B-A3B\n", 1)[1].split("  - id:", 1)[0]
    assert "training: true" in entry
    # The long training file's live run is the model's latest validation date.
    assert "last_validated: 2026-12-24" in entry

    compatibility = (REPO_ROOT / "docs/reference/model-compatibility.md").read_text()
    assert "which has no long-context B300 file" not in compatibility
    # The table lists H200 support, and Qwen4 still trains on H200 at standard only.
    assert "| `Qwen/Qwen4-35B-A3B` | MoE | standard | standard, long | 262,144 |" in compatibility

    readme = (REPO_ROOT / "model-catalog/README.md").read_text()
    assert "--seq-lens" in readme


def test_qwen4_long_b300_training_request_builds():
    request = build_catalog_request(CATALOG_DIR, QWEN4, "training-full", context="long", hardware="b300")

    assert request == _load(QWEN4_DIR / "long" / "b300-training-full.json")


# ─── The sweep plan ──────────────────────────────────────────────────────────


def _qwen4_long_request() -> dict:
    return build_catalog_request(CATALOG_DIR, QWEN4, "training-full", context="long", hardware="b300")


def test_parse_seq_lens_keeps_the_given_order():
    assert parse_seq_lens("65536,131072,262144") == SWEEP
    assert parse_seq_lens(" 262144 , 65536") == [262144, 65536]
    assert parse_seq_lens("65536 131072 262144") == SWEEP


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("65536,abc", "not an integer"),
        ("65536,", "not an integer"),
        ("4", "below the minimum"),
        ("65536,65536", "listed twice"),
        ("-8", "below the minimum"),
    ],
)
def test_parse_seq_lens_rejects_bad_lists(text, match):
    with pytest.raises(ValueError, match=match):
        parse_seq_lens(text)


def test_sweep_plan_has_one_single_row_forward_backward_per_length():
    rows = build_training_sweep_plan(_qwen4_long_request(), SWEEP)

    assert rows == [
        {
            "operation": "forward-backward",
            "seqLen": length,
            "sequenceTokens": length,
            "rows": 1,
            "tokens": length,
            "spSize": 8,
            "tokensPerGpu": length // 8,
        }
        for length in SWEEP
    ]


@pytest.mark.parametrize(
    ("lengths", "match"),
    [
        ([65536, 262145], "exceeds the file's max_seq_len 262144"),
        ([300000], "exceeds"),
        ([65540], "not divisible by sp_size 8"),
        ([], "at least one length"),
        ([65536, 65536], "distinct"),
        ([4], "below the minimum"),
    ],
)
def test_sweep_plan_refuses_lengths_the_file_cannot_train(lengths, match):
    with pytest.raises(ValueError, match=match):
        build_training_sweep_plan(_qwen4_long_request(), lengths)


def test_sweep_plan_refuses_an_inference_request():
    request = build_catalog_request(CATALOG_DIR, QWEN4, "inference-full", context="long", hardware="h200")

    with pytest.raises(ValueError, match="training sub-job"):
        build_training_sweep_plan(request, [65536])


@pytest.mark.parametrize("length", SWEEP)
def test_sweep_probe_batch_is_one_row_of_exactly_the_length(length):
    request = _qwen4_long_request()

    spec = build_forward_backward_probe_spec(request, "training-full", seq_len=length)

    (row,) = spec["payload"]["input_ids"]
    assert len(row) == length
    assert spec["payload"]["labels"] == {"strategy": "next_token", "mask_padding": False}


def test_sweep_probe_rl_batch_is_one_row_with_matching_masks():
    request = _qwen4_long_request()

    spec = build_forward_backward_probe_spec(request, "rl-full", seq_len=4096)

    (row,) = spec["payload"]["input_ids"]
    assert len(row) == 4096
    (mask,) = spec["context"]["loss_mask"]["data"]
    assert len(mask) == 4096
    assert spec["processing"]["config"]["global_batch_size"] == 1


def test_sweep_probe_spec_refuses_full_context_with_a_length():
    with pytest.raises(ValueError, match="cannot be combined"):
        build_forward_backward_probe_spec(_qwen4_long_request(), "training-full", full_context=True, seq_len=65536)


def test_default_probe_spec_is_unchanged_without_a_length():
    request = _qwen4_long_request()

    spec = build_forward_backward_probe_spec(request, "training-full")

    assert spec["payload"]["input_ids"] == [[1, 2, 3, 4, 5, 6, 7, 8]]


# ─── The CLI ─────────────────────────────────────────────────────────────────


def _forbid_submission(monkeypatch):
    def _no_client(*_args, **_kwargs):
        raise AssertionError("the plan must not build a client")

    monkeypatch.setattr(smoke_catalog, "_build_client", _no_client)


def _run_cli(monkeypatch, capsys, *argv: str) -> list[dict]:
    _forbid_submission(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["smoke_test_catalog.py", *argv])
    assert smoke_catalog.main() == 0
    return json.loads(capsys.readouterr().out)


def test_cli_prints_the_sweep_plan_without_submitting(monkeypatch, capsys):
    plans = _run_cli(
        monkeypatch,
        capsys,
        "--model-id",
        QWEN4,
        "--context",
        "long",
        "--hardware",
        "b300",
        "--job",
        "training-full",
        "--seq-lens",
        "65536,131072,262144",
    )

    assert [plan["job"] for plan in plans] == ["training-full"] * 3
    source = _load(QWEN4_DIR / "long" / "b300-training-full.json")
    for plan, length in zip(plans, SWEEP):
        assert (plan["seqLen"], plan["sequenceTokens"], plan["rows"], plan["tokens"]) == (length, length, 1, length)
        assert plan["probe"]["operation"] == "forward-backward"
        assert plan["probe"]["tokens"] == length
        # The request is the catalog file with the training window set to the length.
        expected = copy.deepcopy(source)
        expected["sub_job_configs"][0]["training_config"]["max_seq_len"] = length
        assert plan["request"] == expected


@pytest.mark.parametrize(
    "seq_lens_args",
    [
        ["--seq-lens", "65536", "131072", "262144"],
        ["--seq-lens", "65536", "--seq-lens", "131072", "--seq-lens", "262144"],
        ["--seq-lens=65536,131072,262144"],
        ["--seq-lens", "65536,131072", "262144"],
        ["--full-context-training", "--seq-lens", "65536,131072,262144"],
    ],
)
def test_cli_accepts_every_way_of_listing_the_lengths(monkeypatch, capsys, seq_lens_args):
    plans = _run_cli(
        monkeypatch,
        capsys,
        "--model-id",
        QWEN4,
        "--context",
        "long",
        "--hardware",
        "b300",
        "--job",
        "training-full",
        *seq_lens_args,
    )

    assert [plan["sequenceTokens"] for plan in plans] == SWEEP


def test_cli_plan_without_seq_lens_has_no_sweep(monkeypatch, capsys):
    plans = _run_cli(
        monkeypatch,
        capsys,
        "--model-id",
        QWEN4,
        "--context",
        "long",
        "--hardware",
        "b300",
        "--job",
        "training-full",
    )

    assert plans == [{"job": "training-full", "request": _load(QWEN4_DIR / "long" / "b300-training-full.json")}]


def test_cli_sweep_applies_only_to_training_jobs(monkeypatch, capsys):
    plans = _run_cli(
        monkeypatch,
        capsys,
        "--model-id",
        "Qwen/Qwen3.6-35B-A3B",
        "--context",
        "long",
        "--hardware",
        "b300",
        "--job",
        "training-full",
        "--job",
        "inference-full",
        "--seq-lens",
        "131072",
    )

    assert [(plan["job"], plan.get("seqLen")) for plan in plans] == [
        ("training-full", 131072),
        ("inference-full", None),
    ]


@pytest.mark.parametrize(
    "extra",
    [
        ["--job", "training-full", "--seq-lens", "65536,300000"],
        ["--job", "training-full", "--seq-lens", "65540"],
        ["--job", "training-full", "--seq-lens", "65536,65536"],
        ["--job", "inference-full", "--seq-lens", "65536"],
    ],
)
def test_cli_refuses_a_sweep_it_cannot_run(monkeypatch, capsys, extra):
    _forbid_submission(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        ["smoke_test_catalog.py", "--model-id", QWEN4, "--context", "long", "--hardware", "b300", *extra],
    )
    if "inference-full" in extra:
        monkeypatch.setattr(
            sys,
            "argv",
            ["smoke_test_catalog.py", "--model-id", QWEN4, "--context", "long", *extra],
        )

    with pytest.raises(SystemExit) as error:
        smoke_catalog.main()

    assert error.value.code == 2
    assert capsys.readouterr().out == ""


# ─── Running the sweep (fake client) ─────────────────────────────────────────


class FakeClient:
    def __init__(self, results):
        self.results = results
        self.payloads = []
        self.calls = []

    def forward_backward(self, job_id, payload):
        self.payloads.append(payload)
        self.calls.append(("forward-backward", job_id))
        return f"fb-{len(self.payloads)}"

    def step(self, job_id, learning_rate=None):
        self.calls.append(("step", job_id, learning_rate))
        return "step-request"

    def poll_request(self, job_id, request_id):
        self.calls.append(("poll", job_id, request_id))
        if request_id == "step-request":
            return {"global_steps": 1}
        return self.results[int(request_id.split("-")[1]) - 1]


def _record_payload_lengths(monkeypatch):
    lengths = []

    def _payload(request, job, full_context, seq_len=None):
        spec = build_forward_backward_probe_spec(request, job, full_context=full_context, seq_len=seq_len)
        lengths.append([len(row) for row in spec["payload"]["input_ids"]])
        return b"payload"

    monkeypatch.setattr(smoke_catalog, "_build_forward_backward_probe_payload", _payload)
    return lengths


def test_sweep_runs_one_forward_backward_per_length_and_records_reported_metrics(monkeypatch):
    lengths = _record_payload_lengths(monkeypatch)
    client = FakeClient(
        [
            {"avg_loss": 1.5, "metrics": {"tokens_per_second": 1000.0}},
            {"avg_loss": 1.25, "tokens_per_second": 900.0, "peak_memory": {"gpu_peak": 7, "cpu_peak": 3}},
            {"avg_loss": 1.0},
        ]
    )

    probes = run_data_plane_probes(client, "job-1", "training-full", _qwen4_long_request(), seq_lens=SWEEP)

    assert lengths == [[65536], [131072], [262144]]
    assert probes == [
        {
            "operation": "forward-backward",
            "requestId": "fb-1",
            "avgLoss": 1.5,
            "seqLen": 65536,
            "sequenceTokens": 65536,
            "rows": 1,
            "tokens": 65536,
            "tokensPerSecond": 1000.0,
            "peakMemory": None,
        },
        {
            "operation": "forward-backward",
            "requestId": "fb-2",
            "avgLoss": 1.25,
            "seqLen": 131072,
            "sequenceTokens": 131072,
            "rows": 1,
            "tokens": 131072,
            "tokensPerSecond": 900.0,
            "peakMemory": {"gpu_peak": 7, "cpu_peak": 3},
        },
        {
            "operation": "forward-backward",
            "requestId": "fb-3",
            "avgLoss": 1.0,
            "seqLen": 262144,
            "sequenceTokens": 262144,
            "rows": 1,
            "tokens": 262144,
            "tokensPerSecond": None,
            "peakMemory": None,
        },
    ]
    assert [call[0] for call in client.calls] == ["forward-backward", "poll"] * 3


def test_sweep_then_training_step_runs_the_step_once(monkeypatch):
    _record_payload_lengths(monkeypatch)
    client = FakeClient([{"avg_loss": 1.0}, {"avg_loss": 1.0}])

    probes = run_data_plane_probes(
        client, "job-1", "training-full", _qwen4_long_request(), seq_lens=[65536, 262144], training_step=True
    )

    assert [probe["operation"] for probe in probes] == ["forward-backward", "forward-backward", "step"]
    assert ("step", "job-1", 5e-06) in client.calls


def test_sweep_refuses_a_bad_length_before_any_probe(monkeypatch):
    _record_payload_lengths(monkeypatch)
    client = FakeClient([{"avg_loss": 1.0}])

    with pytest.raises(ValueError, match="exceeds"):
        run_data_plane_probes(client, "job-1", "training-full", _qwen4_long_request(), seq_lens=[65536, 524288])

    assert client.calls == []


def test_sweep_stops_on_a_non_finite_loss(monkeypatch):
    _record_payload_lengths(monkeypatch)
    client = FakeClient([{"avg_loss": 1.0}, {"avg_loss": float("nan")}, {"avg_loss": 1.0}])

    with pytest.raises(RuntimeError, match="at 131072 tokens returned non-finite avg_loss"):
        run_data_plane_probes(client, "job-1", "training-full", _qwen4_long_request(), seq_lens=SWEEP)

    assert len(client.payloads) == 2


def test_sweep_replaces_the_full_context_probe(monkeypatch):
    lengths = _record_payload_lengths(monkeypatch)
    client = FakeClient([{"avg_loss": 1.0}, {"avg_loss": 1.0}])

    probes = run_data_plane_probes(
        client,
        "job-1",
        "training-full",
        _qwen4_long_request(),
        seq_lens=[131072, 262144],
        full_context_training=True,
    )

    assert lengths == [[131072], [262144]]
    assert [probe["sequenceTokens"] for probe in probes] == [131072, 262144]


def test_cli_submit_runs_one_job_per_sweep_length_with_a_fake_client(monkeypatch, capsys):
    class FakeServiceClient(FakeClient):
        def __init__(self):
            super().__init__([{"avg_loss": 1.0}] * 3)
            self.bodies = []

        def create_job_from_body(self, body):
            self.bodies.append(body)
            return {"job_id": f"job-{len(self.bodies)}"}

        def wait_for_job(self, job_id):
            return {"status": "JOB_STATE_RUNNING"}

        def cancel_job(self, job_id):
            self.calls.append(("cancel", job_id))

    lengths = _record_payload_lengths(monkeypatch)
    client = FakeServiceClient()
    monkeypatch.setattr(smoke_catalog, "_build_client", lambda *_: client)
    monkeypatch.setattr(smoke_catalog, "_cancel_job", lambda client, job_id, error: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke_test_catalog.py",
            "--model-id",
            QWEN4,
            "--context",
            "long",
            "--hardware",
            "b300",
            "--job",
            "training-full",
            "--seq-lens",
            "65536,131072,262144",
            "--submit",
        ],
    )

    assert smoke_catalog.main() == 0

    results = json.loads(capsys.readouterr().out)
    assert [result["seqLen"] for result in results] == SWEEP
    assert [[probe["tokens"] for probe in result["probes"]] for result in results] == [[length] for length in SWEEP]
    assert lengths == [[length] for length in SWEEP]
    assert [body["sub_job_configs"][0]["training_config"]["max_seq_len"] for body in client.bodies] == SWEEP

"""The decision-model SFT example: data preparation, batch order, the soft-label losses, scoring, and its job."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from recipes.sft_quickstart.decision_model import losses  # noqa: E402
from recipes.sft_quickstart.decision_model import metrics  # noqa: E402
from recipes.sft_quickstart.decision_model import task  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "recipes/sft_quickstart/decision_model/data/example.jsonl"


def _row(**overrides):
    row = {"id": "r1", "question": "Pick one.", "options": ["Red", "Green", "Blue"], "answer": "Green"}
    row.update(overrides)
    return row


# ─── Rendering and validation ────────────────────────────────────────────────


def test_string_options_get_letter_keys_and_the_answer_is_the_key():
    out = task.decision_row(_row(state="Light is on."), 0)

    assert out["keys"] == ["A", "B", "C"]
    assert out["gold"] == "B"
    system, user, assistant = out["messages"]
    assert system == {"role": "system", "content": task.DEFAULT_SYSTEM_PROMPT}
    assert user["content"] == (
        "State:\nLight is on.\n\nQuestion:\nPick one.\n\nOptions:\n- A: Red\n- B: Green\n- C: Blue\n\n"
        "Answer with one option key."
    )
    assert assistant == {"role": "assistant", "content": "B"}


def test_number_and_text_key_styles():
    numbers = task.decision_row(_row(), 0, key_style="numbers")
    text = task.decision_row(_row(), 0, key_style="text")

    assert (numbers["keys"], numbers["gold"]) == (["1", "2", "3"], "2")
    assert (text["keys"], text["gold"]) == (["Red", "Green", "Blue"], "Green")
    assert "- Green\n" in text["messages"][1]["content"]
    assert "State:" not in text["messages"][1]["content"]


def test_explicit_keys_are_kept_and_empty_texts_render_the_key_alone():
    out = task.decision_row(
        _row(options=[{"key": "yes", "text": ""}, {"key": "no", "text": "Not allowed"}], answer="no"), 0
    )

    assert (out["keys"], out["gold"]) == (["yes", "no"], "no")
    assert "- yes\n- no: Not allowed" in out["messages"][1]["content"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"answer": "Purple"}, "is not one of the row's option texts"),
        ({"options": [{"key": "a", "text": "x"}, {"key": "b", "text": "y"}], "answer": "x"}, "is not one of the row's keys"),
        ({"options": ["Only"]}, "at least 2"),
        ({"options": ["Red", "Red", "Blue"], "answer": "Red"}, "duplicate options"),
        ({"options": ["Red", {"key": "g", "text": "Green"}]}, "all strings or all"),
        ({"question": "  "}, "question must be a non-empty string"),
        ({"state": 3}, "state must be a string"),
        ({"options": [{"key": "a b\n", "text": ""}, {"key": "c", "text": ""}], "answer": "c"}, "must be non-empty"),
    ],
)
def test_invalid_rows_are_rejected_with_their_id(overrides, message):
    with pytest.raises(ValueError, match=message) as error:
        task.decision_row(_row(**overrides), 0)
    assert str(error.value).startswith("r1:")


def test_more_than_26_letter_options_ask_for_numbers():
    options = [f"option {i}" for i in range(27)]
    with pytest.raises(ValueError, match="key_style=numbers"):
        task.decision_row(_row(options=options, answer="option 3"), 0)

    assert task.decision_row(_row(options=options, answer="option 3"), 0, key_style="numbers")["gold"] == "4"


def test_shuffling_moves_options_but_the_gold_key_still_names_the_answer():
    for seed in range(20):
        out = task.decision_row(_row(), 0, rng=random.Random(seed))
        user = out["messages"][1]["content"]
        assert f"- {out['gold']}: Green" in user


def test_explicit_keys_travel_with_their_text_when_shuffled():
    row = _row(options=[{"key": "k1", "text": "one"}, {"key": "k2", "text": "two"}, {"key": "k3", "text": "three"}], answer="k2")
    for seed in range(10):
        out = task.decision_row(row, 0, rng=random.Random(seed))
        assert out["gold"] == "k2" and "- k2: two" in out["messages"][1]["content"]


def test_balance_gold_spreads_the_answer_over_positions():
    rows = [_row(id=f"r{i}") for i in range(9)]
    train, _ = task.prepare_rows(rows, balance_gold=True)

    positions = [row["keys"].index(row["gold"]) for row in train]
    assert positions == [0, 1, 2] * 3


def test_teacher_probs_follow_the_options_onto_their_final_keys():
    row = _row(teacher_probs={"Red": 1.0, "Green": 3.0})
    out = task.decision_row(row, 0, rng=random.Random(1))

    by_text = {line.split(": ")[1]: line[2] for line in out["messages"][1]["content"].splitlines() if line.startswith("- ")}
    assert out["teacher_probs"] == {
        by_text["Red"]: 0.25, by_text["Green"]: 0.75, by_text["Blue"]: 0.0,
    }
    assert sum(out["teacher_probs"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("probs", [{"Purple": 1.0}, {"Red": -1.0, "Green": 2.0}, {"Red": 0.0}, [0.5, 0.5]])
def test_bad_teacher_probs_are_rejected(probs):
    with pytest.raises(ValueError, match="teacher_probs"):
        task.decision_row(_row(teacher_probs=probs), 0)


def test_the_split_keeps_each_group_on_one_side_and_is_stable():
    rows = [_row(id=f"r{i}", group=f"g{i % 7}") for i in range(70)]
    train, val = task.prepare_rows(rows, val_fraction=0.3, seed=5)
    again_train, again_val = task.prepare_rows(rows, val_fraction=0.3, seed=5)

    assert {r["group"] for r in train}.isdisjoint({r["group"] for r in val})
    assert val and train
    assert [r["id"] for r in val] == [r["id"] for r in again_val]
    assert len(train) + len(val) == 70 and len(again_train) == len(train)
    assert task.prepare_rows(rows, val_fraction=1.0)[0] == []


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate id"):
        task.prepare_rows([_row(), _row()])


def test_prepare_converts_the_bundled_example(tmp_path):
    pytest.importorskip("chz")
    from recipes.sft_quickstart.decision_model import prepare

    summary = prepare.main(
        prepare.Config(input=str(EXAMPLE), out_dir=str(tmp_path), val_fraction=0.25, shuffle_options=True, balance_gold=True)
    )

    train = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    val = [json.loads(line) for line in (tmp_path / "val.jsonl").read_text().splitlines()]
    assert summary["train_rows"] + summary["val_rows"] == len(EXAMPLE.read_text().splitlines()) == 20
    assert (len(train), len(val)) == (summary["train_rows"], summary["val_rows"])
    assert {r["group"] for r in train}.isdisjoint({r["group"] for r in val})
    for row in train + val:
        assert row["messages"][-1] == {"role": "assistant", "content": row["gold"]}
        assert row["gold"] in row["keys"]


# ─── Batches and saves ───────────────────────────────────────────────────────


def test_batch_schedule_is_deterministic_and_covers_each_epoch():
    lengths = list(range(10))
    first = task.batch_schedule(lengths, batch_size=2, steps=10, seed=3)

    assert first == task.batch_schedule(lengths, batch_size=2, steps=10, seed=3)
    assert sorted(i for batch in first[:5] for i in batch) == list(range(10))
    assert all(len(batch) == 2 for batch in first)


def test_bucketing_groups_similar_lengths_into_one_batch():
    lengths = [1, 100, 2, 101, 3, 102, 4, 103]
    batches = task.batch_schedule(lengths, batch_size=2, steps=4, bucket_chunk=4, seed=0)

    assert sorted(i for batch in batches for i in batch) == list(range(8))
    for batch in batches:
        assert len({lengths[i] >= 100 for i in batch}) == 1


def test_save_steps():
    assert task.save_steps("", 100) == set()
    assert task.save_steps("0.25, 0.5,0.75", 100) == {25, 50, 75}
    assert task.save_steps("0.001", 100) == {1}
    with pytest.raises(ValueError, match="between 0 and 1"):
        task.save_steps("1.0", 100)


# ─── Key spans ───────────────────────────────────────────────────────────────


class _Tokens(list):
    def to_ints(self):
        return list(self)


class _Weights(list):
    def tolist(self):
        return list(self)


class _FakeRenderer:
    """Prompt tokens [1, 2, 3], one token per character of the answer, then end token 9."""

    def __init__(self, extra=()):
        self.extra = list(extra)

    def build_supervised_example(self, messages, train_on_what):
        answer = [ord(ch) for ch in messages[-1]["content"]]
        tokens = [1, 2, 3, *self.extra, *answer, 9]
        weights = [0, 0, 0] + [1] * (len(self.extra) + len(answer) + 1)
        return _Tokens(tokens), _Weights(weights)


class _FakeTokenizer:
    def decode(self, ids):
        return "".join(chr(i) if i > 31 else "<x>" for i in ids)


def test_key_items_cover_prompt_key_and_end_token():
    pytest.importorskip("tinker_cookbook")
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "B"}]

    items = task.key_items(messages, ["A", "BC"], _FakeRenderer(), _FakeTokenizer())

    assert items == [([1, 2, 3, ord("A"), 9], 3), ([1, 2, 3, ord("B"), ord("C"), 9], 3)]


def test_key_items_reject_a_renderer_that_trains_extra_answer_tokens():
    pytest.importorskip("tinker_cookbook")
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "A"}]

    with pytest.raises(ValueError, match="thinking block"):
        task.key_items(messages, ["A"], _FakeRenderer(extra=[5]), _FakeTokenizer())


# ─── Losses ──────────────────────────────────────────────────────────────────

def test_soft_terms_on_a_tiny_distribution():
    log_q = torch.log(torch.tensor([0.5, 0.25, 0.25]))
    p = torch.tensor([0.25, 0.5, 0.25])

    kl = losses.soft_term("kl", log_q, p, 0, lam=2.0, mix=0.0)
    brier = losses.soft_term("brier", log_q, p, 0, lam=2.0, mix=0.0)
    softce = losses.soft_term("softce_brier", log_q, p, 0, lam=2.0, mix=0.5)

    expected_kl = 0.25 * math.log(0.25 / 0.5) + 0.5 * math.log(0.5 / 0.25)
    assert kl.item() == pytest.approx(2.0 * expected_kl)
    assert brier.item() == pytest.approx(2.0 * (0.25**2 + 0.25**2 + 0.0))
    target = [0.625, 0.25, 0.125]
    expected_softce = -sum(t * math.log(q) for t, q in zip(target, [0.5, 0.25, 0.25]))
    expected_brier = sum((q - t) ** 2 for t, q in zip(target, [0.5, 0.25, 0.25]))
    assert softce.item() == pytest.approx(expected_softce + 2.0 * expected_brier)


def test_kl_and_brier_vanish_when_the_student_matches_the_teacher():
    p = torch.tensor([0.7, 0.2, 0.1])
    for kind in ("kl", "brier"):
        assert losses.soft_term(kind, p.log(), p, 0, lam=1.0, mix=0.0).item() == pytest.approx(0.0, abs=1e-7)


def test_unknown_soft_losses_are_rejected():
    with pytest.raises(ValueError, match="soft_loss"):
        losses.decision_loss("focal")
    with pytest.raises(ValueError, match="mix"):
        losses.decision_loss("softce_brier", mix=1.5)


def _items():
    # Row 0: two options, each sequence is 2 prompt tokens + 1 key token + end token (start=2).
    key_ids = [([1, 2, 10, 9], 2), ([1, 2, 11, 9], 2)]
    data = losses.decision_items(0, key_ids, ["A", "B"], "A", {"A": 0.75, "B": 0.25})
    # Row 1: no teacher, so only the gold option is sent.
    data += losses.decision_items(1, key_ids, ["A", "B"], "B", None)
    return data


def test_decision_items_send_every_option_only_with_teacher_probs():
    data = _items()

    assert [(item["row"], item["gold"], item["p"]) for item in data] == [(0, True, 0.75), (0, False, 0.25), (1, True, 0.0)]
    assert data[2]["input_ids"] == [1, 2, 11, 9]


def test_decision_loss_is_ce_plus_the_soft_term_and_ce_alone_without_a_teacher():
    data = _items()
    # logprobs[j] is for token j + 1; the key and end tokens are positions 1 and 2.
    logprobs = [
        torch.tensor([-0.1, math.log(0.6), -0.2], requires_grad=True),
        torch.tensor([-0.1, math.log(0.3), -0.4], requires_grad=True),
        torch.tensor([-0.1, -1.0, -0.5], requires_grad=True),
    ]

    loss, metric = losses.decision_loss("brier", lam=1.0)(data, logprobs)
    loss.backward()

    s = torch.tensor([math.log(0.6) - 0.2, math.log(0.3) - 0.4])
    q = torch.softmax(s, 0)
    row0 = -(math.log(0.6) - 0.2) / 2 + float(((q - torch.tensor([0.75, 0.25])) ** 2).sum())
    row1 = (1.0 + 0.5) / 2
    assert loss.item() == pytest.approx((row0 + row1) / 2, rel=1e-5)
    assert metric["train_nll"] == pytest.approx((0.2 - math.log(0.6) + 1.5) / 4, rel=1e-5)
    assert metric["soft_rows"] == 1.0 and metric["option_acc"] == 1.0
    # The prompt position never gets a gradient.
    assert logprobs[0].grad[0].item() == 0.0 and logprobs[1].grad[1].item() != 0.0


# ─── Metrics and scoring ─────────────────────────────────────────────────────


def _scored(id_, gold, logprobs, group=None):
    return {"id": id_, "group": group, "gold": gold, "keys": list(logprobs), "logprobs": logprobs}


def test_decision_metrics_on_known_rows():
    rows = [
        _scored("1", "A", {"A": 0.0, "B": -10.0}),
        _scored("2", "B", {"A": 0.0, "B": -10.0}),
        _scored("3", "C", {"A": -10.0, "B": -10.0, "C": 0.0, "D": -10.0}),
        _scored("4", "A", {"A": 0.0, "B": -10.0, "C": -10.0, "D": -10.0}),
    ]
    out = metrics.decision_metrics(rows)

    assert out["accuracy"] == 0.75
    assert out["chance_accuracy"] == pytest.approx((0.5 + 0.5 + 0.25 + 0.25) / 4)
    assert out["chance_corrected_accuracy"] == pytest.approx((0.75 - 0.375) / 0.625)
    # Labels A (tp 2, fp 1), B (fn 1), C (tp 1): F1 0.8, 0, 1.
    assert out["macro_f1"] == pytest.approx((0.8 + 0.0 + 1.0) / 3)
    # Every top probability is about 1, so ECE is the error rate; Brier is about 2 on the wrong row.
    assert out["ece"] == pytest.approx(0.25, abs=1e-3)
    assert out["brier"] == pytest.approx(0.5, abs=1e-3)


def test_end_of_turn_scoring_lets_a_longer_key_win_over_its_prefix():
    # Key-only scores: "option_3" is a prefix of "option_36", so it always scores at least as high.
    key_only = _scored("1", "option_36", {"option_3": -0.2, "option_36": -0.9})
    # With the end-of-turn token, option_3 pays for ending early.
    with_eos = _scored("1", "option_36", {"option_3": -0.2 - 3.0, "option_36": -0.9 - 0.05})

    assert metrics.prediction(key_only) == "option_3"
    assert metrics.prediction(with_eos) == "option_36"


def test_paired_bootstrap_resamples_groups_and_brackets_the_difference():
    good = [_scored(str(i), "A", {"A": 0.0, "B": -5.0}, group=f"g{i // 2}") for i in range(40)]
    # Every odd row is wrong.
    bad = [
        _scored(str(i), "A", {"A": -5.0 if i % 2 else 0.0, "B": 0.0 if i % 2 else -5.0}, group=f"g{i // 2}")
        for i in range(40)
    ]

    out = metrics.paired_bootstrap(good, bad, n_boot=300)
    same = metrics.paired_bootstrap(good, good, n_boot=50)

    assert (out["n"], out["groups"], out["diff"]) == (40, 20, 0.5)
    assert out["ci95"][0] <= 0.5 <= out["ci95"][1] and out["ci95"][0] > 0
    assert same["diff"] == 0.0 and same["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="share no row ids"):
        metrics.paired_bootstrap(good, [_scored("x", "A", {"A": 0.0, "B": 0.0})])


def test_score_turns_prompt_logprobs_into_option_scores():
    pytest.importorskip("chz")
    from recipes.sft_quickstart.decision_model import score

    rows = [{"id": "r", "group": "g", "gold": "B", "keys": ["A", "B"]}]
    sequences = [(0, "A", [1, 2, 10, 9], 2), (0, "B", [1, 2, 11, 9], 2)]
    results = [
        {"prompt_logprobs": [None, {"2": {"logprob": -0.1}}, {"10": {"logprob": -2.0}}, {"9": {"logprob": -0.5}}]},
        {"prompt_logprobs": [None, {"2": {"logprob": -0.1}}, {"11": {"logprob": -0.3}}, {"9": {"logprob": -0.1}}]},
    ]

    (record,) = score.scored_rows(rows, sequences, results)

    assert record["logprobs"] == {"A": pytest.approx(-2.5), "B": pytest.approx(-0.4)}
    assert record["pred"] == "B"
    assert record["probs"]["B"] == pytest.approx(1 / (1 + math.exp(-2.1)))


# ─── The training entry point ────────────────────────────────────────────────


def _train_module():
    for dependency in ("chz", "datasets", "tinker_cookbook"):
        pytest.importorskip(dependency)
    from recipes.sft_quickstart.decision_model import train

    return train


def test_answer_sequences_train_on_the_key_and_end_token_only():
    train = _train_module()

    sequence = train.answer_sequence([1, 2, 3, 10, 11, 9], 3)

    # loss_mask[i] weights the prediction of token i + 1: tokens 10, 11 and 9.
    assert sequence.loss_mask == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]


def test_init_adds_the_source_checkpoint_to_the_training_sub_job():
    train = _train_module()

    plain = train.training_body(train.Config(config="unused", dataset="x"))
    body = train.training_body(train.Config(config="unused", dataset="x", init_source_job_id="JOB", init_checkpoint_id="CKPT"))
    staged = train.training_body(train.Config(config="unused", dataset="x", init_stage_path="@DB.SCHEMA.STAGE/run"))

    def source(job):
        (sub,) = [s for s in job["sub_job_configs"] if s["job_type"] == "training"]
        return sub.get("source_checkpoint_info")

    assert source(plain) is None
    assert source(body) == {"source_job_id": "JOB", "checkpoint_id": "CKPT"}
    assert source(staged) == {"external_stage_path": "@DB.SCHEMA.STAGE/run"}


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"dataset": ""}, "pass dataset="),
        ({"soft_loss": "focal"}, "soft_loss must be"),
        ({"start_step": 5}, "start_step needs job_id"),
        ({"init_source_job_id": "JOB"}, "go together"),
        ({"init_stage_path": "@S/p", "init_checkpoint_id": "C"}, "not both"),
    ],
)
def test_bad_settings_are_rejected(settings, message):
    train = _train_module()
    config = train.Config(config="unused", **{"dataset": "x", **settings})

    with pytest.raises(ValueError, match=message):
        train.check_config(config)
        train.init_checkpoint_info(config)


class _FakeClient:
    def __init__(self):
        self.custom_calls = []

    def forward_backward_custom(self, job_id, data, loss_fn):
        logprobs = [torch.full((len(item["input_ids"]) - 1,), -0.5, requires_grad=True) for item in data]
        loss, metric = loss_fn(data, logprobs)
        self.custom_calls.append(data)
        return {"loss": float(loss.detach()), "metrics": metric}


@pytest.mark.parametrize("soft_loss", ["none", "softce_brier"])
def test_a_run_trains_resumes_and_saves_with_a_fake_service(tmp_path, monkeypatch, soft_loss):
    train = _train_module()
    from contextlib import contextmanager

    from recipes.sft_quickstart.decision_model import prepare

    prepare.main(prepare.Config(input=str(EXAMPLE), out_dir=str(tmp_path / "data")))
    client = _FakeClient()
    steps, saves, lrs = [], [], []

    class _Tokenizer(_FakeTokenizer):
        pad_token_id = 0
        eos_token_id = 9

    @contextmanager
    def fake_running_job(client_, body, job_id=None, keep_job=None):
        steps.append(("job", job_id, keep_job))
        yield job_id or "NEW_JOB"

    def fake_forward_backward_step(client_, job_id, kwargs, context=None, learning_rate=None, processing=None):
        lrs.append(learning_rate)
        assert processing["loss_fn"] == "causal_cross_entropy"
        return {"avg_loss": 0.5}, {}

    def fake_optimizer_step(client_, job_id, learning_rate=None):
        lrs.append(learning_rate)
        return {}

    def fake_save(client_, job_id, checkpoint_type="weights-only"):
        saves.append(checkpoint_type)
        return {"checkpoint_id": f"CKPT_{len(saves)}"}

    monkeypatch.setattr(train, "build_renderer", lambda *a, **k: (_Tokenizer(), _FakeRenderer(), "fake"))
    monkeypatch.setattr(train, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(train, "running_job", fake_running_job)
    monkeypatch.setattr(train, "forward_backward_step", fake_forward_backward_step)
    monkeypatch.setattr(train, "optimizer_step", fake_optimizer_step)
    monkeypatch.setattr(train, "save_checkpoint", fake_save)
    monkeypatch.setattr(train, "save_example_checkpoints", lambda c, j: {"weights-only": fake_save(c, j)})

    settings = dict(
        config="unused", dataset=str(tmp_path / "data/train.jsonl"), train_batch_size=4, max_steps=6,
        save_at="0.5", soft_loss=soft_loss, log_path=str(tmp_path / "logs"), lr=1e-5, warmup_ratio=0.5,
    )
    result = train.main(train.Config(**settings))

    assert result == {"job_id": "NEW_JOB", "checkpoint_id": "CKPT_2"}
    assert saves == ["weights-only", "weights-only", "resumable"]
    assert len(lrs) == 6 and lrs[0] < lrs[2] == 1e-5 and lrs[-1] < lrs[2]
    if soft_loss != "none":
        assert len(client.custom_calls) == 6
        assert any(sum(item["row"] == 0 for item in data) > 1 for data in client.custom_calls)

    # A resume runs only the remaining steps, at the same learning rates, and cancels the job at the end.
    resumed_lrs = list(lrs)
    lrs.clear()
    train.main(train.Config(**settings, job_id="OLD_JOB", start_step=4, save_final_resumable=False))

    assert lrs == resumed_lrs[4:]
    assert steps[-1] == ("job", "OLD_JOB", False)


# ─── Tokenizer-compat import directory ───────────────────────────────────────


def test_the_compat_import_dir_links_weights_and_drops_remote_code(tmp_path):
    pytest.importorskip("chz")
    from recipes.sft_quickstart.decision_model import compat_import

    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "model-00001-of-00001.safetensors").write_bytes(b"w")
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": "x.Tok"}}))
    (checkpoint / "tokenization_custom.py").write_text("")
    (checkpoint / "preprocessor_config.json").write_text(json.dumps({"image_processor_type": "P", "auto_map": {"a": "b"}}))
    compat = tmp_path / "compat"
    compat.mkdir()
    (compat / "tokenizer.json").write_text("{}")
    (compat / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))

    files = compat_import.build_import_dir(
        checkpoint, tmp_path / "out", {name: compat / name for name in ("tokenizer.json", "tokenizer_config.json")}
    )

    assert files == [
        "config.json", "model-00001-of-00001.safetensors", "preprocessor_config.json", "tokenizer.json",
        "tokenizer_config.json",
    ]
    assert (tmp_path / "out/config.json").is_symlink()
    assert json.loads((tmp_path / "out/preprocessor_config.json").read_text()) == {"image_processor_type": "P"}
    assert "auto_map" not in (tmp_path / "out/tokenizer_config.json").read_text()

    (compat / "tokenizer_config.json").write_text(json.dumps({"auto_map": {}}))
    with pytest.raises(ValueError, match="still has auto_map"):
        compat_import.build_import_dir(checkpoint, tmp_path / "out2", {"tokenizer_config.json": compat / "tokenizer_config.json"})


# ─── Deduplication and label priors ──────────────────────────────────────────


def test_dedupe_drops_repeats_whatever_their_id_or_option_order():
    rows = [
        _row(id="a"),
        _row(id="b", options=["Blue", "Red", "Green"]),
        _row(id="c", question="  Pick one.  "),
        _row(id="d", state="Different state."),
    ]

    kept, dropped, conflicts = task.dedupe_rows(rows)

    assert [row["id"] for row in kept] == ["a", "d"]
    assert (dropped, conflicts) == (2, [])


def test_dedupe_reports_the_same_prompt_with_two_answers():
    kept, dropped, conflicts = task.dedupe_rows([_row(id="a"), _row(id="b", answer="Red"), _row(id="c")])

    assert [row["id"] for row in kept] == ["a", "b"]
    assert (dropped, conflicts) == (1, ["a", "b"])


def test_label_shares_use_the_answer_as_the_input_names_it():
    train, _ = task.prepare_rows(
        [_row(id="a"), _row(id="b", answer="Red"), _row(id="c", answer="Green", question="Other.")], shuffle_options=True
    )

    assert [row["label"] for row in train] == ["Green", "Red", "Green"]
    assert task.label_shares(train) == {"Green": pytest.approx(2 / 3), "Red": pytest.approx(1 / 3)}


def test_prepare_dedupes_before_the_split_and_reports_priors(tmp_path):
    pytest.importorskip("chz")
    from recipes.sft_quickstart.decision_model import prepare

    source = tmp_path / "in.jsonl"
    rows = [_row(id=f"r{i}", group=f"g{i}") for i in range(3)] + [_row(id="x", group="gx", answer="Red", state="s")]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    summary = prepare.main(prepare.Config(input=str(source), out_dir=str(tmp_path / "out"), val_fraction=0.5))
    kept_all = prepare.main(prepare.Config(input=str(source), out_dir=str(tmp_path / "all"), dedupe=False))

    assert summary["duplicates_dropped"] == 2 and summary["train_rows"] + summary["val_rows"] == 2
    assert kept_all["duplicates_dropped"] == 0 and kept_all["train_rows"] == 4
    assert kept_all["train_label_shares"] == {"Green": 0.75, "Red": 0.25}

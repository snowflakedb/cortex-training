import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from recipes.sft_quickstart.classifier.task import build_items  # noqa: E402
from recipes.sft_quickstart.classifier.task import classification_metrics  # noqa: E402
from recipes.sft_quickstart.classifier.task import hard_loss  # noqa: E402
from recipes.sft_quickstart.classifier.task import label_spans  # noqa: E402
from recipes.sft_quickstart.classifier.task import parse_labels  # noqa: E402
from recipes.sft_quickstart.classifier.task import parse_prediction  # noqa: E402
from recipes.sft_quickstart.classifier.task import soft_loss  # noqa: E402
from recipes.sft_quickstart.classifier.task import target_distribution  # noqa: E402

LABELS = ("SATISFIED", "DISSATISFIED", "NA")
TOKENS = {"SATISFIED": [7], "DISSATISFIED": [8, 7], "NA": [9]}  # DISSATISFIED takes two tokens


def fake_sequence(messages):
    """Prompt tokens [1, 2, 3], the label's tokens, then end-of-turn [5].

    As in ``TrainSequence``, ``loss_mask[i]`` weights the prediction of token ``i + 1``, so the mask
    that trains on the label and end-of-turn starts one position before the label.
    """
    label = TOKENS[messages[-1]["content"]]
    ids = [1, 2, 3, *label, 5]
    return SimpleNamespace(input_ids=ids, loss_mask=[0, 0] + [1] * (len(label) + 1) + [0])


def row(label, probs=None):
    out = {"messages": [{"role": "user", "content": "how did it go?"}, {"role": "assistant", "content": label}]}
    if probs:
        out["label_probs"] = probs
    return out


def test_parse_labels_needs_two_distinct_names():
    assert parse_labels(" YES , NO ") == ("YES", "NO")
    for bad in ("YES", "YES,YES", "YES,,NO"):
        with pytest.raises(ValueError):
            parse_labels(bad)


def test_label_spans_cover_multi_token_labels():
    sequences = [fake_sequence(row(label)["messages"]) for label in LABELS]
    assert label_spans(sequences) == [(3, 4), (3, 5), (3, 4)]


def test_label_spans_keep_a_shared_first_token():
    # YES, NO, NA where NO and NA share their first token, as N + O and N + A.
    tokens = {"YES": [6], "NO": [4, 7], "NA": [4, 8]}

    def seq(label):
        ids = [1, 2, 3, *tokens[label], 5]
        return SimpleNamespace(input_ids=ids, loss_mask=[0, 0] + [1] * (len(tokens[label]) + 1) + [0])

    assert label_spans([seq("YES"), seq("NO"), seq("NA")]) == [(3, 4), (3, 5), (3, 5)]
    # Without YES, the renderings differ only after the shared N; the span must still start at N.
    assert label_spans([seq("NO"), seq("NA")]) == [(3, 5), (3, 5)]


def test_label_spans_reject_identical_renderings():
    same = SimpleNamespace(input_ids=[1, 2, 6, 5], loss_mask=[0, 1, 1, 0])
    with pytest.raises(ValueError):
        label_spans([same, same])


def test_targets_soft_probs_smoothing_and_validation():
    assert target_distribution(row("NA", {"SATISFIED": 2, "NA": 2}), LABELS) == [0.5, 0.0, 0.5]
    smoothed = target_distribution(row("NA"), LABELS, label_smoothing=0.3)
    assert smoothed == pytest.approx([0.1, 0.1, 0.8])
    with pytest.raises(ValueError, match="not in"):
        target_distribution(row("NA", {"MAYBE": 1.0}), LABELS)
    with pytest.raises(ValueError, match="not one of"):
        target_distribution(row("MAYBE"), LABELS)


def test_hard_items_are_one_sft_sequence():
    items = build_items(row("NA"), 0, labels=LABELS, label_mode="hard", label_smoothing=0.0, to_sequence=fake_sequence)
    assert len(items) == 1 and items[0]["input_ids"] == [1, 2, 3, 9, 5]
    assert items[0]["loss_mask"] == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="needs label_mode=soft"):
        build_items(row("NA"), 0, labels=LABELS, label_mode="hard", label_smoothing=0.1, to_sequence=fake_sequence)


def logprobs_for(items, label_logprob):
    """Log-probabilities where each label token gets its share of the label's total log-probability."""
    out = []
    for item in items:
        lp = torch.full((len(item["input_ids"]) - 1,), -0.1)
        start, end = item["span"]
        lp[start - 1 : end - 1] = label_logprob[item["label"]] / (end - start)
        out.append(lp.requires_grad_())
    return out


def test_soft_loss_vocab_and_labels_normalization():
    items = build_items(
        row("NA", {"SATISFIED": 0.2, "NA": 0.8}), 0, labels=LABELS, label_mode="soft", label_smoothing=0.0,
        to_sequence=fake_sequence,
    )
    assert [item["target"] for item in items] == pytest.approx([0.2, 0.0, 0.8])
    label_logprob = [math.log(0.3), math.log(0.1), math.log(0.5)]

    loss, metrics = soft_loss("vocab")(items, logprobs_for(items, label_logprob))
    assert float(loss.detach()) == pytest.approx(-(0.2 * label_logprob[0] + 0.8 * label_logprob[2]), rel=1e-5)
    assert metrics["train_acc"] == 1.0 and metrics["label_mass"] == pytest.approx(0.9, rel=1e-5)

    loss, _ = soft_loss("labels")(items, logprobs_for(items, label_logprob))
    renormalized = [math.log(p / 0.9) for p in (0.3, 0.1, 0.5)]
    assert float(loss.detach()) == pytest.approx(-(0.2 * renormalized[0] + 0.8 * renormalized[2]), rel=1e-5)


def test_one_hot_soft_loss_equals_gold_label_nll():
    items = build_items(row("SATISFIED"), 0, labels=LABELS, label_mode="soft", label_smoothing=0.0,
                        to_sequence=fake_sequence)
    loss, _ = soft_loss("vocab")(items, logprobs_for(items, [math.log(0.6), math.log(0.2), math.log(0.1)]))
    assert float(loss.detach()) == pytest.approx(-math.log(0.6), rel=1e-5)


def test_hard_loss_is_token_mean_nll():
    items = [{"input_ids": [1, 2, 3, 9, 5], "loss_mask": [0, 0, 1, 1]}]
    lp = torch.tensor([-5.0, -5.0, -0.2, -0.4], requires_grad=True)
    loss, metrics = hard_loss(items, [lp])
    assert float(loss.detach()) == pytest.approx(0.3) and metrics["loss_weight_sum"] == 2.0


def test_parse_prediction_prefers_longer_labels():
    assert parse_prediction("dissatisfied, sadly", LABELS) == "DISSATISFIED"
    assert parse_prediction("**Satisfied**", LABELS) == "SATISFIED"
    assert parse_prediction("N/A", LABELS) is None
    assert parse_prediction("no", ("YES", "NO")) == "NO"
    assert parse_prediction(" NA", ("YES", "NO", "NA")) == "NA"
    assert parse_prediction("No.", ("YES", "NO", "NA")) == "NO"


def test_classification_metrics_per_label_and_macro():
    metrics = classification_metrics(["NA", "NA", "SATISFIED"], ["NA", "SATISFIED", None], LABELS)
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["per_label"]["NA"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3), "support": 2}
    assert metrics["confusion"]["SATISFIED"]["None"] == 1
    assert metrics["unparsed_rate"] == pytest.approx(1 / 3)
    assert metrics["macro_f1"] == pytest.approx((0.0 + 0.0 + 2 / 3) / 3)

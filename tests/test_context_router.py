import json

import pytest

from recipes.sft_quickstart.context_router.task import ROUTER_SYSTEM_PROMPT
from recipes.sft_quickstart.context_router.task import build_qa_text
from recipes.sft_quickstart.context_router.task import packet_rows
from recipes.sft_quickstart.context_router.task import parse_label
from recipes.sft_quickstart.context_router.task import score
from recipes.sft_quickstart.context_router.task import topic_documents
from recipes.sft_quickstart.context_router.task import turn_labels

PACKET = {
    "id": "train1_T04_software",
    "turns": [
        {"topic": 1, "user": "Why is the deploy failing?"},
        {"topic": 1, "user": "Can you retry it?"},
        {"topic": 2, "user": "Summarize the Q2 budget."},
        {"topic": 1, "user": "Back to the deploy: did it pass?"},
    ],
    "docs": [
        {"topic": 1, "title": "Deploy log", "text": "exit 1", "distractor": False, "doc_id": "D001"},
        {"topic": 1, "title": "Old log", "text": "noise", "distractor": True, "doc_id": "D002"},
    ],
}


def test_labels_mark_only_topic_openings_as_breaks():
    assert turn_labels(PACKET["turns"]) == ["NO", "YES", "NO", "YES"]


def test_qa_text_leaves_the_last_question_unanswered():
    text = build_qa_text(["q1", "q2"], ["a1"])
    assert text.splitlines() == [
        "Question 1: q1",
        "Answer 1: a1",
        "Question 2: q2",
        "",
        "Does the last question have relation to any of the previous turns?",
    ]


def test_packet_rows_build_one_row_per_decision():
    rows = packet_rows(PACKET, ["a1", "a2", "a3"])
    assert [row["id"] for row in rows] == [f"train1_T04_software#t{k}" for k in (2, 3, 4)]
    assert [row["messages"][-1]["content"] for row in rows] == ["YES", "NO", "YES"]
    assert all(row["messages"][0]["content"] == ROUTER_SYSTEM_PROMPT for row in rows)
    last = rows[-1]["messages"][1]["content"]
    assert "Answer 3: a3" in last and last.count("Answer") == 3
    json.dumps(rows)


def test_packet_rows_need_an_answer_for_every_prior_turn():
    with pytest.raises(ValueError, match="2 answers for 4 turns"):
        packet_rows(PACKET, ["a1", "a2"])


def test_topic_documents_skip_distractors():
    assert topic_documents(PACKET, 1, 3) == "[D001] Deploy log\nexit 1"
    assert topic_documents(PACKET, 9, 3) == "(no documents found)"


def test_parse_label_finds_the_word():
    assert parse_label(" No.") == "NO"
    assert parse_label("**YES**") == "YES"
    assert parse_label("NOTE: unsure") is None


def test_score_treats_breaks_as_positive():
    metrics = score(["NO", "NO", "YES", "YES"], ["NO", "YES", "NO", "maybe"])
    assert metrics["recall_no"] == 0.5
    assert metrics["precision_no"] == 0.5
    assert metrics["false_alarm_rate"] == 0.5
    assert metrics["unparsed_rate"] == 0.25
    assert metrics["always_yes_accuracy"] == 0.5


def test_score_rejects_misaligned_files():
    with pytest.raises(ValueError, match="3 completions for 2 labels"):
        score(["NO", "YES"], ["NO", "YES", "NO"])


def test_client_overrides_pass_poll_timeout_only_when_set():
    from types import SimpleNamespace

    from recipes.utils import client_overrides

    assert client_overrides(SimpleNamespace(poll_timeout=7200.0)) == {"poll_timeout": 7200.0}
    assert client_overrides(SimpleNamespace(poll_timeout=None)) == {}
    assert client_overrides(SimpleNamespace()) == {}


def test_rows_carry_decision_types_for_breakdowns():
    from recipes.sft_quickstart.context_router.task import decision_type

    packet = {
        **PACKET,
        "turns": [
            {**PACKET["turns"][0], "boundary": None, "hard_continuation": False},
            {**PACKET["turns"][1], "boundary": None, "hard_continuation": True},
            {**PACKET["turns"][2], "boundary": "same_goal_new_entity", "hard_continuation": False},
            {**PACKET["turns"][3], "boundary": None, "hard_continuation": False},
        ],
    }
    rows = packet_rows(packet, ["a1", "a2", "a3"])
    assert [decision_type(row) for row in rows] == ["cont:hard", "switch:same_goal_new_entity", "cont:plain"]

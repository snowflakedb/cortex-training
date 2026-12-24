import json

from recipes.inference.generate import _load_prompt_rows


def _write(tmp_path, rows):
    path = tmp_path / "prompts.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return str(path)


def test_single_user_message_keeps_prompt_only(tmp_path):
    rows = _load_prompt_rows(
        _write(tmp_path, [{"messages": [{"role": "user", "content": "hi"}]}])
    )
    assert rows[0]["prompt"] == "hi"
    assert rows[0]["messages"] == [{"role": "user", "content": "hi"}]


def test_chat_drops_trailing_assistant_answer(tmp_path):
    chat = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "YES"},
    ]
    rows = _load_prompt_rows(_write(tmp_path, [{"id": "a", "messages": chat}]))
    assert rows[0]["id"] == "a"
    assert rows[0]["prompt"] == "question"
    assert rows[0]["messages"] == chat[:2]


def test_plain_prompt_has_no_messages(tmp_path):
    rows = _load_prompt_rows(_write(tmp_path, [{"prompt": "p"}]))
    assert rows[0]["prompt"] == "p"
    assert "messages" not in rows[0]

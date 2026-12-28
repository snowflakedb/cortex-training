"""The computer-use chat server over generate: prompts, the thought split, the token ban and error codes."""

from __future__ import annotations

import base64
import json
import logging
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import requests

from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ImageChunk
from cortex_training.model_input import ModelInput
from cortex_training.wire import WireError
from recipes.cua_qwen4 import server as cua

TOOL_CALL, THINK_END, IM_END = 248058, 248069, 248046
SPECIAL = {
    TOOL_CALL: "<tool_call>",
    THINK_END: "</think>",
    IM_END: "<|im_end|>",
    248045: "<|im_start|>",
    248053: "<|vision_start|>",
    248054: "<|vision_end|>",
    248056: "<|image_pad|>",
}
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 8
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 8


class Tokenizer:
    """Special tokens are single ids; other characters are their code points."""

    def encode(self, text, add_special_tokens=False):
        ids, index = [], 0
        names = {name: token for token, name in SPECIAL.items()}
        while index < len(text):
            for name, token in names.items():
                if text.startswith(name, index):
                    ids.append(token)
                    index += len(name)
                    break
            else:
                ids.append(ord(text[index]))
                index += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(
            ("" if skip_special_tokens else SPECIAL[token]) if token in SPECIAL else chr(token) for token in ids
        )


class Processor:
    image_token = "<|image_pad|>"

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.calls = []

    def apply_chat_template(self, conversation, add_generation_prompt, tokenize, enable_thinking):
        self.calls.append(enable_thinking)
        out = []
        for message in conversation:
            out.append(f"<|im_start|>{message['role']}\n")
            for item in message["content"]:
                out.append("<|vision_start|><|image_pad|><|vision_end|>" if item["type"] == "image" else item["text"])
            out.append("<|im_end|>\n")
        return "".join(out) + "<|im_start|>assistant\n"


class Client:
    """Scripted generate replies: each a list of ids, or an exception to raise."""

    def __init__(self, replies, status="RUNNING"):
        self.replies, self.calls, self.status = list(replies), [], status

    def generate(self, job_id, prompts, sampling_params, wait_seconds):
        self.calls.append((prompts[0], dict(sampling_params)))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        ids, finish = reply if isinstance(reply, tuple) else (reply, "stop")
        result = {"results": [{"token_ids": ids, "finish_reason": finish, "text": "stripped"}]}
        return SimpleNamespace(result=result, request_id="request-1")

    def get_job(self, job_id):
        return {"status": self.status}


def ids(text):
    return Tokenizer().encode(text)


def make(replies, **kwargs):
    processor = Processor()
    return cua.ChatServer(Client(replies), "job-1", processor, **kwargs), processor


def data_url(data, kind="png"):
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(data).decode()}}


def raw_messages(n_images=1):
    content = [{"type": "text", "text": "<|im_start|>user\nscreen:<|vision_start|>"}]
    for _ in range(n_images):
        content += [data_url(PNG), {"type": "text", "text": "<|vision_end|>"}]
    content.append({"type": "text", "text": "<|im_end|>\n<|im_start|>assistant\n"})
    return [{"role": "user", "content": content}]


# Prompts ----------------------------------------------------------------------


def test_raw_prompts_put_each_image_where_its_part_is():
    server, _ = make([])
    prompt, mode, n_images = server.model_input(raw_messages(2))

    assert mode == "raw" and n_images == 2
    kinds = [type(chunk).__name__ for chunk in prompt.chunks]
    assert kinds == ["EncodedTextChunk", "ImageChunk", "EncodedTextChunk", "ImageChunk", "EncodedTextChunk", "EncodedTextChunk"]
    assert prompt.chunks[0].tokens == tuple(ids("<|im_start|>user\nscreen:<|vision_start|>"))
    assert prompt.chunks[1].data == PNG and prompt.chunks[1].format == "png"


def test_chat_prompts_render_the_template_and_split_at_the_image_token():
    server, processor = make([])
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [data_url(JPEG, "jpeg"), {"type": "text", "text": "Where?"}]}]
    prompt, mode, n_images = server.model_input(messages)

    assert mode == "chat" and n_images == 1 and processor.calls == [False]
    assert prompt.chunks[1].format == "jpeg"
    text = Tokenizer().decode(list(prompt.chunks[0].tokens) + list(prompt.chunks[2].tokens))
    assert text == processor.apply_chat_template(
        [{"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
         {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Where?"}]}],
        True, False, False,
    ).replace("<|image_pad|>", "")


def test_more_images_than_the_cap_are_refused_before_generate():
    server, _ = make([], max_images=3)
    server.model_input(raw_messages(3))

    with pytest.raises(cua.BadRequest, match="4 images in one prompt; generate takes at most 3"):
        server.model_input(raw_messages(4))
    assert cua.DEFAULT_MAX_IMAGES == 64


@pytest.mark.parametrize(
    ("part", "message"),
    [
        ({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}, "only data: URLs"),
        (data_url(b"GIF89a"), "PNG or JPEG"),
    ],
)
def test_bad_images_are_bad_requests(part, message):
    server, _ = make([])
    with pytest.raises(cua.BadRequest, match=message):
        server.model_input([{"role": "user", "content": [{"type": "text", "text": "<|im_start|>"}, part]}])


# Replies and the thought split ------------------------------------------------


def test_the_reply_is_decoded_from_ids_and_split_at_the_end_of_thinking():
    server, _ = make([ids("Open the menu.</think>click(1, 2)<|im_end|>")])
    out = server.complete({"messages": raw_messages(), "max_tokens": 64})
    message = out["choices"][0]["message"]

    assert message == {"role": "assistant", "content": "click(1, 2)", "reasoning_content": "Open the menu."}
    assert out["usage"]["completion_tokens"] == len(ids("Open the menu.</think>click(1, 2)<|im_end|>"))
    assert out["generate"]["mode"] == "raw" and out["generate"]["images"] == 1


def test_no_marker_leaves_everything_in_content():
    server, _ = make([ids("thinking that ran out")])
    message = server.complete({"messages": raw_messages()})["choices"][0]["message"]

    assert message["content"] == "thinking that ran out" and message["reasoning_content"] is None


def test_sampling_params_follow_the_openai_body():
    server, _ = make([ids("a")])
    server.complete({"messages": raw_messages(), "max_completion_tokens": 9, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stop": "x"})

    assert server.client.calls[0][1] == {"max_tokens": 9, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stop": ["x"]}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"stream": True}, "stream is not supported"),
        ({"n": 2}, "only n=1"),
        ({"messages": []}, "non-empty list"),
        ({"logit_bias": {"5": -50}}, "above -100"),
        ({"max_tokens": 0}, "max_tokens must be positive"),
    ],
)
def test_requests_that_cannot_succeed_are_bad_requests(body, message):
    server, _ = make([ids("a")])
    with pytest.raises(cua.BadRequest, match=message):
        server.complete({"messages": raw_messages(), **body})
    assert server.client.calls == []


# The ban ----------------------------------------------------------------------

BAN = {"logit_bias": {str(TOOL_CALL): -100}}


def ban(replies, prompt=None, **body):
    server, _ = make(replies)
    if prompt is not None:
        server.model_input = lambda messages: (prompt, "raw", 1)
    out = server.complete({"messages": raw_messages(), "max_tokens": 100, "temperature": 1.0, **BAN, **body})
    return out, server.client.calls


def test_a_reply_without_the_banned_id_takes_one_generate():
    out, calls = ban([ids("ok</think>noop()<|im_end|>")])

    assert len(calls) == 1 and "logit_bias" not in calls[0][1]
    assert out["generate"]["ban"] == [TOOL_CALL] and out["generate"]["rejections"] == 0
    assert out["choices"][0]["message"]["content"] == "noop()"


def test_a_banned_id_is_cut_and_generate_continues_from_the_kept_ids():
    image = ImageChunk(data=PNG, format="png")
    prompt = ModelInput(chunks=(EncodedTextChunk(tokens=(1, 2)), image, EncodedTextChunk(tokens=(3,))))
    out, calls = ban([ids("abc<tool_call>zzz"), ids("d</think>click(1, 2)<|im_end|>")], prompt=prompt)

    assert len(calls) == 2 and calls[1][1]["max_tokens"] == 97
    chunks = calls[1][0].chunks
    assert chunks[0].tokens == (1, 2) and chunks[1] is image and chunks[2].tokens == (3, *ids("abc"))
    message = out["choices"][0]["message"]
    assert message["reasoning_content"] == "abcd" and message["content"] == "click(1, 2)"
    assert out["generate"]["rejections"] == 1


def test_rejections_account_for_max_tokens_across_resamples():
    out, calls = ban([ids("ab<tool_call>"), ids("<tool_call>q"), ids("cdefg<tool_call>"), ids("h<|im_end|>")])

    assert [c[1]["max_tokens"] for c in calls] == [100, 98, 98, 93]
    assert out["choices"][0]["message"]["content"] == "abcdefgh" and out["generate"]["rejections"] == 3


def test_the_reply_is_cut_after_the_rejection_cap():
    out, calls = ban([ids("a<tool_call>")] * (cua.MAX_REJECTIONS + 1))

    assert len(calls) == cua.MAX_REJECTIONS + 1 and out["generate"]["cut"] == f"{cua.MAX_REJECTIONS} rejections"
    assert out["choices"][0]["message"]["content"] == "a" * (cua.MAX_REJECTIONS + 1)
    assert out["choices"][0]["finish_reason"] == "content_filter"


def test_temperature_zero_cuts_at_the_banned_id():
    out, calls = ban([ids("xy<tool_call>zz")], temperature=0)

    assert len(calls) == 1 and out["generate"]["cut"] == "temperature 0"
    assert out["choices"][0]["message"]["content"] == "xy" and out["choices"][0]["finish_reason"] == "content_filter"


def test_max_tokens_used_up_ends_with_length():
    out, calls = ban([(ids("a" * 99 + "<tool_call>"), "length")], max_tokens=99)

    assert len(calls) == 1 and out["generate"]["cut"] == "max_tokens"
    assert out["choices"][0]["finish_reason"] == "length"


def test_a_prompt_ending_in_an_image_gets_the_kept_ids_as_a_new_chunk():
    image = ImageChunk(data=PNG, format="png")
    prompt = ModelInput(chunks=(EncodedTextChunk(tokens=(1,)), image))
    _, calls = ban([ids("ab<tool_call>"), ids("c<|im_end|>")], prompt=prompt)

    assert calls[1][0].chunks[1] is image and calls[1][0].chunks[2].tokens == tuple(ids("ab"))


def test_without_a_ban_the_banned_token_is_left_alone():
    out, calls = ban([ids("a<tool_call><|im_end|>")], logit_bias=None)

    assert len(calls) == 1 and "<tool_call>" in out["choices"][0]["message"]["content"] and "ban" not in out["generate"]
    assert cua.banned_ids({"logit_bias": {"7": -100, "9": -1e9}}) == {7, 9}


def test_the_reply_is_cut_at_the_first_stop_string():
    server, _ = make([ids("t</think>click()END junk STOP more<|im_end|>")])
    out = server.complete({"messages": raw_messages(), "stop": ["STOP", "END"]})

    assert out["choices"][0]["message"]["content"] == "click()" and out["choices"][0]["finish_reason"] == "stop"
    assert cua.cut_at_stop("abc", ["", "z"]) == ("abc", False)


def test_a_stop_string_across_a_resample_boundary_cuts_the_reply():
    out, calls = ban([ids("xa<tool_call>"), (ids("bzz"), "length")], stop="ab")

    assert len(calls) == 2 and out["choices"][0]["message"]["content"] == "x"
    assert out["choices"][0]["finish_reason"] == "stop"


def test_resampling_ends_once_the_kept_ids_hold_a_stop_string():
    out, calls = ban([ids("xa<tool_call>"), ids("b<tool_call>"), ids("never")], stop=["ab"])

    assert len(calls) == 2 and out["choices"][0]["message"]["content"] == "x"


def test_usage_counts_the_prompt_once_after_a_resample():
    server, _ = make([])
    replies = [ids("ab<tool_call>"), ids("c<|im_end|>")]

    def generate(prompt, params):
        n_prompt = sum(len(c.tokens) for c in prompt.chunks if isinstance(c, EncodedTextChunk))
        return {"token_ids": replies.pop(0), "finish_reason": "stop", "prompt_token_ids": list(range(n_prompt))}

    server._generate = generate
    plain = server.complete({"messages": raw_messages(), "logit_bias": None})
    replies[:] = [ids("ab<tool_call>"), ids("c<|im_end|>")]
    banned = server.complete({"messages": raw_messages(), **BAN})

    assert banned["generate"]["rejections"] == 1
    assert banned["usage"]["prompt_tokens"] == plain["usage"]["prompt_tokens"]


def test_text_without_token_ids_cannot_be_checked_for_a_ban():
    server, _ = make([])
    server._generate = lambda prompt, params: {"text": "<tool_call>", "finish_reason": "stop"}

    with pytest.raises(RuntimeError, match="token ban"):
        server.complete({"messages": raw_messages(), **BAN})
    assert cua.error_status(RuntimeError()) == 502


# HTTP -------------------------------------------------------------------------


def _http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.exceptions.HTTPError(f"{status} refused", response=response)


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (cua.BadRequest("x"), 400),
        (ValueError("prompt longer than max_seq_len"), 400),
        (_http_error(413), 400),
        (_http_error(400), 400),
        (_http_error(503), 502),
        (_http_error(429), 503),
        (WireError("bad frame"), 502),
        (requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0), 502),
        (requests.exceptions.InvalidJSONError("bad body"), 502),
        (RuntimeError("Request ended with state 'failed'"), 502),
        (requests.exceptions.ConnectionError("down"), 502),
    ],
)
def test_error_status(exc, status):
    assert cua.error_status(exc) == status


@pytest.fixture
def http(caplog):
    caplog.set_level(logging.INFO, logger=cua.__name__)
    servers = []

    def start(replies, key=None, status="RUNNING", **handler):
        server, _ = make(replies)
        server.client.status = status
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), cua.make_handler(server, key, **handler))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def call(url, path, body=None, key=None):
    request = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode())
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_http_chat_models_and_health(http):
    url = http([ids("t</think>a<|im_end|>")])

    status, out = call(url, "/v1/chat/completions", {"messages": raw_messages()})
    assert status == 200 and out["choices"][0]["message"]["content"] == "a"
    assert call(url, "/v1/models") == (200, {"object": "list", "data": [{"id": "job-1", "object": "model", "root": cua.DEFAULT_MODEL}]})
    assert call(url, "/health") == (200, {"running": True})
    assert call(http([], status="PENDING"), "/health") == (503, {"running": False})


def test_http_client_errors_are_400_with_a_logged_traceback(http, caplog):
    url = http([_http_error(413)])

    status, out = call(url, "/v1/chat/completions", {"messages": raw_messages()})
    assert status == 400 and out["error"]["type"] == "HTTPError"
    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert out["error"]["id"] in record.getMessage() and record.exc_info is not None


def test_http_service_failures_are_502_and_bad_json_is_400(http):
    url = http([RuntimeError("Request ended with state 'failed'")])
    assert call(url, "/v1/chat/completions", {"messages": raw_messages()})[0] == 502

    request = urllib.request.Request(url + "/v1/chat/completions", data=b"{not json")
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=10)
    assert caught.value.code == 400


def test_http_key(http):
    url = http([ids("a")], key="secret")

    assert call(url, "/v1/models")[0] == 401
    assert call(url, "/v1/models", key="wrong")[0] == 401
    assert call(url, "/v1/models", key="secret")[0] == 200


def test_the_real_qwen4_processor_builds_a_raw_prompt_when_it_is_cached():
    transformers = pytest.importorskip("transformers")
    try:
        processor = transformers.AutoProcessor.from_pretrained(
            cua.DEFAULT_MODEL, local_files_only=True, trust_remote_code=True
        )
    except Exception:
        pytest.skip("Qwen4's processor is not in the local Hugging Face cache")
    server = cua.ChatServer(Client([]), "job-1", processor)
    server.check_raw_tokens()
    prompt, mode, n_images = server.model_input(raw_messages(2))
    assert mode == "raw" and n_images == 2
    assert prompt.chunks[0].tokens[0] == processor.tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
    _, mode, n_images = server.model_input([{"role": "user", "content": [data_url(PNG), {"type": "text", "text": "Where?"}]}])
    assert mode == "chat" and n_images == 1


def _raw_post(url, head):
    """The status line of the answer to a hand-written POST head (no body sent)."""
    host, port = url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=10) as conn:
        conn.sendall(head.encode())
        return conn.makefile("rb").readline().decode()


def test_http_body_length_is_checked_before_reading(http):
    url = http([], max_body_bytes=100)

    big = {"messages": raw_messages(), "pad": "x" * 200}
    assert call(url, "/v1/chat/completions", big)[0] == 413
    for length in ("-1", "ten", None):
        header = "" if length is None else f"Content-Length: {length}\r\n"
        line = _raw_post(url, f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{header}\r\n")
        assert " 411 " in line


def test_http_a_stalled_body_times_out(http):
    url = http([], timeout=0.2)

    line = _raw_post(url, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 50\r\n\r\n{")
    assert " 408 " in line

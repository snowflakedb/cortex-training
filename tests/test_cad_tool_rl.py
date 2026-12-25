"""The CAD tool RL recipe's multi-turn loop against a fake client: turns, images, merging, caps and placeholders."""

import pytest

from recipes.cad_tool_rl import loop
from recipes.cad_tool_rl.render import RenderError
from recipes.cad_tool_rl.trajectory import ROWS_MERGED, ROWS_NEW_FALLBACK, Turn, trajectory_to_rows

VSTART, IMG, VEND = 10, 11, 12
TOKENS_PER_IMAGE = 3
ROLE = {"system": 1, "user": 2, "assistant": 3, "tool": 4}


def _text_tokens(text):
    return [100 + (ord(ch) % 50) for ch in text]


class _Builder:
    """Tokenizes a conversation the way a chat renderer would, expanding each image to a placeholder run."""

    placeholder_token_id = IMG

    def build(self, messages):
        tokens = []
        for message in messages:
            tokens.append(ROLE[message["role"]])
            content = message["content"]
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            for part in parts:
                if part["type"] == "image":
                    tokens += [VSTART] + [IMG] * TOKENS_PER_IMAGE + [VEND]
                else:
                    tokens += _text_tokens(part["text"])
            tokens.append(0)
        tokens.append(ROLE["assistant"])
        images = sum(1 for m in messages for p in loop._parts(m) if p["type"] == "image")
        turn = sum(1 for m in messages if m["role"] == "assistant")
        return {"tokens": tokens, "images": images, "turn": turn}

    def decode(self, tokens):
        raise AssertionError("the fake client returns text")


class _Client:
    """Returns the builder's tokens as prompt_token_ids and a scripted reply per turn (``replies[turn]``)."""

    def __init__(self, replies, *, corrupt_placeholders=False):
        self.replies = list(replies)
        self.requests = []
        self.corrupt_placeholders = corrupt_placeholders

    def generate(self, job_id, *, prompts, sampling_params):
        self.requests.append(prompts)
        return f"req-{len(self.requests)}"

    def poll_request(self, job_id, request_id):
        prompts = self.requests[int(request_id.split("-")[1]) - 1]
        results = []
        for prompt in prompts:
            text = self.replies[prompt["turn"]]
            ids = list(prompt["tokens"])
            if self.corrupt_placeholders and IMG in ids:
                ids = [VSTART if token == IMG else token for token in ids]
            # The chat template closes the assistant turn the way the builder renders it next time.
            results.append({"prompt_token_ids": ids, "token_ids": _text_tokens(text) + [0], "text": text})
        return {"results": results}


def _renderer(program):
    if not program.isdigit():
        raise RenderError(f"bad program {program!r}")
    count = int(program)
    return [f"png-{program}-{index}".encode() for index in range(count)]


def _episode(images=1):
    target = [f"target-{index}".encode() for index in range(images)]
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "go"}] + [{"type": "image", "data": t} for t in target]},
    ]
    return loop.Episode(problem={"target": target}, messages=messages, image_turns=[0] * images)


def _run(replies, *, episodes=None, max_turns=5, **kwargs):
    client = _Client(replies, corrupt_placeholders=kwargs.pop("corrupt", False))
    episodes = episodes or [_episode()]
    loop.run_episodes(
        client, "job", episodes, _Builder(), {"max_tokens": 8}, max_turns=max_turns, renderer=_renderer, **kwargs
    )
    return client, episodes


# Turns merge when the sampled prompt extends the previous row: make the builder's assistant rendering match
# what was sampled (text tokens plus the end-of-message token 0) by having the next turn render the same text.


def test_one_turn_one_row():
    _, (episode,) = _run(["done"], max_turns=1)
    metrics = {}
    rows = trajectory_to_rows(episode.turns, metrics=metrics)
    assert len(episode.turns) == 1 and len(rows) == 1
    assert rows[0].images == [b"target-0"]
    assert sum(rows[0].loss_mask) == len(episode.turns[0].action)
    assert metrics == {ROWS_MERGED: 0, ROWS_NEW_FALLBACK: 0}


def _assistant_prefix_turns(turns):
    """Whether each next observation begins with the previous observation plus action (the template is exact)."""
    return all(
        b.observation[: len(a.observation) + len(a.action)] == a.observation + a.action for a, b in zip(turns, turns[1:])
    )


@pytest.mark.parametrize("per_reply", [0, 1, 2])
def test_five_turns_merge_fully_with_images_per_reply(per_reply):
    replies = [f"<program>{per_reply}</program>"] * 4 + ["done"]
    client, (episode,) = _run(replies)
    assert len(episode.turns) == 5
    # 1 target image plus per_reply images from each of 4 tool replies; 2 per reply is 8 tool images, and the
    # last turn's context holds 9.
    assert len(episode.turns[-1].images) == 1 + 4 * per_reply
    assert _assistant_prefix_turns(episode.turns)
    metrics = {}
    rows = trajectory_to_rows(episode.turns, metrics=metrics)
    assert len(rows) == 1
    assert metrics == {ROWS_MERGED: 1, ROWS_NEW_FALLBACK: 0}
    row = rows[0]
    assert row.images == list(episode.turns[-1].images)
    assert len(row.tokens) == len(row.loss_mask)
    assert sum(row.loss_mask) == sum(len(turn.action) for turn in episode.turns)
    loop.check_placeholders(row.tokens, row.images, IMG)


def test_ten_images_over_five_turns():
    # No target image; each of 5 tool replies returns 2 images: 10 images over 5 turns (the 5th reply's images
    # reach no sampled prompt, so a 6th turn reads them).
    replies = ["<program>2</program>"] * 5 + ["done"]
    _, (episode,) = _run(replies, episodes=[_episode(images=0)], max_turns=6)
    assert len(episode.turns) == 6
    assert len(episode.turns[-1].images) == 10
    rows = trajectory_to_rows(episode.turns)
    assert len(rows) == 1 and len(rows[0].images) == 10


def test_a_break_takes_the_fallback_once():
    turns = [
        Turn(observation=[1, 2], action=[3], images=()),
        Turn(observation=[1, 2, 3, 4], action=[5], images=()),
        # The template re-rendered the history differently: not a prefix.
        Turn(observation=[1, 9, 3, 4, 5, 6], action=[7], images=()),
        Turn(observation=[1, 9, 3, 4, 5, 6, 7, 8], action=[9], images=()),
    ]
    metrics = {}
    rows = trajectory_to_rows(turns, metrics=metrics)
    assert metrics == {ROWS_MERGED: 2, ROWS_NEW_FALLBACK: 1}
    assert [row.tokens for row in rows] == [[1, 2, 3, 4, 5], [1, 9, 3, 4, 5, 6, 7, 8, 9]]
    assert [row.loss_mask for row in rows] == [[0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1, 0, 1]]


def test_images_that_differ_break_the_merge_even_when_tokens_line_up():
    turns = [
        Turn(observation=[1, IMG], action=[3], images=(b"a",)),
        Turn(observation=[1, IMG, 3, IMG], action=[5], images=(b"b", b"c")),
    ]
    metrics = {}
    rows = trajectory_to_rows([dict(observation=t.observation, action=t.action, images=t.images) for t in turns], metrics=metrics)
    assert metrics == {ROWS_MERGED: 0, ROWS_NEW_FALLBACK: 1} and len(rows) == 2
    assert rows[1].images == [b"b", b"c"]


def test_dropping_old_images_takes_the_logged_fallback(caplog):
    replies = ["<program>1</program>"] * 4 + ["done"]
    _, (episode,) = _run(replies, drop_images_older_than=2)
    # The target (the task specification) never leaves; turn T keeps the renders drawn at turns T-2 and T-1.
    assert [len(turn.images) for turn in episode.turns] == [1, 2, 3, 3, 3]
    assert all(turn.images[0] == b"target-0" for turn in episode.turns)
    assert episode.turns[4].images == (b"target-0", b"png-1-0", b"png-1-0")
    assert episode.messages[3]["content"][1] == {"type": "text", "text": "[image dropped]"}
    metrics = {}
    with caplog.at_level("INFO", logger="recipes.cad_tool_rl.trajectory"):
        rows = trajectory_to_rows(episode.turns, drop_images_older_than=2, metrics=metrics)
    # Turns 0-2 merge; turns 3 and 4 each drop a render and start a new row.
    assert metrics == {ROWS_MERGED: 1, ROWS_NEW_FALLBACK: 2}
    assert "old images dropped" in caplog.text
    for row in rows:
        # Never a corrupted row: every row's placeholders number its images.
        loop.check_placeholders(row.tokens, row.images, IMG)
        assert len(row.tokens) == len(row.loss_mask)


def test_a_config_whose_target_overruns_the_prompt_cap_raises_before_any_request():
    client = _Client(["done"])
    with pytest.raises(loop.TooManyImagesPerPrompt, match="max_images_per_prompt"):
        loop.run_episodes(
            client, "job", [_episode(images=5)], _Builder(), {}, max_turns=2, renderer=_renderer, max_images_per_prompt=4
        )
    assert client.requests == []


def test_renders_past_the_prompt_cap_are_withheld_and_the_run_goes_on():
    replies = ["<program>3</program>"] * 4 + ["done"]
    client = _Client(replies)
    episode = _episode()
    loop.run_episodes(client, "job", [episode], _Builder(), {}, max_turns=5, renderer=_renderer, max_images_per_prompt=4)
    # Turn 0 (1 image) and turn 1 (4 images) carry renders; the next renders would make 7, so the policy is told.
    assert [len(turn.images) for turn in episode.turns] == [1, 4, 4, 4, 4]
    assert len(client.requests) == 5
    withheld = episode.messages[5]["content"]
    assert len(withheld) == 1 and withheld[0]["text"].startswith("render error:") and "cap per prompt" in withheld[0]["text"]
    # The scorer still sees the last (withheld) render.
    assert len(episode.last_images) == 3


def test_withholding_counts_the_images_drop_images_older_than_will_free():
    replies = ["<program>2</program>"] * 4 + ["done"]
    _, (episode,) = _run(replies, max_images_per_prompt=5, drop_images_older_than=2)
    # Turn T holds the target plus the renders of turns T-2 and T-1: 1, 3, 5, then 5 again as the oldest drops
    # (7 if the drop were not counted, which would withhold the render).
    assert [len(turn.images) for turn in episode.turns] == [1, 3, 5, 5, 5]


def test_a_program_drawing_more_views_than_the_config_is_clamped():
    _, (episode,) = _run(["<program>16</program>", "done"], max_turns=2, max_views=2)
    assert episode.turns[1].images == (b"target-0", b"png-16-0", b"png-16-1")
    assert "only the first 2 are shown" in episode.messages[3]["content"][0]["text"]


def test_a_turn_over_the_request_cap_is_split_into_requests():
    # 16 episodes, 1 target view each, then 16-view programs clamped to 4: turn 1 holds 16 * 5 = 80 images.
    replies = ["<program>16</program>"] + ["done"]
    client, episodes = _run(
        replies, episodes=[_episode() for _ in range(16)], max_turns=2, max_views=4, max_images_per_request=32
    )
    per_request = [sum(prompt["images"] for prompt in prompts) for prompts in client.requests]
    assert per_request == [16, 30, 30, 20] and all(count <= 32 for count in per_request)
    # Every episode got its own result, in order.
    assert all(len(episode.turns) == 2 for episode in episodes)
    assert [len(episode.turns[1].images) for episode in episodes] == [5] * 16


def test_config_caps_bound_the_worst_prompt():
    kwargs = dict(max_turns=5, max_views=2, drop_images_older_than=None)
    assert loop.worst_case_prompt_images(1, **kwargs) == 1 + 2 * 4
    assert loop.worst_case_prompt_images(1, **{**kwargs, "drop_images_older_than": 1}) == 1 + 2
    loop.check_config_caps([1, 1], max_images_per_prompt=9, max_images_per_request=9, **kwargs)
    with pytest.raises(loop.TooManyImagesPerPrompt, match="max_images_per_prompt=8"):
        loop.check_config_caps([1], max_images_per_prompt=8, **kwargs)
    with pytest.raises(loop.TooManyImagesPerRequest, match="max_images_per_request=8"):
        loop.check_config_caps([1], max_images_per_prompt=64, max_images_per_request=8, **kwargs)


def test_one_prompt_over_the_request_cap_raises_before_any_request():
    client = _Client(["done"])
    with pytest.raises(loop.TooManyImagesPerRequest, match="max_images_per_request"):
        loop.run_episodes(
            client,
            "job",
            [_episode(images=1), _episode(images=3)],
            _Builder(),
            {},
            max_turns=1,
            renderer=_renderer,
            max_images_per_request=2,
        )
    assert client.requests == []


def test_caps_are_named_errors():
    assert issubclass(loop.TooManyImagesPerPrompt, loop.ImageCapExceeded)
    assert issubclass(loop.TooManyImagesPerRequest, loop.ImageCapExceeded)
    loop.check_image_caps([64, 64, 64, 64])
    with pytest.raises(loop.TooManyImagesPerPrompt) as prompt_error:
        loop.check_image_caps([65])
    assert "max_images_per_prompt" in str(prompt_error.value)
    with pytest.raises(loop.TooManyImagesPerRequest) as request_error:
        loop.check_image_caps([64] * 5)
    assert "max_images_per_request" in str(request_error.value)


def test_placeholder_mismatch_raises():
    with pytest.raises(loop.PlaceholderMismatch):
        _run(["done"], max_turns=1, corrupt=True)
    with pytest.raises(loop.PlaceholderMismatch):
        loop.check_placeholders([IMG, IMG, 0, IMG], [b"one"], IMG)
    loop.check_placeholders([IMG, IMG, 0, IMG], [b"one", b"two"], IMG)


def test_render_error_goes_back_as_text():
    _, (episode,) = _run(["<program>nope</program>", "done"], max_turns=2)
    assert episode.turns[1].images == (b"target-0",)
    assert episode.messages[3]["content"][0]["text"].startswith("render error:")


def test_row_with_many_images_uses_row_media():
    pytest.importorskip("torch")
    from recipes.utils import RowMedia

    row = trajectory_to_rows([Turn(observation=[1, IMG, 0, IMG, 0, IMG], action=[5, 6], images=(b"a", b"b", b"c"))])[0]
    sequence, media = loop.row_sequence(row, 0.5, IMG)
    assert isinstance(media, RowMedia) and media.items == (b"a", b"b", b"c")
    assert sequence.loss_mask == [0.0] * 5 + [1.0, 1.0, 0.0]
    assert loop.row_sequence(trajectory_to_rows([Turn(observation=[1], action=[2])])[0], 0.0, IMG)[1] is None


def test_renderer_is_deterministic_and_scores():
    pytest.importorskip("PIL")
    from recipes.cad_tool_rl import render

    program = "box 1 1 10 10\n---\ncircle 30 30 5\nline 0 0 63 63"
    first = render.render(program)
    assert len(first) == 2 and first == render.render(program)
    assert all(image.startswith(b"\x89PNG") for image in first)
    assert render.render("") == []
    assert render.score(first, first) == 1.0
    assert render.score(render.render("box 40 40 5 5"), first) == 0.0
    with pytest.raises(render.RenderError):
        render.render("sphere 1 2 3")


def test_example_actions_call_the_tool_with_valid_programs():
    from recipes.cad_tool_rl import env, render

    programs = [loop.extract_program(env.example_action(i)) for i in range(6)]
    assert all(program is not None for program in programs)
    assert len(set(programs)) == 6
    for program in programs:
        assert render.parse(program)


class _ToyTokenizer:
    """One token per character (ord), so encode/decode round-trip exactly."""

    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


class _ToyProcessor:
    """A Qwen-like chat template with an image marker."""

    image_token = "\x01"
    image_token_id = 1
    tokenizer = _ToyTokenizer()

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking):
        out = ""
        for message in messages:
            content = message["content"]
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            body = "".join("<v>\x01</v>" if p["type"] == "image" else p["text"] for p in parts)
            out += f"<s>{message['role']}\n{body}<e>\n"
        return out + ("<s>assistant\n" if add_generation_prompt else "")


class _ThinkingToyProcessor(_ToyProcessor):
    """Like Qwen3's template without thinking: the generation prompt opens an empty think block, which the last
    assistant message keeps and earlier ones drop, so a fresh rendering of the history is no longer a prefix."""

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking):
        out = ""
        for index, message in enumerate(messages):
            content = message["content"]
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            body = "".join("<v>\x01</v>" if p["type"] == "image" else p["text"] for p in parts)
            if message["role"] == "assistant" and index == len(messages) - 1:
                body = "<t></t>" + body
            out += f"<s>{message['role']}\n{body}<e>\n"
        return out + ("<s>assistant\n<t></t>" if add_generation_prompt else "")


@pytest.mark.parametrize("processor", [_ToyProcessor, _ThinkingToyProcessor])
def test_processor_builder_extends_the_prompt_so_turns_merge(processor):
    pytest.importorskip("torch")
    from cortex_training.model_input import ImageChunk

    from recipes.cad_tool_rl.train import ProcessorPromptBuilder

    builder = ProcessorPromptBuilder(processor())

    class _ExpandingClient(_Client):
        def poll_request(self, job_id, request_id):
            prompts = self.requests[int(request_id.split("-")[1]) - 1]
            text = self.replies.pop(0)
            results = []
            for prompt in prompts:
                ids = []
                for chunk in prompt.chunks:
                    ids += [1, 1] if isinstance(chunk, ImageChunk) else list(chunk.tokens)
                action = [ord(ch) for ch in text] + [ord(ch) for ch in "<e>"]
                results.append({"prompt_token_ids": ids, "token_ids": action, "text": text})
            return {"results": results}

    client = _ExpandingClient(["<program>1</program>"] * 4 + ["done"])
    episode = _episode()
    loop.run_episodes(client, "job", [episode], builder, {}, max_turns=5, renderer=_renderer)
    metrics = {}
    rows = trajectory_to_rows(episode.turns, metrics=metrics)
    assert metrics == {ROWS_MERGED: 1, ROWS_NEW_FALLBACK: 0}
    assert len(rows) == 1 and len(rows[0].images) == 5
    loop.check_placeholders(rows[0].tokens, rows[0].images, 1)


class _TrainClient:
    """A fake client for train.main: the sampler expands each image to 2 placeholder tokens and replies with env actions."""

    def __init__(self):
        from cortex_training.model_input import ImageChunk

        self._image = ImageChunk
        self.calls = []
        self.pending = {}
        self.replies = 0

    def _queue(self, kind, result):
        request_id = f"r{len(self.pending)}"
        self.pending[request_id] = result
        self.calls.append(kind)
        return request_id

    def generate(self, job_id, *, prompts, sampling_params):
        from recipes.cad_tool_rl import env

        results = []
        for prompt in prompts:
            ids = []
            for chunk in prompt.chunks:
                ids += [1, 1] if isinstance(chunk, self._image) else list(chunk.tokens)
            text = env.example_action(self.replies)
            self.replies += 1
            action = [ord(c) for c in text + "<e>"]
            result = {"prompt_token_ids": ids, "token_ids": action, "text": text}
            if sampling_params.get("logprobs") == 0:
                result["logprobs"] = [-0.25] * len(action)
            results.append(result)
        return self._queue("generate", {"results": results})

    def poll_request(self, job_id, request_id):
        return self.pending.pop(request_id)

    def forward_backward(self, job_id, payload, **kwargs):
        from cortex_training import wire

        self.payload = wire.loads(payload)
        return self._queue("forward_backward", {"avg_loss": 0.0, "metrics": {}})

    def step(self, job_id, learning_rate=None, **kwargs):
        return self._queue("step", {"metrics": {}})

    def weight_sync(self, job_id, **kwargs):
        return self._queue("weight_sync", {})

    def save(self, job_id, checkpoint_type=None):
        return self._queue("save", {"checkpoint_id": "c1", "checkpoint_type": checkpoint_type})

    def __getattr__(self, name):
        raise AttributeError(f"fake client has no {name}")


def _patched_train(monkeypatch, client, logged):
    pytest.importorskip("torch")
    pytest.importorskip("chz")
    import contextlib
    import types

    from recipes.cad_tool_rl import train

    class _Logger:
        def log_metrics(self, metrics, step):
            logged.append((step, dict(metrics)))

    @contextlib.contextmanager
    def running_job(client, body, job_id=None):
        yield "job"

    @contextlib.contextmanager
    def setup_logging(config, client=None, job_id=None):
        yield _Logger()

    renderer = types.SimpleNamespace(get_stop_sequences=lambda: ["<e>"])
    monkeypatch.setattr(train, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(train, "running_job", running_job)
    monkeypatch.setattr(train, "setup_logging", setup_logging)
    monkeypatch.setattr(train, "build_renderer", lambda *a, **k: (_ToyTokenizer(), renderer, "toy"))
    monkeypatch.setattr(train, "load_processor", lambda name: _ToyProcessor())
    monkeypatch.setattr(train, "job_body", lambda config: {"sub_job_configs": [
        {"job_type": "training", "model_name": config.model,
         "training_config": {"optimizer": {"lr": 1e-5}, "max_seq_len": 65536}},
        {"job_type": "sampling", "model_name": config.model, "inference_config": {}},
    ]})
    return train


def _config(train, tmp_path, **settings):
    base = dict(
        config="unused", renderer="stub", max_steps=1, problems_per_batch=1, group_size=2, max_turns=3,
        remove_constant_reward_groups=False, log_path=str(tmp_path),
    )
    return train.Config(**{**base, **settings})


def test_train_main_runs_multi_turn_steps_against_a_fake_client(monkeypatch, tmp_path):
    client, logged = _TrainClient(), []
    train = _patched_train(monkeypatch, client, logged)
    builds = []
    original_build = train.ProcessorPromptBuilder.build
    monkeypatch.setattr(
        train.ProcessorPromptBuilder, "build", lambda self, messages: builds.append(1) or original_build(self, messages)
    )
    train.main(_config(train, tmp_path))
    # Each episode's first prompt is rendered; later turns extend it.
    assert len(builds) == 2
    (step, metrics), = logged
    # 2 episodes, 3 turns each, every turn extends the last prompt: 2 merged rows and no fallback.
    assert metrics["cad/rows_merged"] == 2 and metrics["cad/rows_new_fallback"] == 0
    assert client.calls.count("generate") == 3 and "forward_backward" in client.calls
    context = client.payload["context"]
    trained = context["loss_mask"] > 0
    # The sampler's logprobs sit exactly at the trained positions; every image travels as server bytes.
    assert bool((context["old_log_probs_shifted"][trained] == -0.25).all())
    assert bool((context["old_log_probs_shifted"][~trained] == 0).all())
    kwargs = client.payload["kwargs"]
    assert len(kwargs["image_bytes"]) == kwargs["image_row_ids"].numel() > 0


def test_train_main_drops_old_images_and_takes_the_fallback(monkeypatch, tmp_path):
    client, logged = _TrainClient(), []
    train = _patched_train(monkeypatch, client, logged)
    train.main(_config(train, tmp_path, max_turns=4, drop_images_older_than=1))
    (step, metrics), = logged
    # The target views stay; turns 2 and 3 each drop a render (K=1 keeps the latest) and start a new row.
    assert metrics["cad/rows_new_fallback"] == 2 * 2
    assert "forward_backward" in client.calls


def test_train_main_refuses_a_prompt_cap_before_sending(monkeypatch, tmp_path):
    client, logged = _TrainClient(), []
    train = _patched_train(monkeypatch, client, logged)
    # Two target views cannot fit a 1-image prompt: a config-level overrun.
    with pytest.raises(loop.TooManyImagesPerPrompt, match="max_images_per_prompt"):
        train.main(_config(train, tmp_path, views=2, max_images_per_prompt=1))
    assert client.calls == []


def test_train_main_refuses_a_config_that_renders_could_push_past_the_prompt_cap(monkeypatch, tmp_path):
    client, logged = _TrainClient(), []
    train = _patched_train(monkeypatch, client, logged)
    # 3 turns of 1 view each can reach 3 images: refused before any request, not mid-run.
    with pytest.raises(loop.TooManyImagesPerPrompt, match="max_images_per_prompt=2"):
        train.main(_config(train, tmp_path, max_images_per_prompt=2))
    assert client.calls == []
    # Dropping renders older than 1 turn bounds a prompt at 2 images: the same cap then trains.
    client = _TrainClient()
    train = _patched_train(monkeypatch, client, logged)
    train.main(_config(train, tmp_path, max_images_per_prompt=2, drop_images_older_than=1))
    assert "forward_backward" in client.calls


def test_train_main_clamps_views_so_the_policy_cannot_overrun_a_cap(monkeypatch, tmp_path):
    client, logged = _TrainClient(), []
    train = _patched_train(monkeypatch, client, logged)
    # env.example_action draws 2 views for some replies; views=1 shows only the first, so 3 images fit.
    train.main(_config(train, tmp_path, max_images_per_prompt=3))
    images = client.payload["kwargs"]["image_bytes"]
    assert "forward_backward" in client.calls and len(images) <= 2 * 3


def test_train_main_refuses_a_request_cap_before_sending(monkeypatch, tmp_path):
    client, logged = _TrainClient(), []
    train = _patched_train(monkeypatch, client, logged)
    with pytest.raises(loop.TooManyImagesPerRequest, match="max_images_per_request"):
        train.main(_config(train, tmp_path, views=2, max_images_per_request=1))
    assert client.calls == []


def test_train_main_splits_a_turn_over_the_request_cap(monkeypatch, tmp_path):
    client, logged = _TrainClient(), []
    train = _patched_train(monkeypatch, client, logged)
    # 4 episodes, at most 3 images per request (a prompt reaches 3): every turn goes out as 2 requests.
    train.main(_config(train, tmp_path, group_size=4, max_images_per_request=3))
    assert client.calls.count("generate") > 3 and "forward_backward" in client.calls


def test_train_main_raises_placeholder_mismatch_before_forward_backward(monkeypatch, tmp_path):
    class _OneTokenShort(_TrainClient):
        def generate(self, job_id, *, prompts, sampling_params):
            request_id = super().generate(job_id, prompts=prompts, sampling_params=sampling_params)
            for result in self.pending[request_id]["results"]:
                ids = result["prompt_token_ids"]
                first = ids.index(1)
                del ids[first:first + 2]
            return request_id

    client, logged = _OneTokenShort(), []
    train = _patched_train(monkeypatch, client, logged)
    with pytest.raises(loop.PlaceholderMismatch):
        train.main(_config(train, tmp_path))
    assert "forward_backward" not in client.calls


def _cached_qwen_vl():
    """A processor-like adapter over a locally cached Qwen-VL tokenizer and chat template, or skip."""
    import glob
    import json
    import os

    pytest.importorskip("transformers")
    pattern = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots/*/")
    snapshots = [path for path in glob.glob(pattern) if os.path.exists(os.path.join(path, "chat_template.json"))]
    if not snapshots:
        pytest.skip("no cached Qwen-VL tokenizer")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshots[0])
    with open(os.path.join(snapshots[0], "chat_template.json")) as handle:
        template = json.load(handle)["chat_template"]

    from recipes.cad_tool_rl.train import TokenizerProcessor

    return TokenizerProcessor(tokenizer, chat_template=template)


@pytest.mark.parametrize("stop_in_action", [True, False])
def test_real_qwen_vl_template_merges_five_turns_with_images(stop_in_action):
    pytest.importorskip("torch")
    from cortex_training.model_input import ImageChunk

    from recipes.cad_tool_rl import env
    from recipes.cad_tool_rl.train import ProcessorPromptBuilder

    processor = _cached_qwen_vl()
    tokenizer = processor.tokenizer
    builder = ProcessorPromptBuilder(processor)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    replies = [env.example_action(i) for i in range(5)]

    class _VllmLikeClient(_Client):
        """Expands each image to 4 placeholder tokens, as vLLM's processor would for a small image."""

        def poll_request(self, job_id, request_id):
            prompts = self.requests[int(request_id.split("-")[1]) - 1]
            text = self.replies.pop(0)
            results = []
            for prompt in prompts:
                ids = []
                for chunk in prompt.chunks:
                    ids += [builder.placeholder_token_id] * 4 if isinstance(chunk, ImageChunk) else list(chunk.tokens)
                action = tokenizer.encode(text, add_special_tokens=False) + ([im_end] if stop_in_action else [])
                results.append({"prompt_token_ids": ids, "token_ids": action, "text": text})
            return {"results": results}

    def renderer(program):
        # One or two views per reply, as example_action draws.
        return [f"png-{index}-{program}".encode() for index in range(program.count("---") + 1)]

    client = _VllmLikeClient(replies)
    episode = _episode()
    loop.run_episodes(client, "job", [episode], builder, {}, max_turns=5, renderer=renderer)
    metrics = {}
    rows = trajectory_to_rows(episode.turns, metrics=metrics)
    assert metrics == {ROWS_MERGED: 1, ROWS_NEW_FALLBACK: 0}
    (row,) = rows
    assert len(row.images) == len(episode.turns[-1].images) > 5
    loop.check_placeholders(row.tokens, row.images, builder.placeholder_token_id)
    # The extended prompt is token for token what the template renders afresh for the last turn's conversation
    # (its messages before the last reply and tool message).
    fresh = []
    for chunk in builder.build(episode.messages[:-2]).chunks:
        fresh += [builder.placeholder_token_id] * 4 if isinstance(chunk, ImageChunk) else list(chunk.tokens)
    assert tuple(fresh) == episode.turns[-1].observation


def test_rows_carry_sampler_logprobs_at_action_positions():
    turns = [
        {"observation": [1, 2], "action": [3, 4], "images": (), "logprobs": [-0.1, -0.2]},
        {"observation": [1, 2, 3, 4, 5], "action": [6], "images": (), "logprobs": [-0.3]},
    ]
    (row,) = trajectory_to_rows(turns)
    assert row.tokens == [1, 2, 3, 4, 5, 6]
    assert row.logprobs == [0.0, 0.0, -0.1, -0.2, 0.0, -0.3]
    # Shifted like the TrainSequence loss mask: position i holds the logprob of token i + 1.
    assert loop.row_logprobs(row) == [0.0, -0.1, -0.2, 0.0, -0.3, 0.0]
    # A turn without logprobs leaves the row without them.
    (row,) = trajectory_to_rows([turns[0], {**turns[1], "logprobs": None}])
    assert row.logprobs is None and loop.row_logprobs(row) is None



def _cad_job_body(**settings):
    pytest.importorskip("torch")
    pytest.importorskip("chz")
    from recipes.cad_tool_rl import train
    from recipes.rl_quickstart import runner

    return runner.job_body(train.Config(config="unused", **settings))


def _cad_sampling(body):
    (sampling,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling"]
    return sampling["inference_config"]


def test_job_body_samples_processed_logprobs_away_from_temperature_one():
    # use_sampler_logprobs is on by default here, so at 1.3 the sampler returns logprobs at that temperature.
    on = _cad_job_body(temperature=1.3)
    assert _cad_sampling(on)["vllm_config"]["extra_engine_kwargs"]["logprobs_mode"] == "processed_logprobs"
    off = _cad_job_body(temperature=1.3, use_sampler_logprobs=False)
    assert "logprobs_mode" not in ((_cad_sampling(off).get("vllm_config") or {}).get("extra_engine_kwargs") or {})
    del _cad_sampling(on)["vllm_config"]["extra_engine_kwargs"]["logprobs_mode"]
    for body in (on, off):
        vllm_config = _cad_sampling(body).get("vllm_config") or {}
        if not vllm_config.get("extra_engine_kwargs"):
            vllm_config.pop("extra_engine_kwargs", None)
        if not vllm_config:
            _cad_sampling(body).pop("vllm_config", None)
    assert on == off


@pytest.mark.parametrize("top_p", [1.0, 0.5])
def test_job_body_at_temperature_one_is_unchanged(top_p):
    # The default temperature is 1.0, where raw logprobs already match the trainer, whatever top_p is.
    assert _cad_job_body(top_p=top_p) == _cad_job_body(top_p=top_p, use_sampler_logprobs=False)


def test_job_body_keeps_processed_and_refuses_raw_logprobs_mode(tmp_path):
    import json

    body = _cad_job_body(use_sampler_logprobs=False)
    path = tmp_path / "job.json"
    for mode in ("processed_logprobs", "raw_logprobs"):
        vllm_config = _cad_sampling(body).setdefault("vllm_config", {})
        vllm_config["extra_engine_kwargs"] = {"logprobs_mode": mode}
        path.write_text(json.dumps(body), encoding="utf-8")
        if mode == "processed_logprobs":
            assert _cad_job_body(job_config=str(path), temperature=1.3) == body
        else:
            with pytest.raises(ValueError, match="logprobs_mode='raw_logprobs'"):
                _cad_job_body(job_config=str(path), temperature=1.3)
            assert _cad_job_body(job_config=str(path)) == body


def test_job_body_refuses_top_p_below_one_away_from_temperature_one():
    with pytest.raises(ValueError, match="top_p=0.5 with use_sampler_logprobs=True at temperature=1.3"):
        _cad_job_body(temperature=1.3, top_p=0.5)
    _cad_job_body(temperature=1.3, top_p=0.5, use_sampler_logprobs=False)


@pytest.mark.parametrize(("temperature", "warns"), [(1.3, True), (1.0, False)])
def test_train_main_warns_that_an_attached_job_keeps_its_logprobs_mode(monkeypatch, tmp_path, caplog, temperature, warns):
    import logging

    train = _patched_train(monkeypatch, _TrainClient(), [])

    class _Stop(Exception):
        pass

    def make_client(*args, **kwargs):
        raise _Stop

    # The warning comes before the client is made; stop there rather than fake an attached job.
    monkeypatch.setattr(train, "make_client", make_client)
    with caplog.at_level(logging.WARNING), pytest.raises(_Stop):
        train.main(_config(train, tmp_path, job_id="job-existing", temperature=temperature))
    warned = [rec for rec in caplog.records if "keeps the logprobs_mode it was created with" in rec.message]
    assert len(warned) == (1 if warns else 0)

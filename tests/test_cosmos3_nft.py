"""The Cosmos3-Nano DiffusionNFT text-to-video recipe (recipes/rl_quickstart/cosmos3_nft).

The loop runs against a fake client that records every call; the forward-backward frame is decoded with
``wire.loads`` and checked key by key.
"""

from __future__ import annotations

import copy
import importlib
import json

import pytest
import torch

from cortex_training import wire

chz = pytest.importorskip("chz")
pytest.importorskip("tinker_cookbook")

nft = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.nft")
t2v = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.train_t2v")
utils = importlib.import_module("recipes.utils")

GEN_TARGETS = [
    "q_proj_moe_gen",
    "k_proj_moe_gen",
    "v_proj_moe_gen",
    "o_proj_moe_gen",
    "mlp_moe_gen.gate_proj",
    "mlp_moe_gen.up_proj",
    "mlp_moe_gen.down_proj",
]


class FakeTokenizer:
    """One id per character (``ord``), pad id 0."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return [ord(char) for char in text]


def framed(caption: str) -> list[int]:
    return [ord(char) for char in f"<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n"]


def mp4(index: int, size: int) -> torch.Tensor:
    data = b"\x00\x00\x00\x18ftypisom" + bytes([index % 256]) * size
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.bodies: list[dict] = []
        self.frames: list[dict] = []
        self.generates: list[dict] = []
        self._results: dict[str, dict] = {}
        self._n = 0

    def _request(self, result: dict) -> str:
        self._n += 1
        request_id = f"r{self._n}"
        self._results[request_id] = result
        return request_id

    def create_job_from_body(self, body):
        self.bodies.append(body)
        self.calls.append(("create",))
        return {"job_id": "j1"}

    def wait_for_job(self, job_id):
        self.calls.append(("wait", job_id))

    def cancel_job(self, job_id):
        self.calls.append(("cancel", job_id))

    def generate(self, job_id, prompts, sampling_params=None, sub_job_id=None, **kwargs):
        assert not kwargs
        self.calls.append(("generate", job_id, sub_job_id))
        self.generates.append({"prompts": list(prompts), "sampling_params": sampling_params})
        results = [
            {"text": "", "token_ids": [], "finish_reason": "stop",
             "media": [{"type": "video", "format": "mp4", "data": mp4(index, 100 + 10 * (index % 4))}],
             "settings": params}
            for index, params in enumerate(sampling_params)
        ]
        return self._request({"results": results})

    def poll_request(self, job_id, request_id):
        return self._results[request_id]

    def forward_backward(self, job_id, payload):
        self.calls.append(("forward_backward", job_id))
        self.frames.append(wire.loads(payload))
        return self._request(dict(self.fwd_bwd_result))

    fwd_bwd_result = {"avg_loss": 0.5, "metrics": {"nft/policy_loss": 0.25}}

    def step(self, job_id, learning_rate=None):
        self.calls.append(("step", job_id, learning_rate))
        return self._request({"metrics": {}})

    def weight_sync(self, job_id, source_sub_job_id, target_sub_job_ids, *, weight_format=None, bucket_size=None):
        self.calls.append(("weight_sync", source_sub_job_id, tuple(target_sub_job_ids), weight_format))
        return self._request({})

    def save(self, job_id, checkpoint_type):
        self.calls.append(("save", checkpoint_type))
        return self._request({"stage_path": None})


@pytest.fixture
def prompts_file(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"prompt": text}) + "\n" for text in ("waves at dusk", "a red kite", "rain")))
    return str(path)


def run(monkeypatch, tmp_path, prompts_file, *, tokenizer=None, client=None, **settings):
    client = client or FakeClient()
    monkeypatch.setattr(utils, "make_client", lambda config, connection=None, **kw: client)
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: tokenizer or FakeTokenizer())
    config = t2v.Config(prompts_file=prompts_file, log_path=str(tmp_path / "logs"), **settings)
    t2v.main(config)
    return client


def sub_job(body: dict, job_type: str) -> dict:
    (found,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == job_type]
    return found


# ─── The job ─────────────────────────────────────────────────────────────────


def test_the_training_sub_job_is_the_generator_lora_file_but_its_optimizer_and_clipping(prompts_file):
    body = nft.job_body(t2v.Config(prompts_file=prompts_file))
    catalog = utils.make_config("nvidia/Cosmos3-Nano", "standard", lora=True, rl=True, variant="generator")
    # The catalog's h200-training-generator-lora.json, as is.
    generator = utils.make_config("nvidia/Cosmos3-Nano", "standard", lora=True, variant="generator")

    def without(training, *keys):
        return {key: value for key, value in training.items() if key not in keys}

    training = sub_job(body, "training")["training_config"]
    expected = sub_job(generator, "training")["training_config"]
    assert without(training, "optimizer", "gradient_clipping") == without(expected, "optimizer", "gradient_clipping")
    assert sub_job(body, "training") == {**sub_job(generator, "training"), "training_config": training}
    # The sampling sub-job is the catalog's generator sampling file with the guardrail models off.
    expected_sampling = copy.deepcopy(sub_job(catalog, "sampling"))
    expected_sampling["inference_config"]["vllm_config"]["guardrails"] = False
    assert sub_job(body, "sampling") == expected_sampling
    assert body["hardware"] == generator["hardware"]


def test_the_job_trains_the_generation_tower_and_samples_with_vllm_omni(prompts_file):
    body = nft.job_body(t2v.Config(prompts_file=prompts_file))
    training = sub_job(body, "training")["training_config"]
    sampling = sub_job(body, "sampling")["inference_config"]

    assert sub_job(body, "training")["model_name"] == sub_job(body, "sampling")["model_name"] == "nvidia/Cosmos3-Nano"
    assert training["model_provider"] == "cosmos3_generator"
    assert training["activation_checkpointing"] is False
    assert "fused_lm_head_token_chunk_size" not in training
    assert training["gradient_clipping"] == 0.0
    assert training["optimizer"] == {
        "name": "AdamW", "lr": 3e-05, "betas": [0.9, 0.999], "eps": 1e-08, "weight_decay": 0.0
    }
    for peft in (training["peft_config"], sampling["peft_config"]):
        assert peft["r"] == 32 and peft["lora_alpha"] == 64 and peft["lora_dropout"] == 0.0
        assert peft["target_modules"] == GEN_TARGETS
    assert utils.same_adapter(training["peft_config"], sampling["peft_config"])
    assert sampling["vllm_config"]["engine"] == "vllm_omni"
    # Two GPUs, one engine each: no parallel setting.
    assert sampling["n_gpus"] == 2


# The vllm_config fields a vLLM-Omni sampler takes; the server refuses any other engine field set on one.
VLLM_OMNI_FIELDS = {"engine", "generation_limits", "guardrails", "extra_engine_kwargs", "extra_env", "max_num_seqs"}


@pytest.mark.parametrize("max_seq_len", [None, 32768])
def test_the_sampling_sub_job_sets_no_text_engine_field(prompts_file, max_seq_len):
    body = nft.job_body(t2v.Config(prompts_file=prompts_file, max_seq_len=max_seq_len))
    sampling = sub_job(body, "sampling")["inference_config"]
    assert set(sampling) == {"n_gpus", "vllm_config", "peft_config"}
    assert set(sampling["vllm_config"]) <= VLLM_OMNI_FIELDS
    # max_seq_len= sets the training window only.
    training = sub_job(body, "training")["training_config"]
    assert training["max_seq_len"] == (max_seq_len or 45056)


def test_the_sampling_sub_job_is_the_shape_the_vllm_omni_sampler_takes(prompts_file):
    """No text-engine LoRA argument, guardrails off as the served vLLM-Omni jobs set them, and the adapter as
    peft_config, which the service turns into the policy-sync worker extension for the per-step LoRA sync."""
    sampling = sub_job(nft.job_body(t2v.Config(prompts_file=prompts_file)), "sampling")["inference_config"]
    vllm_config = sampling["vllm_config"]
    assert vllm_config["engine"] == "vllm_omni"
    assert vllm_config["guardrails"] is False
    engine_args = {**vllm_config, **(vllm_config.get("extra_engine_kwargs") or {})}
    for key in ("enable_lora", "max_lora_rank", "max_loras", "max_cpu_loras", "lora_modules", "worker_extension_cls"):
        assert key not in engine_args, key
    assert sampling["peft_config"]["target_modules"] == GEN_TARGETS


def test_the_catalog_files_and_other_recipes_are_unchanged(prompts_file):
    # The recipe's settings are an override: the catalog's Cosmos3-Nano LoRA job still trains the reasoner.
    plain = utils.make_config("nvidia/Cosmos3-Nano", "standard", lora=True, rl=True)
    assert sub_job(plain, "training")["training_config"]["model_provider"] == "huggingface"
    assert "engine" not in sub_job(plain, "sampling")["inference_config"]["vllm_config"]


def test_command_line_settings_override_the_recipe(prompts_file):
    body = nft.job_body(t2v.Config(prompts_file=prompts_file, lr=1e-5, train_batch_size=16))
    training = sub_job(body, "training")["training_config"]
    assert training["optimizer"]["lr"] == 1e-5 and training["train_batch_size"] == 16


def test_full_parameter_runs_are_refused(prompts_file):
    with pytest.raises(ValueError, match="lora=false"):
        nft.job_body(t2v.Config(prompts_file=prompts_file, lora=False))


def test_the_group_size_defaults_to_nvidias_four(prompts_file):
    assert t2v.Config(prompts_file=prompts_file).group_size == 4


# ─── The loop ────────────────────────────────────────────────────────────────


def test_each_step_generates_trains_steps_and_syncs_in_order(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=2)

    ops = [call[0] for call in client.calls]
    assert ops == [
        "create", "wait",
        "generate", "forward_backward", "step", "weight_sync",
        "generate", "forward_backward", "step", "weight_sync",
        "save", "cancel",
    ]
    assert [call for call in client.calls if call[0] == "generate"][0] == ("generate", "j1", "j1:sampling:0")
    for call in client.calls:
        if call[0] == "step":
            assert call == ("step", "j1", 3e-05)
        if call[0] == "weight_sync":
            assert call == ("weight_sync", "j1:training:0", ("j1:sampling:0",), "lora")


def test_the_client_comes_from_recipes_utils_make_client(monkeypatch, tmp_path, prompts_file):
    # The one seam: train() looks up recipes.utils.make_client when the run starts.
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1)
    assert [call[0] for call in client.calls][:3] == ["create", "wait", "generate"]
    assert not hasattr(t2v, "client_factory") and not hasattr(t2v, "make_client")


def test_rollouts_send_the_video_keys_only_with_a_seed_per_copy(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=2)

    seeds = []
    for request in client.generates:
        assert len(request["prompts"]) == 8
        # group_size copies of each caption, the caption as plain text.
        assert request["prompts"][0::4] == request["prompts"][3::4]
        assert all(prompt in ("waves at dusk", "a red kite", "rain") for prompt in request["prompts"])
        for params in request["sampling_params"]:
            assert list(params) == list(nft.VIDEO_KEYS)
            assert params["output_modality"] == "video"
            assert params["size"] == "832x480"
            assert params["num_frames"] == 61 and params["fps"] == 16.0
            assert params["num_inference_steps"] == 20 and params["guidance_scale"] == 3.0
            assert params["flow_shift"] == 5.0
            seeds.append(params["seed"])
    assert len(set(seeds)) == len(seeds) == 16


def test_the_forward_backward_frame_is_the_nft_batch(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1)
    (frame,) = client.frames
    (request,) = client.generates
    kwargs = frame["kwargs"]

    assert set(kwargs) == {
        "input_ids", "attention_mask", "target_video_bytes", "target_video_row",
        "num_cond_frames", "is_image", "fps", "advantages",
    }
    assert set(kwargs) - {"target_video_bytes", "target_video_row"} == set(nft.BATCH_KEYS)
    for leaf in ("video_bytes", "image_bytes", "mm_token_type_ids", "labels"):
        assert leaf not in kwargs
    rows = [framed(prompt) for prompt in request["prompts"]]
    width = max(map(len, rows))
    assert kwargs["input_ids"].shape == kwargs["attention_mask"].shape == (8, width)
    for index, row in enumerate(rows):
        assert kwargs["input_ids"][index, : len(row)].tolist() == row
        assert kwargs["input_ids"][index, len(row) :].tolist() == [0] * (width - len(row))
        assert kwargs["attention_mask"][index].tolist() == [1] * len(row) + [0] * (width - len(row))
    files = kwargs["target_video_bytes"]
    assert len(files) == 8
    for index, data in enumerate(files):
        assert data.dtype == torch.uint8 and data.dim() == 1
        assert data.numpy().tobytes() == mp4(index, 100 + 10 * (index % 4)).numpy().tobytes()
    assert kwargs["target_video_row"].tolist() == list(range(8))
    assert kwargs["num_cond_frames"].tolist() == [0] * 8
    assert kwargs["is_image"].tolist() == [False] * 8
    assert kwargs["advantages"].dtype == torch.float32 and kwargs["advantages"].shape == (8,)

    processing = frame["processing"]
    assert processing["loss_fn"] == "diffusion_nft"
    assert processing["config"] == {
        "beta": 1.0, "kl_beta": 1.0, "policy_loss_scale": 5.0, "advantage_high": 5.0, "advantage_low": -5.0,
        "r_map": "linear", "r_tau": 0.5, "uniform_timestep": False, "resolution": "480", "refresh_old": True,
        "old_refresh_every": 10,
    }


@pytest.mark.parametrize(("fps", "sent"), [(16.0, 16.0), (24.0, 24.0), (60.0, 30.0)])
def test_a_video_run_sends_each_row_the_rollouts_fps_at_most_30(monkeypatch, tmp_path, prompts_file, fps, sent):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, fps=fps)
    (frame,) = client.frames
    (request,) = client.generates
    # The rollouts are asked for at the run's fps; the batch carries it as the SFT recipe carries a clip's rate.
    assert {params["fps"] for params in request["sampling_params"]} == {fps}
    leaf = frame["kwargs"]["fps"]
    assert leaf.dtype == torch.float32 and leaf.tolist() == [sent] * 8


def test_a_video_batch_needs_the_rollouts_fps_and_an_image_batch_takes_none():
    files, advantages = [torch.zeros(4, dtype=torch.uint8)] * 2, [0.5, -0.5]
    with pytest.raises(ValueError, match="positive fps"):
        nft.nft_batch([[1], [1]], files, advantages, kind="video", pad_token_id=0)
    with pytest.raises(ValueError, match="no fps"):
        nft.nft_batch([[1], [1]], files, advantages, kind="image", pad_token_id=0, fps=16.0)
    image = nft.nft_batch([[1], [1]], files, advantages, kind="image", pad_token_id=0)
    assert image["fps"].dtype == torch.float32 and image["fps"].tolist() == [0.0, 0.0]


def test_advantages_are_relative_to_each_caption_group(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1)
    (frame,) = client.frames
    # File sizes grow by 10 bytes along each group of 4, so compressibility (minus the size in kB) falls by 0.01.
    advantages = frame["kwargs"]["advantages"].view(2, 4)
    centred = torch.tensor([0.015, 0.005, -0.005, -0.015])
    expected = centred / (centred.std(unbiased=True) + nft.ADVANTAGE_STD_EPS)
    for group in advantages:
        assert torch.allclose(group, expected, atol=1e-5)


def _caption_rows(frame) -> list[list[int]]:
    kwargs = frame["kwargs"]
    return [row[: int(mask.sum())].tolist() for row, mask in zip(kwargs["input_ids"], kwargs["attention_mask"])]


def _runs(rows) -> list[int]:
    """The lengths of the maximal runs of equal consecutive rows: the service's objective batches."""
    lengths: list[int] = []
    for index, row in enumerate(rows):
        if index and row == rows[index - 1]:
            lengths[-1] += 1
        else:
            lengths.append(1)
    return lengths


def test_dropped_captions_are_the_framed_empty_caption(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, caption_dropout=0.999999)
    (frame,) = client.frames
    (request,) = client.generates
    # The first group is dropped; the group after it is kept, so the two stay separate objective batches.
    assert _caption_rows(frame) == [framed("")] * 4 + [framed(request["prompts"][4])] * 4
    # The rollouts still come from the captions.
    assert all(request["prompts"])


def test_caption_dropout_drops_whole_groups_and_each_group_is_one_objective_batch(monkeypatch, tmp_path, prompts_file):
    client = run(
        monkeypatch, tmp_path, prompts_file, max_steps=40, prompts_per_step=4, group_size=2, caption_dropout=0.5
    )
    dropped = kept = 0
    for frame, request in zip(client.frames, client.generates):
        rows = _caption_rows(frame)
        # Each caption group is one run of group_size rows, and no two groups merge.
        assert _runs(rows) == [2] * 4
        for group in range(4):
            caption_ids = rows[2 * group]
            assert caption_ids in (framed(""), framed(request["prompts"][2 * group]))
            dropped += caption_ids == framed("")
            kept += caption_ids != framed("")
    assert dropped and kept


def test_consecutive_caption_groups_never_share_a_caption(monkeypatch, tmp_path):
    path = tmp_path / "prompts.jsonl"
    # Repeats are read once; two distinct captions, shuffled pass after pass.
    path.write_text("".join(json.dumps({"prompt": text}) + "\n" for text in ("a", "b", "a", "b", "b")))
    assert nft.load_prompts(str(path)) == ["a", "b"]
    for seed in range(20):
        stream = nft.PromptStream(["a", "b", "c"], seed)
        taken = [caption for _ in range(30) for caption in stream.take(2)]
        assert all(taken[index] != taken[index - 1] for index in range(1, len(taken)))
    client = run(monkeypatch, tmp_path, str(path), max_steps=6)
    for frame in client.frames:
        assert _runs(_caption_rows(frame)) == [4, 4]


def test_a_one_prompt_file_needs_one_caption_a_step(monkeypatch, tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text(json.dumps({"prompt": "rain"}) + "\n" + json.dumps({"prompt": "rain"}) + "\n")
    client = FakeClient()
    with pytest.raises(ValueError, match="prompts_per_step=2 needs at least 2 distinct prompts"):
        run(monkeypatch, tmp_path, str(path), client=client, max_steps=1)
    assert client.calls == []
    # One caption a step (and 8 rollouts of it, one per training GPU) runs.
    client = run(monkeypatch, tmp_path, str(path), max_steps=2, prompts_per_step=1, group_size=8)
    assert [_runs(_caption_rows(frame)) for frame in client.frames] == [[8], [8]]


def test_a_step_of_fewer_rollouts_than_training_gpus_is_refused(monkeypatch, tmp_path, prompts_file):
    client = FakeClient()
    with pytest.raises(ValueError, match="4 rollouts a step, fewer than the job's 8 training GPUs"):
        run(monkeypatch, tmp_path, prompts_file, client=client, max_steps=1, prompts_per_step=1)
    assert client.calls == []


def test_a_forward_backward_result_without_avg_loss_fails_the_run(monkeypatch, tmp_path, prompts_file):
    client = FakeClient()
    client.fwd_bwd_result = {"metrics": {}}
    with pytest.raises(KeyError, match="avg_loss"):
        run(monkeypatch, tmp_path, prompts_file, client=client, max_steps=1)


def test_refresh_old_follows_its_cadence(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=3, refresh_old_every=2)
    assert [frame["processing"]["config"]["refresh_old"] for frame in client.frames] == [True, False, True]


# ─── Pieces and refusals ─────────────────────────────────────────────────────


@pytest.mark.parametrize("caption", ["a cat", "", "Was step 3 done? no", "a robot", "x" * 3000])
def test_captions_are_framed_with_the_sft_recipes_helper(caption):
    # The SFT recipe's framing (recipes.utils.framed_generation_caption on its tokenizer's encode): the same ids.
    encode = FakeTokenizer().encode
    sft = utils.framed_generation_caption(lambda text: encode(text, add_special_tokens=False), caption)
    assert nft.frame_caption(FakeTokenizer(), caption) == sft
    # The caption keeps at most 2048 tokens inside its framing.
    assert sft == framed(caption[: utils.MAX_GENERATION_CAPTION_TOKENS])


@pytest.mark.parametrize("size", ["833x480", "832x481", "832", "0x480", "axb"])
def test_odd_or_malformed_sizes_are_refused(size):
    with pytest.raises(ValueError, match="size"):
        nft.parse_size(size)


def test_resolution_comes_from_the_shorter_side_or_is_refused():
    assert nft.resolution_of("832x480") == "480"
    assert nft.resolution_of("480x832") == "480"
    assert nft.resolution_of("1280x720") == "720"
    assert nft.resolution_of("1280x704", "720") == "720"
    with pytest.raises(ValueError, match="resolution"):
        nft.resolution_of("640x360")


def test_rollout_params_refuse_keys_the_wire_does_not_take():
    with pytest.raises(ValueError, match="does not take"):
        nft.rollout_params({"output_modality": "video", "max_tokens": 4}, nft.VIDEO_KEYS, [1])


def test_a_result_without_a_video_is_refused():
    with pytest.raises(RuntimeError, match="expected one video"):
        nft.rollout_file({"text": "hi"}, "video", 0)
    with pytest.raises(RuntimeError, match="expected a video"):
        nft.rollout_file({"media": [{"type": "image", "data": mp4(0, 4)}]}, "video", 0)


def test_group_advantages_are_centred_and_clipped():
    # The sample standard deviation of a pair 2 apart is sqrt(2).
    scale = 2.0**0.5 + nft.ADVANTAGE_STD_EPS
    assert nft.group_advantages([1.0, 1.0, 2.0, 4.0], 2, low=-5.0, high=5.0) == pytest.approx(
        [0.0, 0.0, -1.0 / scale, 1.0 / scale]
    )
    # One large reward among equal ones: (r - mean) / std is (n - 1) / sqrt(n) = 2.85 for n = 10, clipped to 2.
    assert nft.group_advantages([0.0] * 9 + [1.0], 10, low=-2.0, high=2.0)[-1] == 2.0


def test_the_old_policy_refreshes_every_ten_steps_by_default(monkeypatch, tmp_path, prompts_file):
    assert t2v.Config(prompts_file=prompts_file).refresh_old_every == 10
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=12)
    refreshed = [step for step, frame in enumerate(client.frames) if frame["processing"]["config"]["refresh_old"]]
    assert refreshed == [0, 10]
    assert {frame["processing"]["config"]["old_refresh_every"] for frame in client.frames} == {10}


@pytest.mark.parametrize(
    ("setting", "match"),
    [({"group_size": 1}, "group_size"), ({"prompts_per_step": 0}, "prompts_per_step"),
     ({"caption_dropout": 1.0}, "caption_dropout"), ({"nft_r_map": "tanh"}, "r_map"),
     ({"nft_beta": 0.0}, "beta"), ({"size": "833x480"}, "size")],
)
def test_bad_settings_are_refused_before_a_job_is_created(monkeypatch, tmp_path, prompts_file, setting, match):
    client = FakeClient()
    monkeypatch.setattr(utils, "make_client", lambda config, connection=None, **kw: client)
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: FakeTokenizer())
    with pytest.raises(ValueError, match=match):
        t2v.main(t2v.Config(prompts_file=prompts_file, log_path=str(tmp_path / "logs"), **setting))
    assert client.calls == []


def test_empty_prompts_are_refused(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"prompt": " "}) + "\n")
    with pytest.raises(ValueError, match="non-empty"):
        nft.load_prompts(str(path))

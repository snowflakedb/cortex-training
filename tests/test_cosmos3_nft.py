"""The Cosmos3-Nano DiffusionNFT text-to-video recipe (recipes/rl_quickstart/cosmos3_nft).

The loop runs against a fake client that records every call; the forward-backward frame is decoded with
``wire.loads`` and checked key by key.
"""

from __future__ import annotations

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
    """Qwen's chat framing of one user turn; one id per character (``ord``), pad id 0."""

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, system_prompt: str | None = None) -> None:
        self.system_prompt = system_prompt

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        (message,) = messages
        system = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n" if self.system_prompt else ""
        return f"{system}<|im_start|>user\n{message['content']}<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(char) for char in text]}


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
        return self._request({"avg_loss": 0.5, "metrics": {"nft/policy_loss": 0.25}})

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


def run(monkeypatch, tmp_path, prompts_file, *, patch="module", tokenizer=None, **settings):
    client = FakeClient()
    if patch == "module":
        monkeypatch.setattr(t2v, "make_client", lambda config, connection=None, **kw: client)
    else:
        monkeypatch.setattr(utils, "make_client", lambda config, connection=None, **kw: client)
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: tokenizer or FakeTokenizer())
    config = t2v.Config(prompts_file=prompts_file, log_path=str(tmp_path / "logs"), **settings)
    t2v.main(config)
    return client


def sub_job(body: dict, job_type: str) -> dict:
    (found,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == job_type]
    return found


# ─── The job ─────────────────────────────────────────────────────────────────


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
    # The catalog's other sampling settings stay.
    assert sampling["vllm_config"]["tensor_parallel_size"] == 1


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
    client = run(monkeypatch, tmp_path, prompts_file, patch="utils", max_steps=1)
    assert [call[0] for call in client.calls][:3] == ["create", "wait", "generate"]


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
        "num_cond_frames", "is_image", "advantages",
    }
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


def test_advantages_are_relative_to_each_caption_group(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1)
    (frame,) = client.frames
    # File sizes grow by 10 bytes along each group of 4, so compressibility (minus the size in kB) falls by 0.01.
    advantages = frame["kwargs"]["advantages"].view(2, 4)
    centred = torch.tensor([0.015, 0.005, -0.005, -0.015])
    expected = centred / (centred.std(unbiased=True) + nft.ADVANTAGE_STD_EPS)
    for group in advantages:
        assert torch.allclose(group, expected, atol=1e-5)


def test_dropped_captions_are_the_framed_empty_caption(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, caption_dropout=0.999999)
    (frame,) = client.frames
    empty = framed("")
    for row, mask in zip(frame["kwargs"]["input_ids"], frame["kwargs"]["attention_mask"]):
        assert row[: int(mask.sum())].tolist() == empty
    # The rollouts still come from the captions.
    assert all(client.generates[0]["prompts"])


def test_refresh_old_follows_its_cadence(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=3, refresh_old_every=2)
    assert [frame["processing"]["config"]["refresh_old"] for frame in client.frames] == [True, False, True]


# ─── Pieces and refusals ─────────────────────────────────────────────────────


def test_frame_caption_refuses_a_template_with_a_system_turn():
    with pytest.raises(ValueError, match="one user turn"):
        nft.frame_caption(FakeTokenizer(system_prompt="You are helpful."), "a cat")
    assert nft.frame_caption(FakeTokenizer(), "a cat") == framed("a cat")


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
    monkeypatch.setattr(t2v, "make_client", lambda config, connection=None, **kw: client)
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: FakeTokenizer())
    with pytest.raises(ValueError, match=match):
        t2v.main(t2v.Config(prompts_file=prompts_file, log_path=str(tmp_path / "logs"), **setting))
    assert client.calls == []


def test_empty_prompts_are_refused(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"prompt": " "}) + "\n")
    with pytest.raises(ValueError, match="non-empty"):
        nft.load_prompts(str(path))

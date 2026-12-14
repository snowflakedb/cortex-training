"""The Cosmos3-Nano DiffusionNFT text-to-image recipe (recipes/rl_quickstart/cosmos3_nft, entry ``train_t2i``).

The loop runs against a fake client that records every call and returns PNG files; the forward-backward frame is
decoded with ``wire.loads`` and checked key by key. The text-to-video entry's tests are in ``test_cosmos3_nft.py``.
"""

from __future__ import annotations

import copy
import importlib
import io
import json

import pytest
import torch

from tests.test_cosmos3_nft import GEN_TARGETS
from tests.test_cosmos3_nft import FakeClient
from tests.test_cosmos3_nft import FakeTokenizer
from tests.test_cosmos3_nft import framed
from tests.test_cosmos3_nft import sub_job

chz = pytest.importorskip("chz")
pytest.importorskip("tinker_cookbook")

nft = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.nft")
t2i = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.train_t2i")
t2v = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.train_t2v")
utils = importlib.import_module("recipes.utils")


def png(index: int) -> torch.Tensor:
    """A real 64x48 PNG whose detail (random pixels in a growing share of rows) grows along a group of 8."""
    from PIL import Image

    generator = torch.Generator().manual_seed(index)
    pixels = torch.full((48, 64, 3), 128, dtype=torch.uint8)
    rows = 6 * (index % 8)
    if rows:
        pixels[:rows] = torch.randint(0, 256, (rows, 64, 3), generator=generator, dtype=torch.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels.numpy()).save(buffer, format="PNG")
    return torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)


def jpeg_kb(data: bytes) -> float:
    """The decoded image's size as an RGB JPEG at quality 95, in kB (DDPO's measure)."""
    from PIL import Image

    out = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(out, format="JPEG", quality=95)
    return out.tell() / 1000.0


class ImageClient(FakeClient):
    """The fake client of the video tests, whose rollouts are images."""

    def __init__(self, data_as_bytes: bool = False) -> None:
        super().__init__()
        self.data_as_bytes = data_as_bytes

    def generate(self, job_id, prompts, sampling_params=None, sub_job_id=None, **kwargs):
        assert not kwargs
        self.calls.append(("generate", job_id, sub_job_id))
        self.generates.append({"prompts": list(prompts), "sampling_params": sampling_params})
        results = []
        for index, params in enumerate(sampling_params):
            data = png(index)
            results.append(
                {"text": "", "token_ids": [], "finish_reason": "stop",
                 "media": [{"type": "image", "format": "png",
                            "data": data.numpy().tobytes() if self.data_as_bytes else data}],
                 "settings": params}
            )
        return self._request({"results": results})


@pytest.fixture
def prompts_file(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"prompt": text}) + "\n" for text in ("waves at dusk", "a red kite", "rain")))
    return str(path)


def run(monkeypatch, tmp_path, prompts_file, *, client=None, **settings):
    client = client or ImageClient()
    monkeypatch.setattr(utils, "make_client", lambda config, connection=None, **kw: client)
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: FakeTokenizer())
    config = t2i.Config(prompts_file=prompts_file, log_path=str(tmp_path / "logs"), **settings)
    t2i.main(config)
    return client


# ─── The job ─────────────────────────────────────────────────────────────────


def test_the_image_job_is_the_video_job_with_nvidias_t2i_optimizer(prompts_file):
    body = nft.job_body(t2i.Config(prompts_file=prompts_file))
    training = sub_job(body, "training")["training_config"]
    sampling = sub_job(body, "sampling")["inference_config"]

    assert training["model_provider"] == "cosmos3_generator"
    assert training["activation_checkpointing"] is False
    assert training["gradient_clipping"] == 0.0
    assert training["optimizer"] == {
        "name": "AdamW", "lr": 3e-04, "betas": [0.9, 0.95], "eps": 1e-08, "weight_decay": 0.0
    }
    for peft in (training["peft_config"], sampling["peft_config"]):
        assert peft["r"] == 32 and peft["lora_alpha"] == 64 and peft["lora_dropout"] == 0.0
        assert peft["target_modules"] == GEN_TARGETS
    assert sampling["vllm_config"]["engine"] == "vllm_omni"
    # But the optimizer, the video entry's job at the same rollouts a step (8: one caption of 8, two of 4).
    video = copy.deepcopy(nft.job_body(t2v.Config(prompts_file=prompts_file)))
    assert sub_job(video, "training")["training_config"]["optimizer"]["lr"] == 3e-05
    sub_job(video, "training")["training_config"]["optimizer"] = training["optimizer"]
    assert body == video


def test_command_line_settings_override_the_image_optimizer(prompts_file):
    body = nft.job_body(t2i.Config(prompts_file=prompts_file, lr=1e-4))
    assert sub_job(body, "training")["training_config"]["optimizer"]["lr"] == 1e-4


def test_the_image_group_size_defaults_to_eight_and_one_caption_a_step(prompts_file):
    config = t2i.Config(prompts_file=prompts_file)
    assert config.group_size == 8
    assert config.prompts_per_step == 1
    # The video entry keeps NVIDIA's 4.
    assert t2v.Config(prompts_file=prompts_file).group_size == 4


def test_full_parameter_runs_are_refused(prompts_file):
    with pytest.raises(ValueError, match="lora=false"):
        nft.job_body(t2i.Config(prompts_file=prompts_file, lora=False))


# ─── The loop ────────────────────────────────────────────────────────────────


def test_each_step_generates_trains_steps_and_syncs_in_order(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=2)

    assert [call[0] for call in client.calls] == [
        "create", "wait",
        "generate", "forward_backward", "step", "weight_sync",
        "generate", "forward_backward", "step", "weight_sync",
        "save", "cancel",
    ]
    for call in client.calls:
        if call[0] == "generate":
            assert call == ("generate", "j1", "j1:sampling:0")
        if call[0] == "step":
            assert call == ("step", "j1", 3e-04)
        if call[0] == "weight_sync":
            assert call == ("weight_sync", "j1:training:0", ("j1:sampling:0",), "lora")


def test_the_client_comes_from_recipes_utils_make_client(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1)
    assert [call[0] for call in client.calls][:3] == ["create", "wait", "generate"]
    assert not hasattr(t2i, "client_factory") and not hasattr(t2i, "make_client")


def test_a_reward_whose_package_is_missing_stops_the_run_before_the_job_exists(monkeypatch, tmp_path, prompts_file):
    import sys

    client = ImageClient()
    with monkeypatch.context() as hidden:
        hidden.setitem(sys.modules, "PIL", None)  # Pillow not installed: `import PIL` raises ImportError
        with pytest.raises(ImportError, match="reward 'jpeg_compressibility' needs the pillow package"):
            run(monkeypatch, tmp_path, prompts_file, client=client, max_steps=1)
    assert client.calls == [] and client.bodies == []
    # The file-size rewards need no package.
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, reward="compressibility")
    assert [call[0] for call in client.calls][:3] == ["create", "wait", "generate"]


def test_rollouts_send_the_image_keys_only_with_a_seed_per_copy(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=2)

    seeds = []
    for request in client.generates:
        # One caption a step, 8 copies of it, as plain text.
        assert len(request["prompts"]) == 8 and len(set(request["prompts"])) == 1
        assert request["prompts"][0] in ("waves at dusk", "a red kite", "rain")
        for params in request["sampling_params"]:
            assert list(params) == list(nft.IMAGE_KEYS) == [
                "output_modality", "size", "num_inference_steps", "guidance_scale", "seed"
            ]
            assert params["output_modality"] == "image"
            assert params["size"] == "720x720"
            assert params["num_inference_steps"] == 20 and params["guidance_scale"] == 1.0
            for video_key in ("num_frames", "fps", "flow_shift"):
                assert video_key not in params
            seeds.append(params["seed"])
    assert len(set(seeds)) == len(seeds) == 16


def test_the_forward_backward_frame_is_the_image_nft_batch(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1)
    (frame,) = client.frames
    (request,) = client.generates
    kwargs = frame["kwargs"]

    assert set(kwargs) == {
        "input_ids", "attention_mask", "target_image_bytes", "target_image_row",
        "num_cond_frames", "is_image", "fps", "advantages",
    }
    for leaf in ("video_bytes", "image_bytes", "mm_token_type_ids", "labels", "target_video_bytes"):
        assert leaf not in kwargs
    # An image row's frame rate is 0, as the SFT recipe sends for its image rows.
    assert kwargs["fps"].dtype == torch.float32 and kwargs["fps"].tolist() == [0.0] * 8
    rows = [framed(prompt) for prompt in request["prompts"]]
    width = max(map(len, rows))
    assert kwargs["input_ids"].shape == kwargs["attention_mask"].shape == (8, width)
    for index, row in enumerate(rows):
        assert kwargs["input_ids"][index, : len(row)].tolist() == row
        assert kwargs["attention_mask"][index].tolist() == [1] * len(row) + [0] * (width - len(row))
    files = kwargs["target_image_bytes"]
    assert len(files) == 8
    for index, data in enumerate(files):
        assert data.dtype == torch.uint8 and data.dim() == 1
        assert data.numpy().tobytes() == png(index).numpy().tobytes()
    assert kwargs["target_image_row"].tolist() == list(range(8))
    assert kwargs["num_cond_frames"].tolist() == [0] * 8
    assert kwargs["is_image"].tolist() == [True] * 8
    assert kwargs["advantages"].dtype == torch.float32 and kwargs["advantages"].shape == (8,)

    processing = frame["processing"]
    assert processing["loss_fn"] == "diffusion_nft"
    assert processing["config"] == {
        "beta": 1.0, "kl_beta": 0.0, "policy_loss_scale": 5.0, "advantage_high": 5.0, "advantage_low": -5.0,
        "r_map": "linear", "r_tau": 0.5, "uniform_timestep": False, "resolution": "720", "refresh_old": True,
        "old_refresh_every": 10,
    }


def test_each_forward_backward_carries_one_caption_group_at_the_defaults(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=3)
    for frame in client.frames:
        ids, mask = frame["kwargs"]["input_ids"], frame["kwargs"]["attention_mask"]
        captions = {tuple(row[: int(m.sum())].tolist()) for row, m in zip(ids, mask)}
        assert len(captions) == 1


def test_advantages_are_the_jpeg_compressibility_relative_to_the_caption_group(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1)
    (frame,) = client.frames
    sizes = [jpeg_kb(png(index).numpy().tobytes()) for index in range(8)]
    assert len(set(sizes)) == 8
    rewards = torch.tensor([-size for size in sizes], dtype=torch.float64)
    centred = rewards - rewards.mean()
    expected = (centred / (centred.std(unbiased=True) + nft.ADVANTAGE_STD_EPS)).float()
    assert torch.allclose(frame["kwargs"]["advantages"], expected, atol=1e-5)


def test_group_major_rows_with_several_captions_a_step(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, prompts_per_step=2, group_size=4)
    (request,) = client.generates
    (frame,) = client.frames
    prompts = request["prompts"]
    assert len(prompts) == 8 and prompts[0:4] == [prompts[0]] * 4 and prompts[4:8] == [prompts[4]] * 4
    assert prompts[0] != prompts[4]
    assert frame["kwargs"]["advantages"].shape == (8,)
    assert frame["kwargs"]["target_image_row"].tolist() == list(range(8))


def test_bytes_results_are_taken_as_the_file(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, client=ImageClient(data_as_bytes=True))
    (frame,) = client.frames
    assert frame["kwargs"]["target_image_bytes"][3].numpy().tobytes() == png(3).numpy().tobytes()


def test_dropped_captions_are_the_framed_empty_caption(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, caption_dropout=0.999999)
    (frame,) = client.frames
    for row, mask in zip(frame["kwargs"]["input_ids"], frame["kwargs"]["attention_mask"]):
        assert row[: int(mask.sum())].tolist() == framed("")
    assert all(client.generates[0]["prompts"])


def test_the_resolution_follows_the_size(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, size="832x480")
    assert client.frames[0]["processing"]["config"]["resolution"] == "480"
    assert client.generates[0]["sampling_params"][0]["size"] == "832x480"


def test_the_image_entry_keeps_nvidias_other_nft_settings_and_no_kl(prompts_file):
    config = t2i.Config(prompts_file=prompts_file)
    assert nft.nft_settings(config) == nft.NFTSettings(kl_beta=0.0)
    # The video entry keeps the KL anchor.
    assert nft.nft_settings(t2v.Config(prompts_file=prompts_file)) == nft.NFTSettings()


def test_the_jpeg_rewards_decode_the_image():
    data = png(5).numpy().tobytes()
    assert nft.jpeg_compressibility_reward("p", data) == pytest.approx(-jpeg_kb(data))
    assert nft.jpeg_incompressibility_reward("p", data) == pytest.approx(jpeg_kb(data))
    assert nft.load_reward("jpeg_compressibility") is nft.jpeg_compressibility_reward
    # Not the PNG's own size.
    assert nft.jpeg_compressibility_reward("p", data) != pytest.approx(-len(data) / 1000.0)


def test_an_odd_image_side_is_taken(monkeypatch, tmp_path, prompts_file):
    # An image's file is a PNG, which takes any side; the shorter side still names the resolution.
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=1, size="853x480")
    assert client.generates[0]["sampling_params"][0]["size"] == "853x480"
    assert client.frames[0]["processing"]["config"]["resolution"] == "480"
    # The video entry still needs even sides.
    with pytest.raises(ValueError, match="even"):
        nft.parse_size("853x480")


def test_refresh_old_follows_its_cadence(monkeypatch, tmp_path, prompts_file):
    client = run(monkeypatch, tmp_path, prompts_file, max_steps=3, refresh_old_every=2)
    assert [frame["processing"]["config"]["refresh_old"] for frame in client.frames] == [True, False, True]


def test_a_video_result_is_refused_by_the_image_entry(monkeypatch, tmp_path, prompts_file):
    with pytest.raises(RuntimeError, match="expected a image"):
        run(monkeypatch, tmp_path, prompts_file, max_steps=1, client=FakeClient())


@pytest.mark.parametrize(
    ("setting", "match"),
    [({"group_size": 1}, "group_size"), ({"prompts_per_step": 0}, "prompts_per_step"),
     ({"caption_dropout": 1.0}, "caption_dropout"), ({"nft_r_map": "tanh"}, "r_map"),
     ({"nft_kl_beta": -1.0}, "kl_beta"), ({"size": "640x360"}, "resolution"), ({"size": "0x480"}, "size"),
     ({"num_inference_steps": 0}, "num_inference_steps"), ({"guidance_scale": float("nan")}, "guidance_scale")],
)
def test_bad_settings_are_refused_before_a_job_is_created(monkeypatch, tmp_path, prompts_file, setting, match):
    client = ImageClient()
    monkeypatch.setattr(utils, "make_client", lambda config, connection=None, **kw: client)
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: FakeTokenizer())
    with pytest.raises(ValueError, match=match):
        t2i.main(t2i.Config(prompts_file=prompts_file, log_path=str(tmp_path / "logs"), **setting))
    assert client.calls == []

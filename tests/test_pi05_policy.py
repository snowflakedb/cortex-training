# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The offline pi0.5 policy: a job's LoRA adapter and full-weight checkpoints, loaded and sampled on a tiny model.

The fixtures write a weights-only checkpoint as a training job does: the Hugging Face tree at the root (for a LoRA
run, the frozen base copied with its sidecars) and a LoRA run's adapter under ``default/``, written by
``PeftModel.save_pretrained`` with safetensors.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path

import pytest
import torch

# CI's pi05 parity job sets CT_PI05_PARITY=1 after installing the pinned dependencies, so a missing one
# fails these tests there instead of skipping them.
if os.environ.get("CT_PI05_PARITY") == "1":
    import peft
    import transformers
else:
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
if not hasattr(transformers, "PI05ForConditionalGeneration"):
    pytest.skip("this transformers has no PI05ForConditionalGeneration", allow_module_level=True)

from safetensors.torch import load_file  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from recipes.sft_quickstart.pi05_libero import policy  # noqa: E402

PI05Config = transformers.PI05Config
PI05ForConditionalGeneration = transformers.PI05ForConditionalGeneration

CATALOG_LORA = (
    Path(__file__).resolve().parents[1] / "model-catalog/models/pi05_base/standard/h200-training-lora.json"
)
IMAGE_TOKEN_ID = 299
TOKENS_PER_IMAGE = 4  # (28 / 14) ** 2
CHUNK, ACTION_DIM = 4, 8


def tiny_config() -> PI05Config:
    """pi0.5's architecture at a few thousand parameters: two layers each, 28 x 28 images."""
    attention = dict(num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    return PI05Config(
        vlm_config=dict(
            model_type="paligemma",
            text_config=dict(
                model_type="gemma", hidden_size=32, num_hidden_layers=2, intermediate_size=64, vocab_size=300, **attention
            ),
            vision_config=dict(
                model_type="siglip_vision_model",
                hidden_size=32,
                intermediate_size=64,
                patch_size=14,
                image_size=28,
                num_hidden_layers=1,
                num_attention_heads=2,
                vision_use_head=False,
            ),
            projection_dim=32,
            image_token_id=IMAGE_TOKEN_ID,
        ),
        dit_config=dict(model_type="gemma", hidden_size=32, num_hidden_layers=2, intermediate_size=64, **attention),
        chunk_size=CHUNK,
        max_action_dim=ACTION_DIM,
        num_inference_steps=3,
    )


def catalog_lora_config() -> peft.LoraConfig:
    """The catalog's LoRA job settings (targets, alpha), at rank 4."""
    body = json.loads(CATALOG_LORA.read_text())
    settings = body["sub_job_configs"][0]["training_config"]["peft_config"]
    return peft.LoraConfig(
        r=4,
        lora_alpha=settings["lora_alpha"],
        lora_dropout=settings["lora_dropout"],
        bias=settings["bias"],
        target_modules=settings["target_modules"],
    )


def make_batch() -> dict[str, torch.Tensor]:
    """Two frames as the recipe batches them: both cameras in the first, only the base camera in the second."""
    generator = torch.Generator().manual_seed(1)
    text = [11, 12, 13, 14]
    rows = [[IMAGE_TOKEN_ID] * (2 * TOKENS_PER_IMAGE) + text, [IMAGE_TOKEN_ID] * TOKENS_PER_IMAGE + text]
    width = max(len(row) for row in rows)
    return {
        "pi05_observation_images": torch.rand(2, 2, 3, 28, 28, generator=generator) * 2 - 1,
        "pi05_observation_image_mask": torch.tensor([[True, True], [True, False]]),
        "input_ids": torch.tensor([row + [0] * (width - len(row)) for row in rows]),
        "attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows]),
        "pi05_actions": torch.zeros(2, CHUNK, ACTION_DIM),
        "pi05_action_is_pad": torch.zeros(2, CHUNK, dtype=torch.bool),
    }


def fixed_noise() -> torch.Tensor:
    return torch.randn(2, CHUNK, ACTION_DIM, generator=torch.Generator().manual_seed(2))


@pytest.fixture(scope="module")
def saved(tmp_path_factory) -> dict:
    """A base snapshot, a LoRA run's checkpoint and a full-weight run's checkpoint of the tiny model."""
    root = tmp_path_factory.mktemp("pi05")
    torch.manual_seed(0)
    base = PI05ForConditionalGeneration(tiny_config()).eval()
    base_dir = root / "base"
    base.save_pretrained(base_dir)
    (base_dir / "policy_preprocessor.json").write_text("{}")

    # LoRA: the frozen base and its sidecars at the root, the adapter under default/. Training moved every
    # adapter tensor, B included (PEFT starts B at zero).
    lora_dir = root / "lora"
    shutil.copytree(base_dir, lora_dir)
    trained = peft.get_peft_model(PI05ForConditionalGeneration.from_pretrained(base_dir), catalog_lora_config()).eval()
    with torch.no_grad():
        for name, parameter in trained.named_parameters():
            if ".lora_" in name:
                parameter.normal_(std=0.5)
    trained.save_pretrained(lora_dir / "default", safe_serialization=True, save_embedding_layers=False)

    # Full weights: every tensor moved, saved in shards, the sidecars beside them.
    full_dir = root / "full"
    full = PI05ForConditionalGeneration.from_pretrained(base_dir).eval()
    with torch.no_grad():
        for parameter in full.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.1)
    full.save_pretrained(full_dir, max_shard_size="100KB")
    shutil.copyfile(base_dir / "policy_preprocessor.json", full_dir / "policy_preprocessor.json")
    return {"base": base_dir, "base_model": base, "lora": lora_dir, "trained": trained, "full": full_dir, "full_model": full}


def copy_lora(saved: dict, tmp_path: Path) -> Path:
    target = tmp_path / "lora"
    shutil.copytree(saved["lora"], target)
    return target


def test_fixture_writes_the_checkpoint_layout(saved):
    assert sorted(os.listdir(saved["lora"] / "default")) == ["README.md", "adapter_config.json", "adapter_model.safetensors"]
    names = load_file(saved["lora"] / "default" / "adapter_model.safetensors")
    assert all(name.startswith("base_model.model.") and name.endswith((".lora_A.weight", ".lora_B.weight")) for name in names)
    assert "base_model.model.embed_action_time.action_in_proj.lora_A.weight" in names
    assert (saved["full"] / "model.safetensors.index.json").is_file()


def test_adapter_reloads_with_every_tensor_bound(saved):
    model = policy.load_policy(str(saved["base"]), str(saved["lora"]))
    stored = load_file(saved["lora"] / "default" / "adapter_model.safetensors")
    params = dict(model.named_parameters())
    lora_params = {name for name in params if ".lora_" in name}
    assert len(stored) == len(lora_params) == 16
    for name, tensor in stored.items():
        target = name.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        assert torch.equal(params[target], tensor), name
    assert not any(parameter.requires_grad for parameter in model.parameters())

    batch, noise = make_batch(), fixed_noise()
    actions = policy.sample_actions(model, batch, noise=noise)
    base_actions = policy.sample_actions(saved["base_model"], batch, noise=noise)
    trained_actions = policy.sample_actions(saved["trained"], batch, noise=noise)
    assert actions.shape == (2, CHUNK, ACTION_DIM)
    assert not torch.allclose(actions, base_actions)
    torch.testing.assert_close(actions, trained_actions, rtol=0, atol=0)


def test_the_checkpoint_root_and_the_adapter_dir_load_the_same(saved):
    by_root = policy.load_policy(str(saved["lora"]), str(saved["lora"]))
    by_dir = policy.load_policy(str(saved["base"]), str(saved["lora"] / "default"))
    batch, noise = make_batch(), fixed_noise()
    torch.testing.assert_close(
        policy.sample_actions(by_root, batch, noise=noise), policy.sample_actions(by_dir, batch, noise=noise), rtol=0, atol=0
    )


def test_an_adapter_saved_with_a_causal_lm_task_type_loads_as_a_plain_peft_model(saved, tmp_path):
    lora = copy_lora(saved, tmp_path)
    path = lora / "default" / "adapter_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "task_type": "CAUSAL_LM"}))
    model = policy.load_policy(str(saved["base"]), str(lora))
    assert type(model) is peft.PeftModel
    batch, noise = make_batch(), fixed_noise()
    actions = policy.sample_actions(model, batch, noise=noise)
    torch.testing.assert_close(actions, policy.sample_actions(saved["trained"], batch, noise=noise), rtol=0, atol=0)


def test_a_home_relative_path_is_expanded(saved, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(saved["base"].parent))
    model = policy.load_policy(f"~/{saved['base'].name}", f"~/{saved['lora'].name}")
    assert any(".lora_" in name for name, _ in model.named_parameters())
    model, report = policy.load_full(f"~/{saved['full'].name}")
    assert report["missing_keys"] == []


def test_plain_peft_drops_the_action_in_proj_adapter(saved):
    """The trap load_policy avoids: PEFT renames the adapter by the pi0 table, and action_in_proj's lands nowhere."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = peft.PeftModel.from_pretrained(PI05ForConditionalGeneration.from_pretrained(saved["base"]), saved["lora"] / "default")
    stored = load_file(saved["lora"] / "default" / "adapter_model.safetensors")
    params = dict(model.named_parameters())
    dropped = sorted(
        name
        for name, tensor in stored.items()
        if not torch.equal(params[name.replace(".weight", ".default.weight")], tensor)
    )
    assert dropped == [
        "base_model.model.embed_action_time.action_in_proj.lora_A.weight",
        "base_model.model.embed_action_time.action_in_proj.lora_B.weight",
    ]
    assert torch.count_nonzero(params["base_model.model.embed_action_time.action_in_proj.lora_B.default.weight"]) == 0
    assert any("embed_action_time.action_in_proj" in str(warning.message) for warning in caught)


def test_full_checkpoint_round_trips_with_an_empty_report(saved):
    model, report = policy.load_full(str(saved["full"]))
    assert report == {"missing_keys": [], "unexpected_keys": []}
    expected = saved["full_model"].state_dict()
    loaded = model.state_dict()
    assert loaded.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(loaded[name], tensor), name
    batch, noise = make_batch(), fixed_noise()
    torch.testing.assert_close(
        policy.sample_actions(model, batch, noise=noise),
        policy.sample_actions(saved["full_model"], batch, noise=noise),
        rtol=0,
        atol=0,
    )


def test_a_corrupted_adapter_key_is_refused(saved, tmp_path):
    lora = copy_lora(saved, tmp_path)
    path = lora / "default" / "adapter_model.safetensors"
    tensors = load_file(path)
    tensors["base_model.model.embed_action_time.action_inproj.lora_A.weight"] = tensors.pop(
        "base_model.model.embed_action_time.action_in_proj.lora_A.weight"
    )
    save_file(tensors, path)
    with pytest.raises(ValueError, match=r"unplaced \['base_model.model.embed_action_time.action_inproj.lora_A.weight'\]"):
        policy.load_policy(str(saved["base"]), str(lora))


def test_a_missing_adapter_tensor_is_refused(saved, tmp_path):
    lora = copy_lora(saved, tmp_path)
    path = lora / "default" / "adapter_model.safetensors"
    tensors = load_file(path)
    del tensors["base_model.model.action_out_proj.lora_B.weight"]
    save_file(tensors, path)
    with pytest.raises(ValueError, match=r"unfilled \['base_model.model.action_out_proj.lora_B.default.weight'\]"):
        policy.load_policy(str(saved["base"]), str(lora))


def test_an_adapter_tensor_of_another_shape_is_refused(saved, tmp_path):
    lora = copy_lora(saved, tmp_path)
    path = lora / "default" / "adapter_model.safetensors"
    tensors = load_file(path)
    name = "base_model.model.action_out_proj.lora_A.weight"
    tensors[name] = tensors[name][:, :-1].contiguous()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="wrong shape"):
        policy.load_policy(str(saved["base"]), str(lora))


def test_a_directory_without_an_adapter_is_refused(saved):
    with pytest.raises(ValueError, match="no LoRA adapter"):
        policy.load_policy(str(saved["base"]), str(saved["full"]))


def test_a_full_checkpoint_missing_a_weight_is_refused(saved, tmp_path):
    full = tmp_path / "full"
    full.mkdir()
    saved["full_model"].save_pretrained(full)
    tensors = load_file(full / "model.safetensors")
    del tensors["action_out_proj.weight"]
    save_file(tensors, full / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing"):
        policy.load_full(str(full))


def test_load_full_refuses_a_lora_checkpoint(saved):
    with pytest.raises(ValueError, match="load_policy"):
        policy.load_full(str(saved["lora"]))


def test_a_lerobot_config_that_disagrees_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"type": "pi05", "chunk_size": 10}))
    with pytest.raises(ValueError, match="chunk_size=10"):
        policy.pi05_config(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"type": "pi05", "chunk_size": 50, "image_resolution": [224, 224]}))
    assert policy.pi05_config(str(tmp_path)).chunk_size == 50


def test_sample_actions_refuses_a_batch_without_images(saved):
    batch = make_batch()
    del batch["pi05_observation_image_mask"]
    with pytest.raises(ValueError, match="pi05_observation_image_mask"):
        policy.sample_actions(saved["base_model"], batch)


def test_an_empty_third_slot_gives_the_same_loss_velocity_and_actions_as_two_slots(saved):
    # [True, True, False] with 3 slots against [True, True] with 2: the prompt carries image tokens for the present
    # cameras only, so input_ids are the same, and embed_prefix reads no feature of the empty slot (here random,
    # so a read would show).
    two = make_batch()
    two["pi05_observation_image_mask"] = torch.tensor([[True, True], [True, True]])
    two["input_ids"] = torch.tensor([[IMAGE_TOKEN_ID] * (2 * TOKENS_PER_IMAGE) + [11, 12, 13, 14]] * 2)
    two["attention_mask"] = torch.ones_like(two["input_ids"])
    three = dict(two)
    empty = torch.rand(2, 1, 3, 28, 28, generator=torch.Generator().manual_seed(3)) * 2 - 1
    three["pi05_observation_images"] = torch.cat([two["pi05_observation_images"], empty], dim=1)
    three["pi05_observation_image_mask"] = torch.tensor([[True, True, False], [True, True, False]])
    model = saved["full_model"]
    actions = torch.randn(2, CHUNK, ACTION_DIM, generator=torch.Generator().manual_seed(4))

    def forward(batch):
        with torch.no_grad():
            return model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pi05_observation_images"],
                pixel_attention_mask=batch["pi05_observation_image_mask"],
                actions=actions,
                noise=fixed_noise(),
                timestep=torch.tensor([0.7, 0.2]),
            )

    out_two, out_three = forward(two), forward(three)
    assert torch.equal(out_three.loss, out_two.loss)
    assert torch.equal(out_three.logits, out_two.logits)
    assert torch.equal(
        policy.sample_actions(model, three, noise=fixed_noise()), policy.sample_actions(model, two, noise=fixed_noise())
    )

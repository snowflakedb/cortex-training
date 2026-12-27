"""Expert LoRA is refused at job creation for an Inkling 2 whose sampler serves its experts in 8 bits."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cortex_training.client import peft as client_peft
from cortex_training.client.core import SubJobConfig, _validate_raw_sub_job_configs

REPO_ROOT = Path(__file__).resolve().parents[1]
INKLING_DIR = REPO_ROOT / "model-catalog" / "models" / "inkling-2-small-mxfp8"
INKLING = "thinkingmachines/Inkling-2-Small-MXFP8"
INKLING_NVFP4 = "test/Inkling-2-Small-NVFP4"
INKLING_BF16 = "test/Inkling-2-Small-BF16"
EXPERT_LORA = {
    "peft_type": "Lora",
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["wq_du", "wv_dv"],
    "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
}
ATTENTION_LORA = {"peft_type": "Lora", "r": 16, "lora_alpha": 32, "target_modules": ["wq_du", "wv_dv"]}


@pytest.fixture(autouse=True)
def _other_inkling_precisions(monkeypatch):
    # The catalog has only the MXFP8 checkpoint; these entries stand for an NVFP4 and a BF16 one.
    table = dict(client_peft.INKLING2_SERVED_QUANTIZATION)
    table[INKLING_NVFP4] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    table[INKLING_BF16] = {}
    monkeypatch.setattr(client_peft, "INKLING2_SERVED_QUANTIZATION", table)


def _sampling(model_name, peft_config):
    return SubJobConfig.sampling_job(
        model_name=model_name, max_seq_len=4096, n_gpus=8, extra_sampling={"peft_config": copy.deepcopy(peft_config)}
    )


def _training(model_name, peft_config):
    return SubJobConfig.training_job(
        model_name=model_name,
        optimizer={"name": "AdamW", "lr": 1e-4},
        max_seq_len=4096,
        train_batch_size=4,
        n_gpus=8,
        extra_training={"peft_config": copy.deepcopy(peft_config)},
    )


def _raw(model_name, peft_config, job_type="sampling"):
    key = "training_config" if job_type == "training" else "inference_config"
    return [{"job_type": job_type, "model_name": model_name, key: {"peft_config": copy.deepcopy(peft_config)}}]


@pytest.mark.parametrize(("model_name", "precision"), [(INKLING, "MXFP8"), (INKLING_NVFP4, "NVFP4")])
def test_typed_sampling_sub_job_refuses_8bit_expert_lora(model_name, precision):
    with pytest.raises(ValidationError) as exc:
        _sampling(model_name, EXPERT_LORA)
    message = str(exc.value)
    assert model_name in message
    assert precision in message
    assert "experts.w1" in message and "experts.w3" in message
    assert "BF16-served experts" in message
    assert "attention-only targets (target_modules) are accepted" in message


@pytest.mark.parametrize(("model_name", "precision"), [(INKLING, "MXFP8"), (INKLING_NVFP4, "NVFP4")])
def test_raw_sampling_body_refuses_8bit_expert_lora(model_name, precision):
    with pytest.raises(ValueError, match=rf"{model_name}.*{precision}.*BF16-served experts"):
        _validate_raw_sub_job_configs(_raw(model_name, EXPERT_LORA, "sampling"))


@pytest.mark.parametrize("model_name", [INKLING, INKLING_NVFP4])
def test_a_training_only_job_with_expert_lora_validates(model_name):
    # Only a sampler applies the adapter; the service's served-model check decides for the job's sampler.
    assert _training(model_name, EXPERT_LORA).to_wire()["training_config"]["peft_config"]["target_parameters"] == [
        "experts.w1",
        "experts.w2",
        "experts.w3",
    ]
    _validate_raw_sub_job_configs(_raw(model_name, EXPERT_LORA, "training"))


def test_an_unlisted_inkling_2_name_is_not_refused_by_the_client():
    # Not in INKLING2_SERVED_QUANTIZATION: the service, which knows how it serves the model, decides.
    unlisted = "test/Inkling-2-Small-Unlisted"
    assert client_peft.served_expert_precision(unlisted) is None
    _sampling(unlisted, EXPERT_LORA)
    _validate_raw_sub_job_configs(_raw(unlisted, EXPERT_LORA, "sampling"))


@pytest.mark.parametrize("model_name", [INKLING, INKLING_NVFP4])
def test_attention_only_inkling_lora_is_accepted(model_name):
    assert _sampling(model_name, ATTENTION_LORA).to_wire()["inference_config"]["peft_config"]["target_modules"] == [
        "wq_du",
        "wv_dv",
    ]
    _training(model_name, ATTENTION_LORA)
    _validate_raw_sub_job_configs(_raw(model_name, ATTENTION_LORA))


def test_bf16_inkling_expert_lora_is_accepted():
    peft = _sampling(INKLING_BF16, EXPERT_LORA).to_wire()["inference_config"]["peft_config"]
    assert peft["target_parameters"] == ["experts.w1", "experts.w2", "experts.w3"]
    _training(INKLING_BF16, EXPERT_LORA)
    _validate_raw_sub_job_configs(_raw(INKLING_BF16, EXPERT_LORA, "training"))


def test_qwen_lora_config_is_unchanged():
    qwen = {"peft_type": "Lora", "r": 16, "target_modules": ["q_proj"], "target_parameters": ["mlp.experts.w1"]}
    peft = _sampling("Qwen/Qwen3-VL-30B-A3B-Instruct", qwen).to_wire()["inference_config"]["peft_config"]
    assert peft == client_peft.normalize_lora_peft_config(qwen, location="sampling.extra.peft_config")
    body = _raw("Qwen/Qwen3-VL-30B-A3B-Instruct", qwen)
    _validate_raw_sub_job_configs(body)
    assert body[0]["inference_config"]["peft_config"] == peft


INKLING_LORA_FILES = [
    INKLING_DIR / context / f"h200-{kind}-lora.json"
    for context in ("standard", "long")
    for kind in ("training", "inference")
]


def _catalog_peft_configs(path):
    for sub_job in json.loads(path.read_text())["sub_job_configs"]:
        config = sub_job.get("training_config") or sub_job.get("inference_config") or {}
        if "peft_config" in config:
            yield sub_job["model_name"], config["peft_config"]


@pytest.mark.parametrize("path", INKLING_LORA_FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_catalog_inkling_lora_files_are_attention_only_and_accepted(path):
    # The MXFP8 sampler can't apply LoRA to its 8-bit experts, so these files keep only the attention targets.
    for _, peft in _catalog_peft_configs(path):
        assert client_peft.lora_expert_targets(peft) == []
        assert peft["target_modules"] == ["wq_du", "wv_dv"]
        assert (peft["r"], peft["lora_alpha"]) == (16, 32)
    _validate_raw_sub_job_configs(json.loads(path.read_text())["sub_job_configs"])


def test_no_catalog_lora_file_targets_8bit_served_experts():
    # Keyed on served_expert_precision, not on the model family: an entry whose sampler serves its experts in
    # BF16 may list expert targets.
    checked = set()
    for path in sorted((REPO_ROOT / "model-catalog" / "models").glob("*/*/*-lora.json")):
        for model_name, peft in _catalog_peft_configs(path):
            precision = client_peft.served_expert_precision(model_name)
            if precision is not None:
                checked.add(path)
                assert client_peft.lora_expert_targets(peft) == [], f"{path} puts LoRA on {precision} experts"
    assert set(INKLING_LORA_FILES) <= checked


EXPERT_SUFFIXES = (["w1", "w2", "w3"], ["mlp.experts.w2"], ["layers.3.mlp.experts.w1"], ["model.layers.0.mlp.experts.w3"])


@pytest.mark.parametrize("targets", EXPERT_SUFFIXES, ids=lambda targets: targets[0])
def test_expert_parameters_targeted_by_suffix_are_refused(targets):
    """PEFT takes a target_parameters entry that ends a parameter's name after a dot, so ``w1`` alone attaches to
    every model.layers.<i>.mlp.experts.w1: refused like ``experts.w1``, typed or raw."""
    peft = {**ATTENTION_LORA, "target_parameters": targets}
    with pytest.raises(ValidationError, match="BF16-served experts"):
        _sampling(INKLING, peft)
    with pytest.raises(ValueError, match="BF16-served experts"):
        _validate_raw_sub_job_configs(_raw(INKLING, peft, "sampling"))


@pytest.mark.parametrize("target", ["mlp.w1", "layers.3.w1", "w4", "wq_du"])
def test_names_that_end_no_expert_parameter_are_not_expert_targets(target):
    assert client_peft.lora_expert_targets({"target_parameters": [target]}) == []


def test_expert_lora_on_the_released_inkling_2_small_is_refused():
    """The released checkpoint's config.json declares ModelOpt NVFP4 (its experts are NVFP4 and MXFP8)."""
    model_name = "thinkingmachines/Inkling-2-Small"
    assert client_peft.served_expert_precision(model_name) == "NVFP4"
    with pytest.raises(ValidationError, match=rf"{model_name}.*NVFP4"):
        _sampling(model_name, EXPERT_LORA)

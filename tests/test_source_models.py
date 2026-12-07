import pytest

from cortex_training import SubJobConfig, create_job_body_from_job
from cortex_training.client.core import _validate_raw_sub_job_configs


SOURCES = [
    {"role": "primary", "registry_model": {"name": "DB.SCHEMA.MODEL", "version": "V1"}},
    {"role": "draft", "external_stage_path": "@DB.SCHEMA.STAGE/draft/"},
]


def test_registry_sources_are_forwarded_without_adding_legacy_source():
    cfg = SubJobConfig.sampling_job("base-model", max_seq_len=128, n_gpus=1, source_models=SOURCES)
    cfg.validate()
    body = cfg.to_wire()
    assert body["source_models"] == SOURCES
    assert "source_checkpoint_info" not in body
    _validate_raw_sub_job_configs([body])
    assert body["source_models"] == SOURCES


def test_conflicting_source_fields_are_refused_before_submission():
    with pytest.raises(ValueError, match="mutually exclusive"):
        SubJobConfig.sampling_job(
            "base-model", max_seq_len=128, n_gpus=1,
            source_models=SOURCES, source_checkpoint_info={"checkpoint_id": "cp_1"},
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        _validate_raw_sub_job_configs([{"source_models": SOURCES, "source_checkpoint_info": {}}])


def test_training_checkpoint_lists_and_legacy_wire_shape():
    sources = [{"role": "primary", "checkpoint_id": "cp_1", "source_job_id": "training-job"}]
    cfg = SubJobConfig.training_job(
        "base-model", optimizer={"name": "AdamW", "lr": 0.001}, max_seq_len=128,
        train_batch_size=1, n_gpus=1, source_models=sources,
    )
    assert cfg.to_wire()["source_models"] == sources
    legacy = SubJobConfig.sampling_job("base-model", max_seq_len=128, n_gpus=1)
    assert "source_models" not in legacy.to_wire()


def test_relaunch_requires_refilling_registry_names_and_external_paths():
    sources = [
        {"role": "primary", "model_registry": {"full": {"weights_path": "weights/"}}},
        {"role": "draft", "is_external": True},
        {"role": "other", "checkpoint_id": "cp_1", "source_job_id": "training-job"},
    ]
    record = {"hardware": "H200", "sub_jobs": [{"job_type": "sampling", "model_name": "base-model", "source_models": sources}]}
    body = create_job_body_from_job(record)
    copied = body["sub_job_configs"][0]["source_models"]
    assert copied == [
        {"role": "primary", "registry_model": {"name": None, "version": None}},
        {"role": "draft", "external_stage_path": None},
        sources[2],
    ]
    assert "model_registry" in record["sub_jobs"][0]["source_models"][0]

# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for dual-path ``source_checkpoint_info`` (legacy) and ``source_models`` support."""

from __future__ import annotations

import copy
import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cortex_training import CortexTrainingClient, SubJobConfig, create_job_body_from_job
from cortex_training.cli.commands import main as cli_main
from recipes.inference import endpoint as inference_endpoint
from recipes.utils import build_job, source_checkpoint_info, source_model_entry

REPO_ROOT = Path(__file__).resolve().parents[1]


def _import_dflash2_evaluate():
    try:
        return importlib.import_module("recipes.dflash2.evaluate")
    except ModuleNotFoundError as exc:
        if exc.name != "chz":
            raise
        stub = types.ModuleType("chz")
        stub.chz = lambda cls: cls  # type: ignore[attr-defined]
        stub.nested_entrypoint = lambda fn: fn  # type: ignore[attr-defined]
        sys.modules["chz"] = stub
        try:
            return importlib.import_module("recipes.dflash2.evaluate")
        finally:
            sys.modules.pop("chz", None)


def _make_stub_client() -> tuple[CortexTrainingClient, MagicMock]:
    client = CortexTrainingClient(base_url="http://test.local", database="DB", schema="SCH")
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"job_id": "job-123"}
    resp.text = '{"job_id": "job-123"}'
    resp.raise_for_status = MagicMock()
    client._session = MagicMock()
    client._session.post.return_value = resp
    return client, client._session.post


# ── Typed SubJobConfig & raw body validation ─────────────────────────────


class TestTypedSubJobConfigSourceModels:
    def test_legacy_sampling_unchanged_without_source_models(self):
        sub = SubJobConfig.sampling_job(
            model_name="Qwen/Qwen3-8B",
            max_seq_len=4096,
            n_gpus=2,
            extra_sampling={
                "vllm_config": {
                    "speculative_config": {
                        "method": "dflash",
                        "num_speculative_tokens": 15,
                        "from_source_checkpoint": True,
                    }
                }
            },
            source_checkpoint_info={"source_job_id": "job-draft", "checkpoint_id": "cp_1"},
        )
        wire = sub.to_wire()
        assert "source_models" not in wire
        assert wire["source_checkpoint_info"] == {"source_job_id": "job-draft", "checkpoint_id": "cp_1"}
        assert wire["inference_config"]["vllm_config"]["speculative_config"]["from_source_checkpoint"] is True

    def test_legacy_training_unchanged_without_source_models(self):
        sub = SubJobConfig.training_job(
            model_name="Qwen/Qwen3-0.6B",
            optimizer={"name": "AdamW", "lr": 1e-5},
            max_seq_len=128,
            train_batch_size=1,
            n_gpus=1,
            source_checkpoint_info={"external_stage_path": "@DB.SCH.STG/weights"},
        )
        wire = sub.to_wire()
        assert "source_models" not in wire
        assert wire["source_checkpoint_info"] == {"external_stage_path": "@DB.SCH.STG/weights"}

    def test_sampling_with_primary_and_draft_source_models(self):
        sources = [
            {"role": "primary", "source_job_id": "job-1", "checkpoint_id": "cp_100"},
            {"role": "draft", "external_stage_path": "@DB.SCH.STG/dflash"},
        ]
        sub = SubJobConfig.sampling_job(
            model_name="Qwen/Qwen3.6-35B-A3B",
            max_seq_len=4096,
            n_gpus=8,
            extra_sampling={"vllm_config": {"speculative_config": {"method": "dflash", "num_speculative_tokens": 15}}},
            source_models=sources,
        )
        wire = sub.to_wire()
        assert wire["source_models"] == sources
        assert "source_checkpoint_info" not in wire

    def test_training_with_primary_source_model(self):
        sources = [{"role": "primary", "external_stage_path": "@DB.SCH.STG/weights"}]
        sub = SubJobConfig.training_job(
            model_name="Qwen/Qwen3-0.6B",
            optimizer={"name": "AdamW", "lr": 1e-5},
            max_seq_len=128,
            train_batch_size=1,
            n_gpus=1,
            source_models=sources,
        )
        wire = sub.to_wire()
        assert wire["source_models"] == sources
        assert "source_checkpoint_info" not in wire

    def test_rejects_both_source_models_and_source_checkpoint_info(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            SubJobConfig.sampling_job(
                model_name="Qwen/Qwen3-8B",
                max_seq_len=4096,
                n_gpus=1,
                source_checkpoint_info={"source_job_id": "job-1", "checkpoint_id": "cp_1"},
                source_models=[{"role": "primary", "source_job_id": "job-1", "checkpoint_id": "cp_1"}],
            )

    def test_rejects_from_source_checkpoint_in_vllm_speculative_config(self):
        with pytest.raises(ValueError, match="from_source_checkpoint"):
            SubJobConfig.sampling_job(
                model_name="Qwen/Qwen3-8B",
                max_seq_len=4096,
                n_gpus=1,
                extra_sampling={
                    "vllm_config": {
                        "speculative_config": {
                            "method": "dflash",
                            "num_speculative_tokens": 15,
                            "from_source_checkpoint": True,
                        }
                    }
                },
                source_models=[{"role": "draft", "source_job_id": "job-1", "checkpoint_id": "cp_1"}],
            )

    def test_rejects_from_source_checkpoint_in_extra_engine_kwargs(self):
        with pytest.raises(ValueError, match="from_source_checkpoint"):
            SubJobConfig.sampling_job(
                model_name="Qwen/Qwen3-8B",
                max_seq_len=4096,
                n_gpus=1,
                extra_sampling={
                    "vllm_config": {
                        "extra_engine_kwargs": {
                            "speculative_config": {
                                "method": "dflash",
                                "num_speculative_tokens": 15,
                                "from_source_checkpoint": True,
                            }
                        }
                    }
                },
                source_models=[{"role": "draft", "source_job_id": "job-1", "checkpoint_id": "cp_1"}],
            )

    @pytest.mark.parametrize(
        "bad_sources, pattern",
        [
            ([], "non-empty list"),
            ([{"source_job_id": "j", "checkpoint_id": "cp"}], "role must be a non-empty"),
            ([{"role": " primary ", "source_job_id": "j", "checkpoint_id": "cp"}], "whitespace"),
            ([{"role": "a" * 65, "source_job_id": "j", "checkpoint_id": "cp"}], "at most 64"),
            (
                [
                    {"role": "primary", "source_job_id": "j1", "checkpoint_id": "cp1"},
                    {"role": "primary", "source_job_id": "j2", "checkpoint_id": "cp2"},
                ],
                "duplicate role",
            ),
            ([{"role": "primary", "source_job_id": " j1", "checkpoint_id": "cp1"}], "whitespace"),
            ([{"role": "primary", "source_job_id": "j1", "checkpoint_id": "cp1 "}], "whitespace"),
        ],
    )
    def test_rejects_invalid_source_models(self, bad_sources, pattern):
        with pytest.raises(ValueError, match=pattern):
            SubJobConfig.sampling_job(
                model_name="Qwen/Qwen3-8B",
                max_seq_len=4096,
                n_gpus=1,
                source_models=bad_sources,
            )


class TestRawBodyValidation:
    def test_create_job_from_body_accepts_source_models(self):
        client, mock_post = _make_stub_client()
        body = {
            "sub_job_configs": [
                {
                    "job_type": "sampling",
                    "model_name": "Qwen/Qwen3-8B",
                    "inference_config": {
                        "max_seq_len": 4096,
                        "n_gpus": 2,
                        "vllm_config": {"speculative_config": {"method": "dflash", "num_speculative_tokens": 15}},
                    },
                    "source_models": [
                        {"role": "primary", "source_job_id": "j1", "checkpoint_id": "cp_1"},
                        {"role": "draft", "external_stage_path": "@DB.SCH.STG/dflash"},
                    ],
                }
            ]
        }
        assert client.create_job_from_body(body) == {"job_id": "job-123"}
        mock_post.assert_called_once()

    def test_create_job_from_body_rejects_source_models_plus_legacy(self):
        client, mock_post = _make_stub_client()
        body = {
            "sub_job_configs": [
                {
                    "job_type": "sampling",
                    "model_name": "Qwen/Qwen3-8B",
                    "inference_config": {"max_seq_len": 4096, "n_gpus": 1},
                    "source_checkpoint_info": {"source_job_id": "j1", "checkpoint_id": "cp_1"},
                    "source_models": [{"role": "draft", "external_stage_path": "@DB.SCH.STG/dflash"}],
                }
            ]
        }
        with pytest.raises(ValueError, match="mutually exclusive"):
            client.create_job_from_body(body)
        mock_post.assert_not_called()

    def test_create_job_from_body_rejects_from_source_checkpoint_with_source_models(self):
        client, mock_post = _make_stub_client()
        body = {
            "sub_job_configs": [
                {
                    "job_type": "sampling",
                    "model_name": "Qwen/Qwen3-8B",
                    "inference_config": {
                        "max_seq_len": 4096,
                        "n_gpus": 1,
                        "vllm_config": {
                            "speculative_config": {
                                "method": "dflash",
                                "num_speculative_tokens": 15,
                                "from_source_checkpoint": True,
                            }
                        },
                    },
                    "source_models": [{"role": "draft", "source_job_id": "j1", "checkpoint_id": "cp_1"}],
                }
            ]
        }
        with pytest.raises(ValueError, match="from_source_checkpoint"):
            client.create_job_from_body(body)
        mock_post.assert_not_called()


# ── create_job_body_from_job relaunch handling ───────────────────────────


class TestRelaunchBodySourceModels:
    def test_legacy_job_record_unchanged(self):
        job = {
            "job_id": "job-legacy",
            "hardware": "H200",
            "sub_jobs": [
                {
                    "sub_job_id": "sj-1",
                    "status": "running",
                    "job_type": "sampling",
                    "model_name": "Qwen/Qwen3-8B",
                    "inference_config": {"max_seq_len": 4096, "n_gpus": 2},
                    "source_checkpoint_info": {"checkpoint_id": "", "is_external": True},
                    "source_models": [],
                }
            ],
        }
        body = create_job_body_from_job(job)
        sub = body["sub_job_configs"][0]
        assert "source_models" not in sub
        assert sub["source_checkpoint_info"] == {"external_stage_path": None}

    def test_source_models_relaunch_clears_echoed_legacy_and_redacts_external(self):
        job = {
            "job_id": "job-sm",
            "hardware": "H200",
            "sub_jobs": [
                {
                    "sub_job_id": "sj-1",
                    "status": "running",
                    "job_type": "sampling",
                    "model_name": "Qwen/Qwen3.6-35B-A3B",
                    "inference_config": {
                        "max_seq_len": 4096,
                        "n_gpus": 8,
                        "vllm_config": {"speculative_config": {"method": "dflash", "num_speculative_tokens": 15}},
                    },
                    # Server may echo primary in source_checkpoint_info alongside source_models.
                    "source_checkpoint_info": {
                        "source_job_id": "job-train",
                        "checkpoint_id": "cp_100",
                        "is_external": False,
                    },
                    "source_models": [
                        {
                            "role": "primary",
                            "source_job_id": "job-train",
                            "checkpoint_id": "cp_100",
                            "is_external": False,
                        },
                        {
                            "role": "draft",
                            "checkpoint_id": "",
                            "is_external": True,
                        },
                    ],
                }
            ],
        }
        body = create_job_body_from_job(job)
        sub = body["sub_job_configs"][0]
        assert sub["source_checkpoint_info"] is None
        assert sub["source_models"] == [
            {"role": "primary", "source_job_id": "job-train", "checkpoint_id": "cp_100"},
            {"role": "draft", "external_stage_path": None},
        ]

        # Filling in the redacted external_stage_path yields a body accepted by create_job_from_body.
        resubmit = copy.deepcopy(body)
        resubmit["sub_job_configs"][0]["source_models"][1]["external_stage_path"] = "@DB.SCH.STG/dflash"
        client, mock_post = _make_stub_client()
        client.create_job_from_body(resubmit)
        mock_post.assert_called_once()

    def test_source_models_relaunch_handles_model_registry_entry(self):
        job = {
            "job_id": "job-reg",
            "hardware": "H200",
            "sub_jobs": [
                {
                    "sub_job_id": "sj-1",
                    "status": "running",
                    "job_type": "sampling",
                    "model_name": "Qwen/Qwen3-8B",
                    "inference_config": {"max_seq_len": 4096, "n_gpus": 2},
                    "source_models": [
                        {"role": "primary", "model_registry": {"model_id": "m1"}},
                    ],
                }
            ],
        }
        body = create_job_body_from_job(job)
        sub = body["sub_job_configs"][0]
        assert sub["source_checkpoint_info"] is None
        assert sub["source_models"] == [
            {"role": "primary", "registry_model": {"name": None, "version": None}},
        ]


# ── Recipes dual-path helpers ────────────────────────────────────────────


class TestRecipeDualPath:
    def test_source_model_entry_validation(self):
        assert source_model_entry("primary", source_job_id="j1", checkpoint_id="cp_1") == {
            "role": "primary",
            "checkpoint_id": "cp_1",
            "source_job_id": "j1",
        }
        assert source_model_entry("draft", external_stage_path="@DB.SCH.STG/dflash") == {
            "role": "draft",
            "external_stage_path": "@DB.SCH.STG/dflash",
        }
        with pytest.raises(ValueError, match="role"):
            source_model_entry("", external_stage_path="@DB.SCH.STG/dflash")
        with pytest.raises(ValueError, match="cannot combine"):
            source_model_entry("primary", source_job_id="j1", checkpoint_id="cp_1", external_stage_path="@DB.SCH.STG/x")
        with pytest.raises(ValueError, match="requires"):
            source_model_entry("primary")

    def test_build_job_rejects_both_source_checkpoint_and_source_models(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            build_job(
                "inference",
                model="Qwen/Qwen3-8B",
                context="standard",
                source_checkpoint=source_checkpoint_info("j1", "cp_1"),
                source_models=[source_model_entry("primary", source_job_id="j1", checkpoint_id="cp_1")],
            )

    def test_build_job_training_attaches_source_models(self):
        body = build_job(
            "training",
            model="Qwen/Qwen3-8B",
            context="standard",
            source_models=[source_model_entry("primary", external_stage_path="@DB.SCH.STG/weights")],
        )
        training = next(s for s in body["sub_job_configs"] if s["job_type"] == "training")
        assert training["source_models"] == [{"role": "primary", "external_stage_path": "@DB.SCH.STG/weights"}]
        assert "source_checkpoint_info" not in training

    def test_inference_endpoint_legacy_checkpoint_default(self):
        body, source = inference_endpoint.inference_endpoint_body(
            model="Qwen/Qwen3-8B",
            context="standard",
            source_job_id="job-train",
            checkpoint_id="cp_42",
        )
        sampling = next(s for s in body["sub_job_configs"] if s["job_type"] == "sampling")
        assert source == {"source_job_id": "job-train", "checkpoint_id": "cp_42"}
        assert sampling["source_checkpoint_info"] == source
        assert "source_models" not in sampling

    def test_inference_endpoint_legacy_external_stage_default(self):
        body, source = inference_endpoint.inference_endpoint_body(
            model="Qwen/Qwen3-8B",
            context="standard",
            primary_stage_path="@DB.SCH.STG/weights",
        )
        sampling = next(s for s in body["sub_job_configs"] if s["job_type"] == "sampling")
        assert source == {"external_stage_path": "@DB.SCH.STG/weights"}
        assert sampling["source_checkpoint_info"] == source
        assert "source_models" not in sampling

    def test_inference_endpoint_source_models_primary_and_draft(self):
        body, source = inference_endpoint.inference_endpoint_body(
            model="Qwen/Qwen3-8B",
            context="standard",
            source_job_id="job-train",
            checkpoint_id="cp_42",
            draft_stage_path="@DB.SCH.STG/dflash",
            num_speculative_tokens=15,
        )
        sampling = next(s for s in body["sub_job_configs"] if s["job_type"] == "sampling")
        assert source is None
        assert "source_checkpoint_info" not in sampling
        assert sampling["source_models"] == [
            {"role": "primary", "source_job_id": "job-train", "checkpoint_id": "cp_42"},
            {"role": "draft", "external_stage_path": "@DB.SCH.STG/dflash"},
        ]
        spec = sampling["inference_config"]["vllm_config"]["speculative_config"]
        assert spec == {"method": "dflash", "num_speculative_tokens": 15}
        assert "from_source_checkpoint" not in spec

    def test_inference_endpoint_use_source_models_single_primary(self):
        body, source = inference_endpoint.inference_endpoint_body(
            model="Qwen/Qwen3-8B",
            context="standard",
            source_job_id="job-train",
            checkpoint_id="cp_42",
            use_source_models=True,
        )
        sampling = next(s for s in body["sub_job_configs"] if s["job_type"] == "sampling")
        assert source is None
        assert "source_checkpoint_info" not in sampling
        assert sampling["source_models"] == [
            {"role": "primary", "source_job_id": "job-train", "checkpoint_id": "cp_42"},
        ]

    def test_inference_endpoint_draft_requires_num_speculative_tokens(self):
        with pytest.raises(ValueError, match="num_speculative_tokens"):
            inference_endpoint.inference_endpoint_body(
                model="Qwen/Qwen3-8B",
                context="standard",
                draft_stage_path="@DB.SCH.STG/dflash",
            )

    def test_dflash2_evaluate_legacy_default(self):
        dflash2_evaluate = _import_dflash2_evaluate()
        body = dflash2_evaluate.endpoint_body(
            model="Qwen/Qwen3.5-4B",
            draft_job_id="job-draft",
            draft_checkpoint_id="cp_500",
            num_speculative_tokens=15,
        )
        sampling = next(s for s in body["sub_job_configs"] if s["job_type"] == "sampling")
        assert sampling["source_checkpoint_info"] == {"source_job_id": "job-draft", "checkpoint_id": "cp_500"}
        assert "source_models" not in sampling
        spec = sampling["inference_config"]["vllm_config"]["speculative_config"]
        assert spec["from_source_checkpoint"] is True
        assert spec["num_speculative_tokens"] == 15

    def test_dflash2_evaluate_source_models_primary_and_draft(self):
        dflash2_evaluate = _import_dflash2_evaluate()
        body = dflash2_evaluate.endpoint_body(
            model="Qwen/Qwen3.5-4B",
            primary_job_id="job-target",
            primary_checkpoint_id="cp_100",
            draft_job_id="job-draft",
            draft_checkpoint_id="cp_500",
            num_speculative_tokens=15,
        )
        sampling = next(s for s in body["sub_job_configs"] if s["job_type"] == "sampling")
        assert "source_checkpoint_info" not in sampling
        assert sampling["source_models"] == [
            {"role": "primary", "source_job_id": "job-target", "checkpoint_id": "cp_100"},
            {"role": "draft", "source_job_id": "job-draft", "checkpoint_id": "cp_500"},
        ]
        spec = sampling["inference_config"]["vllm_config"]["speculative_config"]
        assert "from_source_checkpoint" not in spec
        assert spec["method"] == "dflash"
        assert spec["num_speculative_tokens"] == 15

    def test_dflash2_evaluate_source_models_external_stage_draft(self):
        dflash2_evaluate = _import_dflash2_evaluate()
        body = dflash2_evaluate.endpoint_body(
            model="Qwen/Qwen3.5-4B",
            primary_stage_path="@DB.SCH.STG/target",
            draft_stage_path="@DB.SCH.STG/draft",
            num_speculative_tokens=15,
        )
        sampling = next(s for s in body["sub_job_configs"] if s["job_type"] == "sampling")
        assert "source_checkpoint_info" not in sampling
        assert sampling["source_models"] == [
            {"role": "primary", "external_stage_path": "@DB.SCH.STG/target"},
            {"role": "draft", "external_stage_path": "@DB.SCH.STG/draft"},
        ]
        assert "from_source_checkpoint" not in sampling["inference_config"]["vllm_config"]["speculative_config"]

    def test_dflash2_evaluate_draft_stage_requires_num_speculative_tokens(self):
        dflash2_evaluate = _import_dflash2_evaluate()
        with pytest.raises(ValueError, match="num_speculative_tokens"):
            dflash2_evaluate.evaluate_draft(
                MagicMock(),
                model="Qwen/Qwen3.5-4B",
                prompts="unused.jsonl",
                draft_stage_path="@DB.SCH.STG/draft",
            )


# ── Quickstart JSON & CLI dry-run ────────────────────────────────────────


class TestQuickstartAndCliDryRun:
    def test_source_models_quickstart_json_passes_dry_run_and_client(self, capsys):
        path = REPO_ROOT / "recipes" / "api_quickstart" / "source-models-sampling.json"
        body = json.loads(path.read_text(encoding="utf-8"))

        rc = cli_main(["submit", "--dry-run", str(path)])
        assert rc == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed["sub_job_configs"][0]["source_models"] == body["sub_job_configs"][0]["source_models"]

        client, mock_post = _make_stub_client()
        assert client.create_job_from_body(body) == {"job_id": "job-123"}
        mock_post.assert_called_once()

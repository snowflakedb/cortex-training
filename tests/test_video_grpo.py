# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Media prompts in the GRPO runner, and the synthetic video QA task."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from cortex_training.client import MEDIA_INPUT_ENV
from cortex_training.client.model_input import ModelInput
from recipes.utils import MediaPrompt
from recipes.utils import collate
from recipes.utils import media_batch_inputs
from recipes.utils import sequence_from_rollout

PLACEHOLDER = 18


def _video_prompt(tubelets: int = 1) -> MediaPrompt:
    return MediaPrompt(
        model_input=ModelInput.from_ints([1]),
        kind="video",
        media={
            "pixel_values_videos": torch.ones(tubelets * 4, 6),
            "video_grid_thw": torch.tensor([[tubelets, 2, 2]]),
        },
        token_id=PLACEHOLDER,
    )


def _batch(*rows: list[int]):
    kwargs, _ = collate([sequence_from_rollout(row, [7], advantage=0.0) for row in rows], pad_token_id=0, max_seq_len=64)
    return kwargs


class TestMediaBatchInputs:
    def test_rows_with_media_get_their_items_and_token_types(self):
        kwargs = _batch([1, PLACEHOLDER, 2], [3, 4], [5, PLACEHOLDER, PLACEHOLDER])
        first, second = _video_prompt(1), _video_prompt(2)

        out = media_batch_inputs(kwargs["input_ids"], [first, None, second])

        assert out["mm_token_type_ids"].tolist() == [[0, 2, 0, 0], [0, 0, 0, 0], [0, 2, 2, 0]]
        assert out["pixel_values_videos"].shape == (12, 6)
        assert out["video_grid_thw"].tolist() == [[1, 2, 2], [2, 2, 2]]
        assert out["video_row_ids"].tolist() == [0, 2]
        assert "pixel_values" not in out

    def test_every_row_needs_an_entry(self):
        kwargs = _batch([1, PLACEHOLDER], [2])
        with pytest.raises(ValueError, match="1 media entries for 2 rows"):
            media_batch_inputs(kwargs["input_ids"], [None])

    def test_a_media_prompt_names_a_known_kind_and_its_keys(self):
        with pytest.raises(ValueError, match="media kind"):
            MediaPrompt(ModelInput.from_ints([1]), "audio", {}, PLACEHOLDER)
        with pytest.raises(ValueError, match="video_grid_thw"):
            MediaPrompt(ModelInput.from_ints([1]), "video", {"pixel_values_videos": torch.ones(1)}, PLACEHOLDER)


class TestRunnerMediaPrompts:
    @pytest.fixture
    def runner(self):
        for dependency in ("chz", "datasets", "tinker_cookbook"):
            pytest.importorskip(dependency)
        from recipes.rl_quickstart import runner

        return runner

    def test_a_media_prompt_samples_its_model_input_and_trains_on_the_expansion(self, runner):
        prompt = _video_prompt()
        assert runner.generate_prompt(prompt) is prompt.model_input
        assert runner.rollout_prompt_tokens(prompt, {"prompt_token_ids": [1, PLACEHOLDER, PLACEHOLDER]}) == [
            1,
            PLACEHOLDER,
            PLACEHOLDER,
        ]

    def test_a_media_result_without_its_expansion_is_refused(self, runner):
        with pytest.raises(RuntimeError, match="prompt_token_ids"):
            runner.rollout_prompt_tokens(_video_prompt(), {"token_ids": [7]})

    def test_a_short_step_is_padded_from_spare_rollouts_that_carry_no_loss(self, runner):
        prompt = _video_prompt()
        datums = [sequence_from_rollout([1, PLACEHOLDER], [7, 8], advantage=0.5)]
        media, sample_ids = [prompt], ["kept"]
        spare = [
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare-0"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": []}, "spare-empty"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9, 9]}, "spare-1"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare-2"),
        ]

        assert runner.pad_to_data_parallel(datums, media, sample_ids, spare, dp_size=3) == 2

        assert sample_ids == ["kept", "spare-0", "spare-1"]
        assert [d.advantage for d in datums] == [0.5, 0.0, 0.0]
        assert all(weight == 0.0 for d in datums[1:] for weight in d.loss_mask)
        assert datums[2].input_ids == [1, PLACEHOLDER, 9, 9] and media == [prompt] * 3

    def test_an_empty_or_full_step_gets_no_padding(self, runner):
        spare = [(_video_prompt(), {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare")]
        assert runner.pad_to_data_parallel([], [], [], spare, dp_size=8) == 0
        full = [sequence_from_rollout([1], [2], advantage=1.0)] * 2
        assert runner.pad_to_data_parallel(list(full), [None] * 2, ["a", "b"], spare, dp_size=2) == 0

    def test_token_prompts_pass_through(self, runner):
        assert runner.generate_prompt([1, 2]) == [1, 2]
        assert runner.rollout_prompt_tokens([1, 2], {"prompt_token_ids": [9]}) == [1, 2]


@pytest.fixture
def video_task_module():
    pytest.importorskip("av")
    from recipes.rl_quickstart.video_grpo import task

    return task


class _StubProcessor:
    """Nemotron-H Omni's processor shape: '<video>' in the chat text, frames paired into 5-D tubelets."""

    video_token = "<video>"
    image_token_id = PLACEHOLDER
    video_processor = SimpleNamespace(patch_size=2)

    def __init__(self, tubelets: torch.Tensor):
        self.tubelets = tubelets
        self.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [ord(c) for c in text], decode=str)

    def apply_chat_template(self, messages, **_):
        return "user:<video>" + messages[0]["content"][1]["text"] + " assistant:"

    def __call__(self, text, videos, return_tensors):
        return {"pixel_values_videos": self.tubelets[None]}


class TestVideoQATask:
    def test_it_needs_the_media_input_opt_in(self, video_task_module, monkeypatch):
        monkeypatch.delenv(MEDIA_INPUT_ENV, raising=False)
        with pytest.raises(RuntimeError, match=MEDIA_INPUT_ENV):
            video_task_module.VideoQATask(model="m")

    def test_answers_are_the_first_word_with_counts_as_digits(self, video_task_module):
        given = video_task_module.given_answer
        assert [given(r) for r in ["Left.", " up", "<think>hmm</think>Two", "3 squares", "Green!", ""]] == [
            "left",
            "up",
            "2",
            "3",
            "green",
            "",
        ]
        assert video_task_module.score_response("Blue", "blue") == (1.0, {"correct": 1.0})

    @pytest.mark.parametrize("direction", ["left", "right", "up", "down"])
    def test_clips_move_the_way_their_answer_says(self, video_task_module, direction):
        import numpy as np

        frames = video_task_module.sampled_frames(
            video_task_module.render_clip("red", 2, direction, random.Random(0))
        )

        def centre(frame):
            ys, xs = np.nonzero(np.abs(frame.astype(int) - 128).sum(-1) > 60)
            return xs.mean(), ys.mean()

        (x0, y0), (x1, y1) = centre(frames[0]), centre(frames[-1])
        moved = {"right": x1 - x0, "left": x0 - x1, "down": y1 - y0, "up": y0 - y1}
        assert frames.shape[0] == video_task_module.SAMPLER_FRAMES
        assert max(moved, key=moved.get) == direction

    def test_build_prompt_cuts_tubelets_into_row_major_patches(self, video_task_module, monkeypatch):
        monkeypatch.setenv(MEDIA_INPUT_ENV, "1")
        tubelets = torch.arange(2 * 6 * 4 * 6, dtype=torch.float32).reshape(2, 6, 4, 6)
        task = video_task_module.VideoQATask(model="m")
        task.__dict__["processor"] = _StubProcessor(tubelets)
        problem = video_task_module.VideoProblem(
            kind="color", question="Q?", answer="red", mp4=video_task_module.render_clip("red", 1, "left", random.Random(0))
        )

        prompt = task.build_prompt(problem, renderer=None)

        assert prompt.kind == "video" and prompt.token_id == PLACEHOLDER
        assert prompt.media["video_grid_thw"].tolist() == [[2, 2, 3]]
        rows = prompt.media["pixel_values_videos"].float()
        for t in range(2):
            for h in range(2):
                for w in range(3):
                    patch = tubelets[t, :, 2 * h : 2 * h + 2, 2 * w : 2 * w + 2].reshape(-1)
                    assert torch.equal(rows[(t * 2 + h) * 3 + w], patch.to(torch.bfloat16).float())
        before, video, after = prompt.model_input.chunks
        assert "".join(map(chr, before.tokens)) == "user:" and video.data == problem.mp4
        assert "".join(map(chr, after.tokens)) == "Q? assistant:"

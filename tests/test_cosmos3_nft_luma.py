"""The per-caption luma target reward (``reward=luma_rel``) of the Cosmos3-Nano DiffusionNFT recipe.

The reward is checked on its own (target set once and frozen, the cap, monotone below the target), on real MP4s
decoded with PyAV (the guard stats), and in the text-to-video loop against the fake client of
``tests/test_cosmos3_nft.py``; the default ``compressibility`` path is checked to be unchanged.
"""

from __future__ import annotations

import importlib
import io
import json

import pytest
import torch

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")
pytest.importorskip("chz")
pytest.importorskip("tinker_cookbook")

nft = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.nft")
t2v = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.train_t2v")
t2i = importlib.import_module("recipes.rl_quickstart.cosmos3_nft.train_t2i")
base = importlib.import_module("tests.test_cosmos3_nft")
utils = importlib.import_module("recipes.utils")


def gray_frames(levels, height=32, width=48):
    """``[T, H, W, 3]`` uint8 frames, frame ``t`` a flat gray at ``levels[t]``."""
    return np.stack([np.full((height, width, 3), level, dtype=np.uint8) for level in levels])


def encode_mp4(frames) -> bytes:
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=16)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        for array in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


# ─── The reward on its own ───────────────────────────────────────────────────


def test_a_captions_target_is_set_by_its_first_group_and_then_frozen():
    reward = nft.LumaTargetReward()
    first = reward.rewards_from_lumas("a red kite", [0.40, 0.50])
    assert reward.targets == {"a red kite": pytest.approx(0.55)}
    assert first == pytest.approx([-0.15, -0.05])
    # A later, brighter group is scored against the same target; the target does not move.
    later = reward.rewards_from_lumas("a red kite", [0.70, 0.80])
    assert reward.targets == {"a red kite": pytest.approx(0.55)}
    assert later == pytest.approx([-0.15, -0.25])
    # Another caption gets its own target.
    reward.rewards_from_lumas("rain", [0.20, 0.30])
    assert reward.targets == {"a red kite": pytest.approx(0.55), "rain": pytest.approx(0.35)}


def test_on_target_is_called_once_per_caption():
    seen = []
    reward = nft.LumaTargetReward(on_target=lambda caption, target: seen.append((caption, target)))
    for lumas in ([0.4, 0.5], [0.6, 0.7], [0.1, 0.2]):
        reward.rewards_from_lumas("waves", lumas)
    assert seen == [("waves", pytest.approx(0.55))]


def test_the_target_is_capped():
    assert nft.luma_target([0.80, 0.82]) == pytest.approx(0.85)
    assert nft.luma_target([0.95]) == pytest.approx(0.85)
    assert nft.luma_target([0.50]) == pytest.approx(0.60)
    reward = nft.LumaTargetReward()
    reward.rewards_from_lumas("snow", [0.9, 0.9])
    assert reward.targets["snow"] == pytest.approx(nft.LUMA_TARGET_CAP)
    assert (nft.LUMA_TARGET_DELTA, nft.LUMA_TARGET_CAP) == (0.10, 0.85)


def test_the_reward_is_monotone_in_luma_below_the_target():
    reward = nft.LumaTargetReward()
    reward.rewards_from_lumas("dusk", [0.30, 0.40])  # target 0.45
    lumas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.44]
    values = reward.rewards_from_lumas("dusk", lumas)
    assert all(low < high for low, high in zip(values, values[1:]))
    # Past the target it falls again: no run-away to white.
    assert reward.rewards_from_lumas("dusk", [0.45, 0.55, 0.65]) == pytest.approx([0.0, -0.10, -0.20])


def test_bad_lumas_and_settings_are_refused():
    with pytest.raises(ValueError, match="finite"):
        nft.luma_target([])
    with pytest.raises(ValueError, match="finite"):
        nft.luma_target([float("nan")])
    with pytest.raises(ValueError, match="cap"):
        nft.LumaTargetReward(cap=1.5)
    with pytest.raises(ValueError, match="delta"):
        nft.LumaTargetReward(delta=float("inf"))


def test_a_single_clip_needs_its_captions_target():
    reward = nft.LumaTargetReward()
    data = encode_mp4(gray_frames([128] * 4))
    with pytest.raises(ValueError, match="no luma target"):
        reward("rain", data)
    reward.rewards_from_lumas("rain", [0.40])
    assert reward("rain", data) == pytest.approx(-abs(128 / 255 - 0.50), abs=0.02)


# ─── Decoding and the guard stats ────────────────────────────────────────────


def test_clip_stats_on_known_frames():
    static = gray_frames([100] * 3)
    stats = nft.clip_stats(static, b"x" * 2500)
    assert stats["motion"] == 0.0 and stats["frame_var"] == 0.0 and stats["clamped"] == 0.0
    assert stats["luma"] == pytest.approx(100 / 255, abs=1e-6)
    assert stats["kB"] == pytest.approx(2.5)
    # Black then white: every value is clamped, and consecutive frames differ by 1.
    flicker = gray_frames([0, 255, 0])
    stats = nft.clip_stats(flicker, b"")
    assert stats["motion"] == pytest.approx(1.0) and stats["clamped"] == pytest.approx(1.0)
    # Half black, half white in one frame: variance 0.25 (values in [0, 1]).
    half = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    half[:, :2] = 255
    assert nft.clip_stats(half, b"")["frame_var"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="uint8"):
        nft.clip_stats(np.zeros((2, 4, 4), dtype=np.uint8), b"")


def test_score_group_decodes_each_file_once_into_rewards_and_stats():
    files = [encode_mp4(gray_frames([level] * 4)) for level in (100, 110, 120, 130)]
    rewards, stats = nft.LumaTargetReward().score_group("rain", files)
    lumas = [row["luma"] for row in stats]
    for luma, level in zip(lumas, (100, 110, 120, 130)):
        assert luma == pytest.approx(level / 255, abs=0.02)
    assert [row["kB"] for row in stats] == [len(data) / 1000.0 for data in files]
    assert all(row["motion"] < 0.01 for row in stats)
    # All four are below the target (their mean + 0.10), so the brighter the clip, the higher its reward.
    assert rewards == sorted(rewards)
    assert set(stats[0]) == set(nft.CLIP_METRICS)


# ─── The default path is unchanged ───────────────────────────────────────────


def test_compressibility_stays_the_default_and_is_minus_the_kb():
    assert t2v.Config(prompts_file="p.jsonl").reward == "compressibility"
    reward = nft.load_reward("compressibility")
    assert reward is nft.compressibility_reward
    assert not nft.is_group_reward(reward)
    assert reward("any", b"\x00" * 4321) == pytest.approx(-4.321)
    assert nft.is_group_reward(nft.load_reward("luma_rel"))
    with pytest.raises(ValueError, match="luma_rel"):
        nft.load_reward("no_such_reward")


def test_luma_rel_without_pyav_is_refused_when_it_is_loaded(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "av", None)  # PyAV not installed: `import av` raises ImportError
    with pytest.raises(ImportError, match="reward 'luma_rel' needs the av package"):
        nft.load_reward("luma_rel")


def test_a_compressibility_run_writes_no_clip_files_or_metrics(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"prompt": text}) + "\n" for text in ("waves at dusk", "a red kite")))
    logged = capture_metrics(monkeypatch)
    base.run(monkeypatch, tmp_path, str(prompts), max_steps=1)
    assert not (tmp_path / "logs" / nft.CLIPS_FILE).exists()
    assert not (tmp_path / "logs" / nft.LUMA_TARGETS_FILE).exists()
    assert not any(key.startswith("clip/") for key in logged[0])


# ─── The loop with reward=luma_rel ───────────────────────────────────────────

LEVELS = (100, 110, 120, 130)  # gray level of rollout index % 4


class VideoClient(base.FakeClient):
    """The fake client, but every rollout is a real MP4 of a flat gray; within a group of 4 the clips brighten."""

    def generate(self, job_id, prompts, sampling_params=None, sub_job_id=None, **kwargs):
        assert not kwargs
        self.calls.append(("generate", job_id, sub_job_id))
        self.generates.append({"prompts": list(prompts), "sampling_params": sampling_params})
        results = []
        for index, params in enumerate(sampling_params):
            data = encode_mp4(gray_frames([LEVELS[index % 4]] * 3))
            media = [{"type": "video", "format": "mp4", "data": torch.frombuffer(bytearray(data), dtype=torch.uint8)}]
            results.append({"text": "", "token_ids": [], "finish_reason": "stop", "media": media, "settings": params})
        return self._request({"results": results})


def capture_metrics(monkeypatch):
    logged: list[dict] = []

    class Logger:
        def log_metrics(self, metrics, step=0, **kwargs):
            logged.append(dict(metrics))

        def close(self):
            pass

    monkeypatch.setattr(nft, "setup_logging", lambda config, **kwargs: Logger())
    return logged


def run_luma(monkeypatch, tmp_path, prompts, **settings):
    client = VideoClient()
    monkeypatch.setattr(utils, "make_client", lambda config, connection=None, **kw: client)
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: base.FakeTokenizer())
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"prompt": text}) + "\n" for text in prompts))
    config = t2v.Config(prompts_file=str(path), log_path=str(tmp_path / "logs"), reward="luma_rel", **settings)
    t2v.main(config)
    return client


def test_a_luma_rel_run_scores_groups_freezes_targets_and_logs_every_clip(monkeypatch, tmp_path):
    logged = capture_metrics(monkeypatch)
    prompts = ("waves at dusk", "a red kite")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / nft.CLIPS_FILE).write_text('{"step": 0, "caption": "an earlier run"}\n')  # a reused log_path
    client = run_luma(monkeypatch, tmp_path, prompts, max_steps=3)

    # Each caption's target: its first group's mean luma + 0.10, frozen and written once.
    targets = json.loads((logs / nft.LUMA_TARGETS_FILE).read_text())
    assert set(targets) == set(prompts)
    expected_target = sum(LEVELS) / len(LEVELS) / 255 + 0.10
    for target in targets.values():
        assert target == pytest.approx(expected_target, abs=0.02)

    # This run's clips only: the earlier run's row is gone.
    rows = [json.loads(line) for line in (logs / nft.CLIPS_FILE).read_text().splitlines()]
    assert len(rows) == 3 * 8 and {row["caption"] for row in rows} == set(prompts)
    for row in rows:
        assert set(nft.CLIP_METRICS) <= set(row)
        assert row["target"] == targets[row["caption"]]
        assert row["reward"] == pytest.approx(-abs(row["luma"] - row["target"]))
    # Every step's metrics carry the guard stats' means.
    assert len(logged) == 3
    for metrics in logged:
        for name in nft.CLIP_METRICS:
            assert f"clip/{name}" in metrics
        assert metrics["clip/motion"] < 0.01

    # All clips sit below the target, so within each group the advantages rise with luma.
    for frame in client.frames:
        for group in frame["kwargs"]["advantages"].view(2, 4):
            assert group.tolist() == sorted(group.tolist()) and group[0] < 0 < group[-1]


def test_luma_rel_is_refused_for_text_to_image(monkeypatch, tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text(json.dumps({"prompt": "a red kite"}) + "\n")
    monkeypatch.setattr(nft, "load_tokenizer", lambda model, cache_dir=None: base.FakeTokenizer())
    monkeypatch.setattr(utils, "make_client", lambda *a, **k: pytest.fail("no job for a refused reward"))
    config = t2i.Config(prompts_file=str(path), log_path=str(tmp_path / "logs"), reward="luma_rel")
    with pytest.raises(ValueError, match="text-to-video only"):
        t2i.main(config)


def test_a_group_must_hold_one_caption():
    with pytest.raises(ValueError, match="one caption"):
        nft.score_groups(nft.LumaTargetReward(), ["a", "b"], [b"", b""], 2)

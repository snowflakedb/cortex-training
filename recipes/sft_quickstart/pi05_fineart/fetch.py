# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Download the named FineART episodes from the Hugging Face Hub: their rows, their videos and the metadata.

Nothing else is downloaded. FineART's data parquet files hold about 192 episodes each, one row group per
episode, so the rows of an episode are read from the Hub by range requests (the file's footer, then the
episode's row groups) and written to a local data file of the same name holding only the rows fetched so
far. Each episode has its own video file per camera; only the cameras the recipe reads are fetched.

The plan (every file and its bytes) is computed before anything is written, and a plan over ``max_bytes`` is
refused (the range reads can transfer up to a read-ahead block more per data file than the plan counts).
``dry_run=true`` logs the plan and stops. A finished fetch appends what it wrote to the copy's
``MANIFEST.md``.

    python -m recipes.sft_quickstart.pi05_fineart.fetch root=~/data/fineart split=heldout limit=20 \\
        max_bytes=2e9 dry_run=true
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import chz
import numpy as np
from recipes.sft_quickstart.pi05_fineart.data import FINEART_CAMERAS
from recipes.sft_quickstart.pi05_fineart.data import LICENSE
from recipes.sft_quickstart.pi05_fineart.data import REPO_ID
from recipes.sft_quickstart.pi05_fineart.data import REVISION
from recipes.sft_quickstart.pi05_fineart.data import parse_episodes

logger = logging.getLogger(__name__)

# The metadata the recipe reads: the layout, statistics, tasks, per-episode index and the idle-free segments.
META_FILES = (
    "README.md",
    "meta/info.json",
    "meta/stats.json",
    "meta/tasks.parquet",
    "meta/episodes/chunk-000/file-000.parquet",
    "meta/sampling/sampling_index.npz",
)
# Parquet's footer: the metadata, its 4-byte length and the 4-byte magic.
FOOTER_TAIL = 8


@chz.chz
class Config:
    # The local copy; created if missing.
    root: str = "~/data/fineart"
    # The episodes: the fixed split (train or heldout), or episodes= (comma-separated indices).
    split: str = "heldout"
    episodes: str | None = None
    # Only the first N of them, taken one task at a time; None is all.
    limit: int | None = None
    # The camera features to download (comma-separated).
    cameras: str = ",".join(FINEART_CAMERAS)
    # Refuse a plan over this many bytes.
    max_bytes: float = 5e9
    dry_run: bool = False
    revision: str = REVISION


@dataclass
class Plan:
    """What a fetch downloads: each file with its bytes; ``row_groups`` per data file."""

    meta: dict[str, int] = field(default_factory=dict)
    videos: dict[str, int] = field(default_factory=dict)
    # data file -> {"footer": bytes, "row_groups": {row group: (episode, bytes)}}
    data: dict[str, dict[str, Any]] = field(default_factory=dict)
    episodes: list[int] = field(default_factory=list)

    @property
    def data_bytes(self) -> int:
        return sum(item["footer"] + sum(size for _, size in item["row_groups"].values()) for item in self.data.values())

    @property
    def total_bytes(self) -> int:
        return sum(self.meta.values()) + sum(self.videos.values()) + self.data_bytes

    def summary(self) -> dict[str, Any]:
        row_groups = sum(len(item["row_groups"]) for item in self.data.values())
        return {
            "episodes": len(self.episodes),
            "meta_files": len(self.meta),
            "meta_bytes": sum(self.meta.values()),
            "video_files": len(self.videos),
            "video_bytes": sum(self.videos.values()),
            "data_files": len(self.data),
            "data_row_groups": row_groups,
            "data_bytes": self.data_bytes,
            "total_bytes": self.total_bytes,
        }


class Hub:
    """The dataset on the Hub at one revision: file sizes, parquet footers and row groups, downloads."""

    def __init__(self, revision: str, repo_id: str = REPO_ID):
        from huggingface_hub import HfApi
        from huggingface_hub import HfFileSystem

        self.repo_id, self.revision = repo_id, revision
        self.api = HfApi()
        self.fs = HfFileSystem()

    def _url(self, path: str) -> str:
        return f"datasets/{self.repo_id}@{self.revision}/{path}"

    def sizes(self, paths: list[str]) -> dict[str, int]:
        sizes: dict[str, int] = {}
        for start in range(0, len(paths), 500):
            for info in self.api.get_paths_info(
                self.repo_id, paths[start : start + 500], repo_type="dataset", revision=self.revision
            ):
                sizes[info.path] = int(info.size)
        missing = sorted(set(paths) - set(sizes))
        if missing:
            raise FileNotFoundError(f"{self.repo_id}@{self.revision} has no {missing[:5]}")
        return sizes

    def parquet_metadata(self, path: str) -> Any:
        import pyarrow.parquet as pq

        with self.fs.open(self._url(path), "rb") as f:
            return pq.ParquetFile(f).metadata

    def read_row_groups(self, path: str, row_groups: list[int]) -> Any:
        import pyarrow.parquet as pq

        with self.fs.open(self._url(path), "rb") as f:
            return pq.ParquetFile(f).read_row_groups(row_groups)

    def download(self, path: str, root: Path) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(self.repo_id, path, repo_type="dataset", revision=self.revision, local_dir=str(root))
        )


def episode_table(root: Path) -> dict[int, dict[str, Any]]:
    """``meta/episodes``: each episode's row with its data file, frame range and video files."""
    import pyarrow.parquet as pq

    paths = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"{root / 'meta' / 'episodes'} holds no parquet files")
    rows: dict[int, dict[str, Any]] = {}
    for path in paths:
        schema = pq.read_schema(path)
        columns = [name for name in schema.names if not name.startswith("stats/")]
        for row in pq.read_table(path, columns=columns).to_pylist():
            rows[int(row["episode_index"])] = row
    return rows


def row_groups_of(metadata: Any, ranges: dict[int, tuple[int, int]]) -> dict[int, tuple[int, int]]:
    """The row groups holding each episode's frames ``[from, to)`` (global ``index``): {row group: (episode, bytes)}.

    Uses the row groups' ``index`` statistics, and refuses a row group that mixes the asked episode with others
    (FineART writes one per episode) or an episode whose frames the row groups do not cover exactly.
    """
    names = [metadata.row_group(0).column(j).path_in_schema for j in range(metadata.num_columns)]
    if "index" not in names:
        raise ValueError("the data file has no index column")
    column = names.index("index")
    picked: dict[int, tuple[int, int]] = {}
    covered = {episode: 0 for episode in ranges}
    for group in range(metadata.num_row_groups):
        row_group = metadata.row_group(group)
        stats = row_group.column(column).statistics
        if stats is None or not stats.has_min_max:
            raise ValueError(f"row group {group} has no index statistics")
        low, high = int(stats.min), int(stats.max)
        for episode, (start, end) in ranges.items():
            if high < start or low >= end:
                continue
            if low < start or high >= end:
                raise ValueError(f"row group {group} (index {low}..{high}) holds frames of episodes other than {episode}")
            size = sum(row_group.column(j).total_compressed_size for j in range(row_group.num_columns))
            picked[group] = (episode, int(size))
            covered[episode] += row_group.num_rows
    short = {episode: (covered[episode], end - start) for episode, (start, end) in ranges.items() if covered[episode] != end - start}
    if short:
        raise ValueError(f"the row groups cover {short} (rows found, rows expected) of these episodes")
    return picked


def local_episodes(path: Path) -> set[int]:
    """The episodes a local data file already holds."""
    import pyarrow.parquet as pq

    if not path.is_file():
        return set()
    return {int(value) for value in np.unique(pq.read_table(path, columns=["episode_index"]).column(0).to_numpy())}


def make_plan(config: Config, hub: Hub, root: Path) -> Plan:
    """Every file and row group the fetch needs that the local copy lacks, with its bytes."""
    plan = Plan()
    missing_meta = [path for path in META_FILES if not (root / path).is_file()]
    if missing_meta:
        plan.meta = hub.sizes(missing_meta)
    if "meta/info.json" in plan.meta or "meta/episodes/chunk-000/file-000.parquet" in plan.meta:
        # The layout is needed to plan the rest: fetch it first, even on a dry run (it is in the plan).
        for path in ("meta/info.json", "meta/episodes/chunk-000/file-000.parquet"):
            if not (root / path).is_file():
                hub.download(path, root)
    info = json.loads((root / "meta" / "info.json").read_text())
    episodes_meta = episode_table(root)
    plan.episodes = parse_episodes(config.episodes, split=config.split, limit=config.limit)
    unknown = [episode for episode in plan.episodes if episode not in episodes_meta]
    if unknown:
        raise ValueError(f"FineART has no episodes {unknown[:10]}")
    cameras = [name.strip() for name in config.cameras.split(",") if name.strip()]
    bad = [key for key in cameras if (info["features"].get(key) or {}).get("dtype") != "video"]
    if bad:
        raise ValueError(f"{bad} are not FineART video features")

    videos: list[str] = []
    by_file: dict[str, dict[int, tuple[int, int]]] = {}
    for episode in plan.episodes:
        row = episodes_meta[episode]
        for key in cameras:
            path = info["video_path"].format(
                video_key=key, chunk_index=int(row[f"videos/{key}/chunk_index"]), file_index=int(row[f"videos/{key}/file_index"])
            )
            if not (root / path).is_file():
                videos.append(path)
        data_path = info["data_path"].format(chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"]))
        if episode not in local_episodes(root / data_path):
            by_file.setdefault(data_path, {})[episode] = (int(row["dataset_from_index"]), int(row["dataset_to_index"]))
    if videos:
        plan.videos = hub.sizes(sorted(set(videos)))
    for data_path, ranges in sorted(by_file.items()):
        metadata = hub.parquet_metadata(data_path)
        plan.data[data_path] = {"footer": int(metadata.serialized_size) + FOOTER_TAIL, "row_groups": row_groups_of(metadata, ranges)}
    return plan


def check_budget(plan: Plan, max_bytes: float) -> None:
    """Refuse a plan over ``max_bytes``."""
    if plan.total_bytes > max_bytes:
        raise ValueError(f"the fetch needs {plan.total_bytes:,} bytes, over max_bytes={int(max_bytes):,}; raise it or fetch fewer episodes")


def write_rows(path: Path, table: Any) -> None:
    """Merge ``table``'s rows into the local data file ``path``, in frame order, without duplicates."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if path.is_file():
        table = pa.concat_tables([pq.read_table(path), table.cast(pq.read_schema(path))])
    order = pc.sort_indices(table, sort_keys=[("index", "ascending")])
    table = table.take(order)
    index = table.column("index").to_numpy()
    if len(np.unique(index)) != len(index):
        raise ValueError(f"{path} would hold a frame twice")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    # One row group per episode, as the source writes them.
    starts = np.flatnonzero(np.diff(table.column("episode_index").to_numpy(), prepend=-1))
    with pq.ParquetWriter(tmp, table.schema) as writer:
        for start, end in zip(starts, [*starts[1:], len(table)]):
            writer.write_table(table.slice(int(start), int(end - start)))
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def append_manifest(root: Path, plan: Plan, revision: str, written: list[Path]) -> None:
    """Append what this fetch wrote to ``root/MANIFEST.md``: the source, licence, and every file's bytes and sha256."""
    lines = [
        "",
        f"## Fetch {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        f"- Source: https://huggingface.co/datasets/{REPO_ID} at revision `{revision}`, licence {LICENSE}",
        f"- Episodes ({len(plan.episodes)}): {','.join(map(str, plan.episodes))}",
        f"- Downloaded bytes (plan): {plan.total_bytes:,}",
        "",
        "| file | bytes | sha256 | what |",
        "|---|---|---|---|",
    ]
    for path in written:
        relative = path.relative_to(root).as_posix()
        if relative in plan.data:
            groups = plan.data[relative]["row_groups"]
            what = f"rows of episodes {sorted({episode for episode, _ in groups.values()})} merged in (row groups {sorted(groups)})"
        else:
            what = "whole file"
        lines.append(f"| {relative} | {path.stat().st_size} | `{sha256(path)}` | {what} |")
    with open(root / "MANIFEST.md", "a") as f:
        f.write("\n".join(lines) + "\n")


def fetch(config: Config, hub: Hub | None = None) -> dict[str, Any]:
    """Plan the fetch, refuse it over budget, and (unless ``dry_run``) download it; return the plan's summary."""
    import pyarrow.parquet as pq

    root = Path(os.path.expanduser(config.root))
    root.mkdir(parents=True, exist_ok=True)
    hub = hub or Hub(config.revision)
    plan = make_plan(config, hub, root)
    summary = plan.summary()
    check_budget(plan, config.max_bytes)
    if config.dry_run:
        return {**summary, "dry_run": True}
    written: list[Path] = []
    for path in plan.meta:
        if not (root / path).is_file():
            hub.download(path, root)
        written.append(root / path)
    for path in plan.videos:
        written.append(hub.download(path, root))
    episodes_meta = episode_table(root)
    for data_path, item in plan.data.items():
        groups = sorted(item["row_groups"])
        table = hub.read_row_groups(data_path, groups)
        found = dict(zip(*np.unique(table.column("episode_index").to_numpy(), return_counts=True)))
        for episode in {episode for episode, _ in item["row_groups"].values()}:
            expected = int(episodes_meta[episode]["length"])
            if int(found.get(episode, 0)) != expected:
                raise ValueError(f"{data_path}: episode {episode} has {found.get(episode, 0)} rows, meta/episodes says {expected}")
        write_rows(root / data_path, table)
        pq.read_metadata(root / data_path)
        written.append(root / data_path)
    append_manifest(root, plan, config.revision, written)
    return {**summary, "dry_run": False}


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARN)
    result = fetch(config)
    logger.info("%s", json.dumps(result))
    return result


if __name__ == "__main__":
    chz.nested_entrypoint(main)

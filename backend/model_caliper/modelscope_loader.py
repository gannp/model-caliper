"""Feed ModelScope snapshots to EvalScope's local file readers and split cache."""

import os
import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from shutil import copyfile

from evalscope.api.dataset import RemoteDataLoader
from evalscope.api.dataset.hub import DatasetHub, _validate_cached_shards
from modelscope import snapshot_download

DATA_PATTERNS = [
    "*.md",
    "*.parquet",
    "*.arrow",
    "*.json",
    "*.jsonl",
    "*.csv",
    "*.tsv",
    "*.txt",
    "*.yaml",
    "*.yml",
]
FILE_BUILDERS = {
    ".parquet": "parquet",
    ".arrow": "arrow",
    ".json": "json",
    ".jsonl": "json",
    ".csv": "csv",
    ".tsv": "csv",
    ".txt": "text",
}
GENERATED_METADATA = {"dataset_info.json", "dataset_infos.json", "config.json"}


def data_files(root: Path) -> Iterable[Path]:
    return (
        path
        for path in root.rglob("*")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
        and path.name not in GENERATED_METADATA
    )


def split_files(root: Path, subset: str, split: str, allow_unnamed: bool) -> list[Path]:
    scope = root / subset
    if subset != "default" and not scope.is_dir():
        return []
    if subset == "default" and not scope.is_dir():
        scope = root
    pattern = re.compile(rf"{re.escape(split)}(?:-\d+-of-\d+(?:-[a-f0-9]+)?)?", re.IGNORECASE)
    files = sorted(path for path in data_files(scope) if path.suffix.lower() in FILE_BUILDERS)
    matches = [
        path for path in files if pattern.fullmatch(path.stem) or split in path.relative_to(scope).parts[:-1]
    ]
    if (
        scope == root
        and len({path.relative_to(root).parts[0] for path in matches if path.parent != root}) > 1
    ):
        preferred = [path for path in matches if path.parent in (root, root / "data")]
        return preferred
    if not matches and allow_unnamed and len(files) == 1:
        return files
    return matches


def split_patterns(subset: str, split: str) -> tuple[str, ...]:
    locations = ("", "data/", "default/", "default/data/") if subset == "default" else (f"{subset}/",)
    return tuple(
        f"{location}{stem}{extension}"
        for location in locations
        for stem in (split, f"{split}-*", f"{split}/*")
        for extension in FILE_BUILDERS
    )


def modelscope_loader(*, allow_unnamed: bool, requested: set[tuple[str, str]]) -> type[RemoteDataLoader]:
    planned_patterns = tuple(
        dict.fromkeys(
            pattern for subset, split in sorted(requested) for pattern in split_patterns(subset, split)
        )
    )

    @cache
    def snapshot(repo: str, revision: str | None, files: tuple[str, ...], staging: str) -> Path:
        return Path(
            snapshot_download(
                repo_id=repo,
                repo_type="dataset",
                revision=revision,
                allow_file_pattern=list(files),
                max_workers=3,
                local_dir=str(Path(staging) / "modelscope-source"),
            )
        )

    @cache
    def dataset_view(path: Path, cache_dir: str) -> str:
        view = Path(cache_dir) / "modelscope-data"
        for source in data_files(path):
            target = view / source.relative_to(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source.resolve(), target)
            except OSError:
                copyfile(source, target)
        return str(view)

    class ModelScopeSnapshotHub(DatasetHub):
        def _load_modelscope(self, split, subset, options, snapshot_cache_dir):
            from datasets import load_dataset

            patterns = planned_patterns if (subset, split) in requested else split_patterns(subset, split)
            # EvalScope cleans this staging area after converting the complete benchmark to its split cache.
            cache_dir = snapshot_cache_dir()
            path = snapshot(self.data_id_or_path, self.revision, patterns, cache_dir)
            files = split_files(path, subset, split, False)
            if not files:
                path = snapshot(self.data_id_or_path, self.revision, tuple(DATA_PATTERNS), cache_dir)
                files = split_files(path, subset, split, allow_unnamed)
            if files:
                if len({path.suffix.lower() for path in files}) != 1:
                    raise ValueError(f"Mixed file formats in {self.data_id_or_path} / {subset} / {split}.")
                data = {split: [str(file) for file in files]}
                _validate_cached_shards(data)
                extension = files[0].suffix.lower()
                extra = {"sep": "\t"} if extension == ".tsv" else {}
                return load_dataset(
                    FILE_BUILDERS[extension],
                    data_files=data,
                    split=split,
                    cache_dir=cache_dir,
                    **options,
                    **extra,
                )
            # Read declaration-based layouts from a temporary view without mutating the SDK snapshot.
            return self._load_huggingface(
                dataset_view(path, cache_dir),
                split,
                subset,
                options,
                cached_snapshot=True,
                snapshot_cache_dir=snapshot_cache_dir,
            )

    class ModelScopeSnapshotLoader(RemoteDataLoader):
        def _load_cached_split(self, hub, session, cache_dir):
            source = ModelScopeSnapshotHub(
                data_id_or_path=hub.data_id_or_path,
                data_source=hub.data_source,
                revision=hub.revision,
                trust_remote=False,
                force_redownload=hub.force_redownload,
            )
            return super()._load_cached_split(source, session, cache_dir)

    return ModelScopeSnapshotLoader

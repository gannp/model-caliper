"""On-demand benchmark data downloads and local cache receipts."""

import asyncio
import hashlib
import json
import logging
import os
import re
import stat
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from pathlib import Path
from shutil import rmtree
from threading import Lock
from uuid import uuid4

from .catalog import CatalogEntry, CatalogSource
from .datasets import Dataset, DatasetCacheRemoval, DatasetOption
from .evalscope_bridge import OfficialBenchmark, dataset_cache_root, load_benchmark, track_prepared_cache

log = logging.getLogger(__name__)

# Dataset files are cached as data. Task executors and repository scripts have their own lifecycle.
SOURCE_FILE_PATTERNS = [
    "*.parquet",
    "*.arrow",
    "*.json",
    "*.jsonl",
    "*.csv",
    "*.tsv",
    "*.txt",
    "*.xml",
    "*.yaml",
    "*.yml",
    "*.md",
    "*.zip",
    "*.gz",
    "*.tgz",
    "*.tar",
    "*.zst",
    "*.7z",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.webp",
    "*.bmp",
    "*.wav",
    "*.flac",
    "*.mp3",
    "*.ogg",
    "*.mp4",
    "*.webm",
    "*.mkv",
    "*.mov",
    "*.pdf",
    "*.sqlite",
    "*.db",
]
DATA_SUFFIXES = {pattern[1:] for pattern in SOURCE_FILE_PATTERNS} - {".md", ".yaml", ".yml"}


class CacheBusy(ValueError):
    """The dataset cache is in use and cannot be removed now."""


def snapshot_files(source: CatalogSource, folder: Path) -> list[Path]:
    if source.hub == "modelscope":
        from modelscope import snapshot_download

        snapshot_download(
            repo_id=source.repository,
            repo_type="dataset",
            revision=source.revision or "master",
            local_dir=str(folder),
            allow_file_pattern=SOURCE_FILE_PATTERNS,
            max_workers=3,
        )
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=source.repository,
            repo_type="dataset",
            revision=source.revision,
            local_dir=folder,
            allow_patterns=SOURCE_FILE_PATTERNS,
            max_workers=3,
        )
    files = [
        file
        for file in folder.rglob("*")
        if file.is_file() and not any(part.startswith(".") for part in file.relative_to(folder).parts)
    ]
    if not any(
        file.suffix.lower() in DATA_SUFFIXES and file.name not in ("dataset_info.json", "dataset_infos.json")
        for file in files
    ):
        raise ValueError("The repository returned no downloadable benchmark data files.")
    return files


class DatasetCache:
    def __init__(self, root: Path | None = None):
        self.root = (root or dataset_cache_root()).resolve()
        self._lock = Lock()
        self._active: Counter[str] = Counter()
        self._removing: set[str] = set()
        self._failed: set[str] = set()
        self._tasks: set[asyncio.Task] = set()

    @staticmethod
    def key(option: DatasetOption) -> str:
        identity = [option.id, option.revision, option.source, option.source_hub]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    def receipt_path(self, key: str) -> Path:
        return self.root / "catalog" / f"{key}.json"

    def _owned(self, path: Path) -> bool:
        try:
            return path.is_relative_to(self.root) and path != self.root and path.resolve() == path
        except (OSError, RuntimeError):
            return False

    def usage_bytes(self) -> int:
        """Measure managed cache data, including old revisions and partially downloaded files."""
        pending = [self.root / name for name in ("datasets", "snapshots")]
        inodes: set[tuple[int, int]] = set()
        size = 0
        while pending:
            path = pending.pop()
            try:
                info = path.lstat()
                if (
                    stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ):
                    continue
                if stat.S_ISDIR(info.st_mode):
                    pending.extend(path.iterdir())
                elif stat.S_ISREG(info.st_mode):
                    inode = (info.st_dev, info.st_ino)
                    if not info.st_ino or inode not in inodes:
                        size += info.st_size
                        if info.st_ino and info.st_nlink > 1:
                            inodes.add(inode)
            except FileNotFoundError:
                # Downloads and evictions may publish or remove files during the scan.
                continue
        return size

    def _read_receipt(self, key: str) -> dict | None:
        try:
            receipt = self.receipt_path(key)
            if not self._owned(receipt):
                return None
            data = json.loads(receipt.read_text(encoding="utf-8"))
            if data["kind"] not in ("snapshot", "prepared") or not data["files"]:
                return None
            for name, size in data["files"]:
                file = Path(name)
                if file.is_absolute() or ".." in file.parts or not isinstance(size, int) or size < 0:
                    return None
                if data["kind"] == "snapshot":
                    if not file.is_relative_to(Path("snapshots") / key):
                        return None
                elif (
                    len(file.parts) != 3
                    or file.parts[0] != "datasets"
                    or not re.search(r"-[0-9a-f]{32}$", file.parts[1])
                    or (file.name not in ("dataset_info.json", "state.json") and file.suffix != ".arrow")
                ):
                    return None
            return data
        except (OSError, KeyError, ValueError, TypeError):
            return None

    def _complete(self, receipt: dict | None) -> bool:
        if receipt is None:
            return False
        try:
            for name, size in receipt["files"]:
                path = self.root / name
                if not self._owned(path) or not path.is_file() or path.stat().st_size != size:
                    return False
            return True
        except OSError:
            return False

    def _record(self, key: str, kind: str, files: Iterable[Path]) -> None:
        paths = sorted({Path(file).resolve() for file in files})
        if not paths:
            raise ValueError("No cache files were produced.")
        destination = self.receipt_path(key)
        pending = destination.with_suffix(f".{uuid4().hex}.tmp")
        payload = {
            "kind": kind,
            "files": [[path.relative_to(self.root).as_posix(), path.stat().st_size] for path in paths],
        }
        try:
            pending.write_text(json.dumps(payload), encoding="utf-8")
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)

    def view(self, entry: CatalogEntry) -> DatasetOption:
        key = self.key(entry.option)
        downloadable = entry.benchmark is not None or entry.download_source is not None
        with self._lock:
            active, removing, failed = self._active[key] > 0, key in self._removing, key in self._failed
        receipt = self._read_receipt(key)
        complete = self._complete(receipt)
        partial_snapshot = (
            entry.benchmark is None and downloadable and (self.root / "snapshots" / key).is_dir()
        )
        status = (
            "removing"
            if removing
            else "downloading"
            if active
            else "downloaded"
            if complete
            else "failed"
            if failed
            else ("not_downloaded" if downloadable else "unavailable")
        )
        return entry.option.model_copy(
            update={
                "downloadable": downloadable,
                "download_status": status,
                "cache_kind": receipt["kind"] if complete else None,
                "cache_size_bytes": sum(size for _, size in receipt["files"]) if complete else None,
                "removable": (receipt is not None or partial_snapshot) and not active and not removing,
                "download_error": "下载或准备失败，请检查数据源、访问权限和磁盘空间后重试。"
                if status == "failed"
                else None,
            }
        )

    def _work(self, key: str, action: Callable):
        from filelock import FileLock

        with self._lock:
            self._active[key] += 1
            self._failed.discard(key)
        try:
            path = self.receipt_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(path.with_suffix(".lock"))):
                return action()
        except Exception:
            with self._lock:
                self._failed.add(key)
            raise
        finally:
            with self._lock:
                self._active[key] -= 1
                if not self._active[key]:
                    del self._active[key]

    def prepare(self, benchmark: OfficialBenchmark, loader=load_benchmark) -> Dataset:
        from filelock import FileLock

        key = self.key(benchmark.option)

        def prepare():
            with FileLock(str(self.root / "catalog" / "prepared.lock")):
                with track_prepared_cache() as directories:
                    dataset = loader(benchmark)
                if directories:
                    files = (
                        file
                        for directory in directories
                        for file in directory.iterdir()
                        if file.is_file()
                        and (file.suffix == ".arrow" or file.name in ("state.json", "dataset_info.json"))
                    )
                    self._record(key, "prepared", files)
                return dataset

        return self._work(key, prepare)

    def download(self, entry: CatalogEntry) -> None:
        if entry.benchmark is not None:
            self.prepare(entry.benchmark)
            return
        if entry.download_source is None:
            raise ValueError("该题库需要先提供数据源。")
        key = self.key(entry.option)

        def fetch():
            if not self._complete(self._read_receipt(key)):
                files = snapshot_files(entry.download_source, self.root / "snapshots" / key)
                self._record(key, "snapshot", files)

        self._work(key, fetch)

    def _remove_prepared(self, key: str, receipt: dict) -> tuple[int, int]:
        from filelock import FileLock

        with FileLock(str(self.root / "catalog" / "prepared.lock"), timeout=0), ExitStack() as locks:
            shared = set()
            for path in self.receipt_path(key).parent.glob("*.json"):
                if path.stem == key:
                    continue
                other = self._read_receipt(path.stem)
                if other and other["kind"] == "prepared":
                    shared.update(Path(name) for name, _ in other["files"])

            own_files = {Path(name) for name, _ in receipt["files"]}
            shared_directories = {file.parent for file in shared}
            keep = {file for file in own_files if file.parent in shared_directories}
            targets = sorted(self.root / name for name in own_files - keep)
            if any(not self._owned(file) for file in targets):
                raise OSError("Dataset cache points outside its own directory.")
            directories = sorted({file.parent for file in targets})
            for directory in directories:
                locks.enter_context(FileLock(f"{directory}.lock", timeout=0))

            removed, retained = 0, 0
            for file in targets:
                if file.is_file():
                    size = file.stat().st_size
                    file.unlink()
                    removed += size
            for directory in directories:
                if directory.is_dir() and not any(directory.iterdir()):
                    directory.rmdir()
            for name in keep:
                file = self.root / name
                if self._owned(file) and file.is_file():
                    retained += file.stat().st_size
            self.receipt_path(key).unlink(missing_ok=True)
            return removed, retained

    def _remove_snapshot(self, key: str) -> int:
        folder = self.root / "snapshots" / key
        if not self._owned(folder):
            raise OSError("Dataset snapshot points outside its own directory.")
        if not folder.exists():
            return 0
        size = 0
        for parent, dirs, files in os.walk(folder):
            dirs[:] = [name for name in dirs if self._owned(Path(parent) / name)]
            for name in files:
                file = Path(parent) / name
                if self._owned(file) and file.is_file():
                    size += file.stat().st_size
        rmtree(folder)
        return size

    def remove(self, entry: CatalogEntry) -> DatasetCacheRemoval:
        from filelock import FileLock, Timeout

        key = self.key(entry.option)
        path = self.receipt_path(key)
        with self._lock:
            if self._active[key] or key in self._removing:
                raise CacheBusy()
            self._removing.add(key)
        removed, retained = 0, 0
        already_absent = True
        try:
            if not self._owned(path):
                raise OSError("Dataset cache receipt points outside its own directory.")
            snapshot = self.root / "snapshots" / key
            can_download_snapshot = entry.benchmark is None and entry.download_source is not None
            if can_download_snapshot and snapshot.is_dir():
                path.parent.mkdir(parents=True, exist_ok=True)
            if path.parent.is_dir():
                with FileLock(str(path.with_suffix(".lock")), timeout=0):
                    receipt = self._read_receipt(key)
                    if receipt is None and path.exists():
                        raise OSError("Invalid dataset cache receipt.")
                    # Releasing the last reference for this entry may free zero shared bytes.
                    if receipt and receipt["kind"] == "prepared":
                        removed, retained = self._remove_prepared(key, receipt)
                        already_absent = False
                    elif receipt or (can_download_snapshot and snapshot.is_dir()):
                        removed = self._remove_snapshot(key)
                        if receipt:
                            path.unlink(missing_ok=True)
                        already_absent = False
            with self._lock:
                self._failed.discard(key)
        except Timeout as exc:
            raise CacheBusy() from exc
        finally:
            with self._lock:
                self._removing.discard(key)
        return DatasetCacheRemoval(
            dataset=self.view(entry),
            removed_bytes=removed,
            shared_bytes=retained,
            already_absent=already_absent,
        )

    async def _download_job(self, entry: CatalogEntry, key: str) -> None:
        try:
            await asyncio.to_thread(self.download, entry)
        except Exception:
            log.exception("Dataset download failed for %s", entry.option.id)
        finally:
            with self._lock:
                self._active[key] -= 1
                if not self._active[key]:
                    del self._active[key]

    def start(self, entry: CatalogEntry) -> DatasetOption:
        current = self.view(entry)
        if not current.downloadable:
            raise ValueError("该题库需要先提供数据源。")
        if current.download_status in ("downloaded", "downloading"):
            return current
        key = self.key(entry.option)
        with self._lock:
            if key in self._removing:
                raise CacheBusy()
            self._active[key] += 1
        task = asyncio.create_task(self._download_job(entry, key))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return self.view(entry)

    async def shutdown(self) -> None:
        current = tuple(self._tasks)
        for task in current:
            task.cancel()
        if current:
            await asyncio.gather(*current, return_exceptions=True)

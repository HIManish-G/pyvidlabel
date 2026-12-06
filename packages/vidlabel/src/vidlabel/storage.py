"""Putting video files inside a dataset (or a release): verified copies and moves.

Every copy is written to a temporary name beside its destination, read back and compared with the source, and only then
renamed into place. A move never deletes the original until the copy has been verified and the dataset records the new place.
"""
from __future__ import annotations

import errno
import hashlib
import os
import shutil
from pathlib import Path
from typing import Callable

Progress = Callable[[int, int], None]
CHUNK = 1 << 22


def sha256_file(path: str | Path) -> str:
    """`sha256:<hex>` of a file's contents (the form stored in `content_hash`)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def same_device(a: str | Path, b: str | Path) -> bool:
    """True when `a` (a file) and `b` (a folder that exists) are on the same file system, so a move is a rename."""
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def check_space(dest_dir: Path, needed: int) -> None:
    """Raise OSError(ENOSPC) with a readable message if `dest_dir` cannot hold `needed` more bytes (plus a small margin)."""
    free = shutil.disk_usage(dest_dir).free
    if free < needed + (64 << 20):
        raise OSError(errno.ENOSPC, f"not enough space in {dest_dir}: {needed / 1e9:.2f} GB needed, {free / 1e9:.2f} GB free")


def copy_verified(src: str | Path, dest: str | Path, *, expected: str | None = None, progress: Progress | None = None) -> str:
    """Copy `src` to `dest` and return its `sha256:<hex>`.

    The bytes are hashed as they are read, the copy is flushed to disk, read back and compared, and only then renamed to `dest`;
    on any failure nothing is left at `dest`. If `expected` is given and the source does not match it, raises ValueError
    before anything is renamed (the file is not the one that was registered)."""
    src, dest = Path(src), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = src.stat().st_size
    check_space(dest.parent, total)
    tmp = dest.with_name(f".{dest.name}.part")
    h = hashlib.sha256()
    done = 0
    try:
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            for chunk in iter(lambda: fi.read(CHUNK), b""):
                h.update(chunk)
                fo.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
            fo.flush()
            os.fsync(fo.fileno())
        digest = "sha256:" + h.hexdigest()
        if expected and digest != expected:
            raise ValueError(f"{src} does not match the file that was registered (hash {digest[:19]}… instead of {expected[:19]}…); "
                             "nothing was copied")
        if sha256_file(tmp) != digest:
            raise OSError(f"the copy of {src.name} did not read back the same as the original; nothing was kept")
        try:
            shutil.copystat(src, tmp)
        except OSError:
            pass                                          # times and permissions are a courtesy
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return digest

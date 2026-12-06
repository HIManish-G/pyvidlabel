"""Compile per-video sources into one sorted, immutable training table, pinned by a content-derived release id."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from vidlabel_spec import SPEC_VERSION, Release, VideoMetadata, VideoSource, Vocab

from ._arrow import ARROW_SCHEMA, ROW_GROUP_SIZE, write_parquet
from .dataset import Dataset
from .validate import ValidationError, errors

SORT_KEYS = [("video_id", "ascending"), ("start_frame", "ascending"), ("annotation_id", "ascending")]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(ds: Dataset, *, statuses: Sequence[str] = ("unreviewed", "approved"), origins: Sequence[str] | None = None,
          kinds: Sequence[str] | None = None, video_ids: Sequence[str] | None = None,
          view_ids: Sequence[str | None] | None = None, row_group_size: int = ROW_GROUP_SIZE, check: bool = True,
          copy_videos: bool = False, roots: Sequence[str | Path] = (),
          progress: Callable[[int, int], None] | None = None) -> tuple[Release, Path]:
    """Write compiled/<release_id>/{annotations.parquet, vocab.json, release.json}. Rejected annotations are excluded by default.

    vocab.json is a snapshot of the label vocabulary, so class indices derived from a pinned release cannot change when
    labels are added to the dataset later.

    The release id is the hash of the file's bytes: building an unchanged dataset again gives the same id, so a training run can
    record it and later read exactly the same table. (Annotation ids are random, so re-creating the data gives a new id; share the folder.)

    `copy_videos=True` also puts a verified copy of every video the release uses into `<release>/videos/<video_id>/`, with that
    video's metadata (and frame index) beside it, so the release folder can be shared or archived on its own: the annotations
    alongside the videos they describe. The files are listed with their hashes in `release.json`. The release id does not change
    (it depends on the table only). A video whose file cannot be found stops the build before anything is copied; `roots` are
    searched by file name, as in `Dataset.resolve_video_path`. Building again with `copy_videos=True` adds the videos to a release
    that was built without them.
    """
    if check:
        bad = errors(ds.validate())
        if bad:
            raise ValidationError(bad)
    ids = sorted(video_ids) if video_ids else sorted(ds.manifest.videos)
    parts, used = [], []
    for vid in ids:
        t = ds.annotations(vid, kind=kinds, origin=origins, status=list(statuses), view_id=view_ids)
        if t.num_rows:
            parts.append(t.sort_by(SORT_KEYS))
            used.append(vid)
    table = pa.concat_tables(parts) if parts else ARROW_SCHEMA.empty_table()
    out_root = ds.path / "compiled"
    out_root.mkdir(exist_ok=True)
    tmp = out_root / "_building.parquet"
    write_parquet(table, tmp, row_group_size=row_group_size)
    digest = _sha256(tmp)
    release_id = "r" + digest[:12]
    final = out_root / release_id
    if final.exists():
        tmp.unlink()
    else:
        final.mkdir()
        shutil.move(str(tmp), final / "annotations.parquet")
    if not (final / "vocab.json").exists():
        (final / "vocab.json").write_text(ds.vocab.model_dump_json(indent=2), encoding="utf-8")
    vocab_digest = _sha256(final / "vocab.json")
    release = Release(
        release_id=release_id, spec_version=SPEC_VERSION, created_at=datetime.now(timezone.utc),
        n_rows=table.num_rows, n_videos=len(parts), row_group_size=row_group_size,
        files={"annotations.parquet": f"sha256:{digest}", "vocab.json": f"sha256:{vocab_digest}"},
        extra={"statuses": list(statuses), "origins": list(origins) if origins else None,
               "kinds": list(kinds) if kinds else None, "video_ids": ids,
               "view_ids": list(view_ids) if view_ids is not None else None},
    )
    if not (final / "release.json").exists():
        (final / "release.json").write_text(release.model_dump_json(indent=2), encoding="utf-8")
    else:
        release = Release.model_validate_json((final / "release.json").read_text(encoding="utf-8"))
    if copy_videos:
        release = bundle_videos(ds, final, release, used, roots=roots, progress=progress)
    if "rejected" not in statuses:      # a release with rejected rows is for inspection: it must not become what "latest" means
        (out_root / "LATEST").write_text(release_id + "\n", encoding="utf-8")
    return release, final


def _write_atomic(path: Path, text: str) -> str:
    data = text.encode("utf-8")                      # bytes, so no platform changes the line endings and the hash is of what is on disk
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return "sha256:" + hashlib.sha256(data).hexdigest()


def bundle_videos(ds: Dataset, release_dir: Path, release: Release, video_ids: Sequence[str], *, roots: Sequence[str | Path] = (),
                  progress: Callable[[int, int], None] | None = None) -> Release:
    """Copy the videos into `release_dir/videos/<id>/` (verified), write their metadata beside them, and record everything with its
    hash in `release.json`. Returns the updated Release. See `build(copy_videos=True)`."""
    from .storage import copy_verified, sha256_file
    found, missing = {}, []
    for vid in video_ids:
        p = ds.resolve_video_path(vid, roots)
        if p is None:
            missing.append(vid)
        else:
            found[vid] = p
    if missing:
        raise FileNotFoundError(f"cannot copy the videos into the release: no file found for {missing}; "
                                "pass roots=[...] to search for them by name (nothing was copied)")
    files: dict[str, str] = {}
    for vid, src in found.items():
        meta = ds.video(vid)
        d = release_dir / "videos" / vid
        dest = d / src.name
        rel = f"videos/{vid}/{src.name}"
        if dest.exists():
            digest = sha256_file(dest)
            if meta.content_hash and digest != meta.content_hash:
                raise FileExistsError(f"{dest} exists and does not match video '{vid}'; remove it and build again")
        else:
            digest = copy_verified(src, dest, expected=meta.content_hash, progress=progress)
        files[rel] = digest
        bundled = meta.model_copy(update={"sources": [VideoSource(uri=rel)]})
        files[f"videos/{vid}/metadata.json"] = _write_atomic(d / "metadata.json", bundled.model_dump_json(indent=2, exclude_none=True))
        fi = ds.frame_index(vid)
        if fi is not None:
            files[f"videos/{vid}/frame_index.json"] = _write_atomic(d / "frame_index.json", fi.model_dump_json(exclude_none=True))
    done = sorted(set(release.extra.get("videos_bundled") or []) | set(found))
    release = release.model_copy(update={"files": {**release.files, **files}, "extra": {**release.extra, "videos_bundled": done}})
    _write_atomic(release_dir / "release.json", release.model_dump_json(indent=2))
    return release


class Compiled:
    """Reader for a compiled release. Fast clip lookups use Parquet row-group statistics (the table is sorted)."""

    def __init__(self, path: str | Path):
        p = Path(path)
        if p.is_dir() and (p / "LATEST").exists():  # a compiled/ directory: use the newest release
            p = p / (p / "LATEST").read_text(encoding="utf-8").strip()
        self.path = p
        self.release = Release.model_validate_json((p / "release.json").read_text(encoding="utf-8"))
        self._pf = pq.ParquetFile(p / "annotations.parquet")
        self._schema = self._pf.schema_arrow
        md = self._pf.metadata
        names = [md.schema.column(i).name for i in range(md.num_columns)]
        ci = {n: names.index(n) for n in ("video_id", "start_frame", "end_frame")}
        self._rg = []
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            st = {n: rg.column(i).statistics for n, i in ci.items()}
            self._rg.append((st["video_id"].min, st["video_id"].max, st["start_frame"].min, st["end_frame"].max)
                            if all(s is not None and s.has_min_max for s in st.values()) else None)
        self.last_row_groups_read: list[int] = []

    def __len__(self) -> int:
        return self.release.n_rows

    @property
    def bundled_videos(self) -> list[str]:
        """Ids of the videos whose files are inside this release folder (see `build(copy_videos=True)`); empty if none."""
        return list(self.release.extra.get("videos_bundled") or [])

    def video_path(self, video_id: str) -> Path | None:
        """The bundled video file of `video_id`, or None when this release does not carry it."""
        if video_id not in self.bundled_videos:
            return None
        meta = VideoMetadata.model_validate_json((self.path / "videos" / video_id / "metadata.json").read_text(encoding="utf-8"))
        p = self.path / meta.sources[0].uri
        return p if p.exists() else None

    @property
    def release_id(self) -> str:
        """The release id, e.g. `r3fa91c0b2d44`: derived from the table's contents."""
        return self.release.release_id

    @property
    def vocab(self) -> Vocab | None:
        """The label vocabulary as it was when this release was built (None for releases made before it was saved)."""
        p = self.path / "vocab.json"
        return Vocab.model_validate_json(p.read_text(encoding="utf-8")) if p.exists() else None

    def row_groups_for(self, video_id: str, start: int, end: int) -> list[int]:
        """Indices of the Parquet row groups that can contain annotations of `video_id` overlapping frames [start, end]."""
        out = []
        for g, s in enumerate(self._rg):
            if s is None or (s[0] <= video_id <= s[1] and s[2] <= end and s[3] >= start):
                out.append(g)
        return out

    def clip(self, video_id: str, start: int, end: int, columns: Sequence[str] | None = None,
             view_id: str | None = None) -> pa.Table:
        """Annotations of one video overlapping frames [start, end] inclusive, reading only the row groups that can match.

        `view_id` additionally keeps only rows labelled in that view."""
        groups = self.row_groups_for(video_id, start, end)
        self.last_row_groups_read = groups
        cols = list(columns) if columns else None
        read_cols = cols
        if cols is not None:  # need the filter columns even if not requested
            read_cols = list(dict.fromkeys([*cols, "video_id", "start_frame", "end_frame", *(["view_id"] if view_id else [])]))
        if not groups:
            t = ARROW_SCHEMA.empty_table()
            return t.select(cols) if cols else t
        t = self._pf.read_row_groups(groups, columns=read_cols)
        keep = pc.and_(pc.equal(t.column("video_id"), video_id),
                       pc.and_(pc.less_equal(t.column("start_frame"), end), pc.greater_equal(t.column("end_frame"), start)))
        if view_id is not None:
            keep = pc.and_(keep, pc.fill_null(pc.equal(t.column("view_id"), view_id), False))
        t = t.filter(keep)
        return t.select(cols) if cols else t

    def read(self, columns: Sequence[str] | None = None) -> pa.Table:
        """The whole release table (or only `columns`) as a pyarrow Table, sorted by video, start frame and annotation id."""
        return self._pf.read(columns=list(columns) if columns else None)

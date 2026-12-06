from __future__ import annotations

import functools
import json
import os
import subprocess
from pathlib import Path
from typing import Annotated, Optional

import typer
from typer.core import TyperCommand
from pydantic import ValidationError as PydanticValidationError

from . import store
from .dataset import Dataset

app = typer.Typer(no_args_is_help=True, add_completion=True, help="vidlabel: video annotation datasets.")


def _message(e: BaseException) -> str:
    if isinstance(e, PydanticValidationError):
        parts = []
        for err in e.errors():
            where = ".".join(str(x) for x in err["loc"])
            parts.append((f"{where}: " if where else "") + err["msg"].removeprefix("Value error, "))
        return "; ".join(parts)
    if isinstance(e, KeyError) and e.args:
        return str(e.args[0])
    return str(e) or type(e).__name__


def _friendly(fn):
    """Show the mistakes a user can make (no such file, unknown video, bad value) as one `[error] ...` line and exit 1,
    instead of a Python traceback. Set VIDLABEL_DEBUG=1 to get the traceback."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (typer.Exit, typer.Abort, typer.BadParameter):      # typer's own control flow: pass it through
            raise
        except (OSError, ValueError, KeyError, RuntimeError, PydanticValidationError, subprocess.SubprocessError) as e:
            if os.environ.get("VIDLABEL_DEBUG"):
                raise
            if kwargs.get("json_out") or fn.__name__ == "query":      # a program is reading: errors are JSON too
                _emit({"ok": False, "error": _message(e)})
            else:
                typer.echo(f"[error] {_message(e)}")
            raise typer.Exit(1)
    return wrapper


def _emit(obj) -> None:
    """One JSON document on standard output, for programs and agents (`--json`)."""
    typer.echo(json.dumps(obj, default=str, ensure_ascii=False))


JSON_OPT = typer.Option(False, "--json", help="Print one JSON document instead of text (for programs and agents).")


def _dataset_arg(text: str) -> Path:
    """A dataset given as a folder, or as the name of a dataset in the store (see `vidlabel datasets`)."""
    return store.locate(text)


def _complete_dataset(incomplete: str) -> list[str]:
    """Shell completion: the dataset names in the store."""
    try:
        return [n for n in store.names() if n.startswith(incomplete)]
    except OSError:
        return []


DatasetPath = Annotated[Path, typer.Argument(
    parser=_dataset_arg, autocompletion=_complete_dataset, metavar="DATASET",
    help="The dataset folder, or the name of a dataset in the store. May be left out when a dataset is active (`vidlabel activate`).")]


class _DatasetCommand(TyperCommand):
    """A command whose first argument is the dataset. When that argument is missing and a dataset is active, the active one is used."""

    def _first_positional(self, ctx, args: list[str]):
        takes_value = set()
        for prm in self.get_params(ctx):
            if getattr(prm, "is_flag", False) or not getattr(prm, "opts", None):
                continue
            takes_value.update(prm.opts)
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--":
                return args[i + 1] if i + 1 < len(args) else None
            if a.startswith("-") and len(a) > 1:
                i += 2 if (a in takes_value) else 1
                continue
            return a
        return None

    def parse_args(self, ctx, args):
        args = list(args)
        ref = store.active_ref()
        if ref and not any(a in ("--help", "-h") for a in args):
            first = self._first_positional(ctx, args)
            if first is None or not (Path(os.path.expanduser(first)).is_dir() or store.has(first)):
                target = store.locate(ref)
                typer.echo(f"[using dataset {ref!r}: {target}]", err=True)
                args = [str(target)] + args
        return super().parse_args(ctx, args)


def _command(*args, dataset: bool = True, **kwargs):
    if dataset:
        kwargs.setdefault("cls", _DatasetCommand)
    register = app.command(*args, **kwargs)
    return lambda fn: register(_friendly(fn))


@_command(dataset=False)
def init(path: Optional[Path] = typer.Argument(None, help="Folder to create the dataset in."),
         name: Optional[str] = typer.Option(None, "--name", help="Create it in the store under this name instead of at a path (see `vidlabel datasets`)."),
         activate_it: bool = typer.Option(False, "--activate", help="Also make it the active dataset.")):
    """Create an empty dataset, in a folder or (with --name) in the store."""
    if (path is None) == (name is None):
        raise typer.BadParameter("give a folder, or --name NAME, but not both")
    if name is not None:
        ds = store.create(name)
        typer.echo(f"created {name!r} in the store: {ds.path}")
        if activate_it:
            store.set_active(name)
            typer.echo(f"{name!r} is now the active dataset")
        else:
            typer.echo(f"use it with `vidlabel activate {name}`, or by name: `vidlabel info {name}`")
        return
    Dataset.create(path)
    typer.echo(f"created {path}")
    if activate_it:
        store.set_active(path)
        typer.echo(f"{str(path)!r} is now the active dataset")


@_command(dataset=False)
def datasets(json_out: bool = JSON_OPT):
    """List the datasets in the store, and which one is active."""
    rows = store.listing()
    ref = store.active_ref()
    if json_out:
        _emit({"home": str(store.home()), "store": str(store.store_dir()), "active": ref, "active_from": store.active_source(), "datasets": rows})
        return
    typer.echo(f"store: {store.store_dir()}")
    if ref:
        typer.echo(f"active: {ref}  (from {'$VIDLABEL_DATASET' if store.active_source() == 'environment' else 'vidlabel activate'})")
    else:
        typer.echo("active: none")
    if not rows:
        typer.echo("no datasets in the store yet. Make one with `vidlabel init --name NAME`.")
    for r in rows:
        typer.echo(f"{'*' if r['active'] else ' '} {r['name']:<24} {r['videos'] if r['videos'] is not None else '?':>5} videos  {r['path']}")


@_command(dataset=False)
def activate(dataset: Annotated[str, typer.Argument(autocompletion=_complete_dataset, metavar="DATASET",
                                                     help="A name in the store, or the folder of a dataset kept elsewhere.")]):
    """Make a dataset the one commands use when none is named."""
    path = store.set_active(dataset)
    typer.echo(f"active dataset: {path}")
    if store.active_source() == "environment":
        typer.echo(f"[note] ${store.ACTIVE_ENV} is set in this shell and takes priority over this setting")


@_command(dataset=False)
def deactivate():
    """Stop using an active dataset; commands need a dataset again."""
    had = store.clear_active()
    typer.echo("no dataset is active now" if had else "no dataset was active")
    if store.active_source() == "environment":
        typer.echo(f"[note] ${store.ACTIVE_ENV} is still set in this shell")


@_command()
def info(path: DatasetPath, json_out: bool = JSON_OPT):
    """Show what is in a dataset."""
    s = Dataset.open(path).stats()
    if json_out:
        return _emit(s)
    typer.echo(f"videos: {s['videos']}   views: {s['views']}   annotations: {s['annotations']}   vocab: {s['labels_in_vocab']}")
    for key in ("by_kind", "by_origin", "by_status"):
        if not s[key]:
            continue
        typer.echo(f"{key[3:]:>8}: " + ", ".join(f"{k}={v}" for k, v in sorted(s[key].items())))
    if s["by_view"]:
        typer.echo("   views: " + ", ".join(f"{k}={v}" for k, v in sorted(s["by_view"].items())))
    for v in s["video_details"]:
        fps = f"{v['fps']:.3f}".rstrip("0").rstrip(".")
        br = f"  {v['bit_rate'] / 1000:.0f} kb/s" if v["bit_rate"] else ""
        note = "  (no annotations yet)" if not v["annotations"] else ""
        typer.echo(f"  video {v['video_id']}: {v['width']}x{v['height']}  {fps} fps  {v['codec'] or '?'}{br}  "
                   f"{v['frame_count']} frames  {v['annotations']} annotations{note}")
    top = sorted(s["by_label"].items(), key=lambda kv: -kv[1])[:10]
    if top:
        typer.echo("  labels: " + ", ".join(f"{k}={v}" for k, v in top))


@_command()
def validate(path: DatasetPath, deep: bool = typer.Option(False, help="Also decode every mask and cross-check its box."), json_out: bool = JSON_OPT):
    """Check a dataset against the spec. Exit code 1 if there are errors."""
    from .validate import validate_dataset
    issues = validate_dataset(path, deep=deep)      # not Dataset.open: a missing or broken manifest is reported as an issue
    n_err = sum(i.level == "error" for i in issues)
    if json_out:
        _emit({"ok": n_err == 0, "errors": n_err, "warnings": len(issues) - n_err,
               "issues": [{"level": i.level, "code": i.code, "message": i.message, "count": i.count} for i in issues]})
        raise typer.Exit(1 if n_err else 0)
    for i in issues:
        typer.echo(str(i))
    typer.echo(f"{n_err} error(s), {len(issues) - n_err} warning(s)")
    raise typer.Exit(1 if n_err else 0)


@_command()
def build(path: DatasetPath, include_rejected: bool = typer.Option(False, help="Also put rejected annotations in the release."),
          copy: bool = typer.Option(False, "--copy", help="Also copy the release's videos into the release folder (compiled/<id>/videos/), verified, so the folder can be shared on its own."),
          root: list[Path] = typer.Option([], help="Folder(s) to search for the videos by file name (with --copy)."),
          json_out: bool = JSON_OPT):
    """Compile the sorted training table; prints the release id to pin."""
    statuses = ("unreviewed", "approved", "rejected") if include_rejected else ("unreviewed", "approved")
    rel, out = Dataset.open(path).build(statuses=statuses, copy_videos=copy, roots=root)
    if json_out:
        return _emit({"release_id": rel.release_id, "rows": rel.n_rows, "videos": rel.n_videos, "path": str(out),
                      "includes_rejected": include_rejected, "empty": rel.n_rows == 0,
                      "videos_bundled": rel.extra.get("videos_bundled") or []})
    typer.echo(f"{rel.release_id}  rows={rel.n_rows} videos={rel.n_videos}  {out}")
    if copy:
        typer.echo(f"copied {len(rel.extra.get('videos_bundled') or [])} video(s) into {out / 'videos'}")
    if include_rejected:
        typer.echo("[note] this release includes rejected rows, so 'latest' was not moved to it; refer to it by its id.")
    if rel.n_rows == 0:
        typer.echo("[note] this release has no annotations. Add some (Dataset.add_annotations) before pinning it for training.")


@_command("add-video")
def add_video(path: DatasetPath, video_file: Path,
              video_id: Optional[str] = typer.Option(None, help="Id to register it under. Default: the file name without extension."),
              no_hash: bool = typer.Option(False, "--no-hash", help="Skip hashing the file (faster, weaker identity)."),
              no_index: bool = typer.Option(False, "--no-index", help="Skip the frame index (timestamps and keyframes; see `vidlabel index`)."),
              copy: bool = typer.Option(False, "--copy", help="Also copy the file into the dataset folder (media/<id>/); the original stays."),
              move: bool = typer.Option(False, "--move", help="Also move the file into the dataset folder (media/<id>/); the original is removed after a verified copy.")):
    """Probe a video file with ffprobe and register it, with its frame index. By default the file stays where it is."""
    if copy and move:
        raise typer.BadParameter("use --copy or --move, not both", param_hint="--copy / --move")
    from .probe import probe_frame_index, probe_video, reconcile_frame_count
    meta, index = probe_video(video_file, video_id, hash=not no_hash), None
    if not no_index:
        try:
            index = probe_frame_index(video_file, content_hash=meta.content_hash)
            meta = reconcile_frame_count(meta, index)
        except ValueError as e:
            typer.echo(f"[note] no frame index: {e}")
            index = None
    ds = Dataset.open(path)
    same = [v for v in ds.video_ids() if meta.content_hash and ds.video(v).content_hash == meta.content_hash and v != meta.video_id]
    if same:
        typer.echo(f"[note] this file is already registered as '{same[0]}'; adding it again under '{meta.video_id}' makes a second video")
    try:
        meta = ds.add_video(meta, frame_index=index)
    except FileExistsError as e:
        raise FileExistsError(f"{e}; give this one another name with --video-id") from None
    typer.echo(f"added {meta.video_id}: {meta.width}x{meta.height}, {meta.frame_count} frames"
               + (f", keyframe every {index.interval_stats()['median']} frames" if index else ""))
    if copy or move:
        try:
            r = ds.store_video(meta.video_id, "move" if move else "copy")
        except Exception as e:
            raise RuntimeError(f"registered '{meta.video_id}', but could not {'move' if move else 'copy'} the file into the dataset: {e}. "
                               f"Try again with `vidlabel collect {path} {meta.video_id} --{'move' if move else 'copy'}`.") from None
        _report_stored(r)


def _report_stored(r: dict) -> None:
    verb = {"copied": "copied to", "moved": "moved to", "reused": "recorded (already copied) at", "already": "already inside the dataset at"}[r["action"]]
    typer.echo(f"{r['video_id']}: {verb} {r['path']}")
    if r["left_behind"]:
        typer.echo(f"[note] the copy is safe, but the original could not be deleted: {r['left_behind']}")


@_command()
def collect(path: DatasetPath, video_ids: list[str] = typer.Argument(None, help="Videos to bring in. Default: all."),
            copy: bool = typer.Option(False, "--copy", help="Copy the files into the dataset folder (media/<id>/); the originals stay."),
            move: bool = typer.Option(False, "--move", help="Move the files into the dataset folder (media/<id>/); each original is removed after a verified copy."),
            root: list[Path] = typer.Option([], help="Folder(s) to search for the videos by file name.")):
    """Bring registered videos inside the dataset folder, so the data is stored alongside the annotations. Safe to run again."""
    if copy == move:
        raise typer.BadParameter("choose exactly one of --copy or --move", param_hint="--copy / --move")
    ds = Dataset.open(path)
    ids = list(video_ids) if video_ids else ds.video_ids()
    unknown = [v for v in ids if v not in ds.video_ids()]
    if unknown:
        raise KeyError(f"no video {unknown[0]!r} in this dataset (videos: {ds.video_ids()[:20]})")
    failed = 0
    for vid in ids:
        try:
            _report_stored(ds.store_video(vid, "move" if move else "copy", roots=root))
        except (OSError, ValueError, KeyError) as e:
            failed += 1
            typer.echo(f"{vid}: FAILED, left as it was: {e}", err=True)
    if failed:
        raise typer.Exit(1)


@_command("index")
def index_cmd(path: DatasetPath, video_ids: list[str] = typer.Argument(None, help="Videos to index. Default: all that have no index yet."),
              video_path: Optional[Path] = typer.Option(None, help="Video file, if the recorded path is stale (one video only)."),
              root: list[Path] = typer.Option([], help="Folder(s) to search for the videos by file name."),
              force: bool = typer.Option(False, help="Rebuild indexes that already exist."),
              no_verify: bool = typer.Option(False, "--no-verify", help="Do not check the file's hash against the registered one (faster).")):
    """Make (or rebuild) the frame index of registered videos: per-frame timestamps and keyframes, read without decoding."""
    from .probe import file_hash, probe_frame_index, reconcile_frame_count
    ds = Dataset.open(path)
    ids = list(video_ids or [v for v in ds.video_ids() if force or ds.frame_index(v) is None])
    if video_path is not None and len(ids) != 1:
        raise typer.BadParameter("--video-path needs exactly one video id")
    failed = 0
    for vid in ids:
        try:
            meta = ds.video(vid)
            file = _resolve_video(ds, vid, video_path, root)
            if meta.content_hash and not no_verify and file_hash(file) != meta.content_hash:
                raise ValueError(f"{file.name} is not the file that was registered (hash differs)")
            index = probe_frame_index(file, content_hash=meta.content_hash)
            fixed = reconcile_frame_count(meta, index)
            if fixed is not meta:
                ds.add_video(fixed, exist_ok=True)
            ds.set_frame_index(vid, index)
        except (KeyError, FileNotFoundError, ValueError, RuntimeError, typer.BadParameter) as e:
            typer.echo(f"[error] {vid}: {e}")
            failed += 1
            continue
        st = index.interval_stats()
        typer.echo(f"indexed {vid}: {index.frame_count} frames, keyframe every {st['median']} frames (longest {st['max']})")
    if not ids:
        typer.echo("nothing to do: every video already has an index (use --force to rebuild)")
    raise typer.Exit(1 if failed else 0)


def _ints(text: str, n: int, what: str) -> list[int]:
    try:
        vals = [int(x) for x in text.split(",")]
    except ValueError:
        vals = []
    if len(vals) != n:
        raise typer.BadParameter(f"{what} must be {n} comma-separated integers")
    return vals


@_command("derive-view")
def derive_view(path: DatasetPath, video_id: str, view_id: str,
                label: list[str] = typer.Option([], help="Only these labels (repeat for several)."),
                origin: list[str] = typer.Option([], help="Only rows with these origins (repeat for several).")):
    """Copy the whole-frame rows that lie inside a view (frames, region, labels) into that view. Safe to run again."""
    r = Dataset.open(path).derive_view_rows(video_id, view_id, labels=label or None, origins=origin or None)
    typer.echo(f"copied {r['copied']} row(s) into view {view_id}; already there {r['already_derived']}; not copied: "
               f"{r['skipped_partial']} partly outside the region, {r['skipped_outside']} outside it, "
               f"{r['skipped_label']} label not allowed, {r['skipped_frames']} outside the frames")


@_command()
def tracks(path: DatasetPath, video_id: str, view: Optional[str] = typer.Option(None, help="Tracks made in this view (default: whole-frame rows)."),
           json_out: bool = JSON_OPT):
    """List the tracks of a video: label, frames, how many rows, mean confidence and review status of each."""
    rows = Dataset.open(path).tracks(video_id, view_id=view)
    if json_out:
        return _emit({"video_id": video_id, "tracks": rows})
    if not rows:
        typer.echo("no tracks" + (f" in view '{view}'" if view else ""))
    for r in rows:
        conf = f"{r['mean_confidence']:.2f}" if r["mean_confidence"] is not None else "-"
        st = ", ".join(f"{k}={v}" for k, v in sorted(r["statuses"].items()))
        typer.echo(f"track {r['track_id']:>5}  {','.join(r['labels']):<16} frames {r['first_frame']}-{r['last_frame']:<7} "
                   f"{r['n_rows']:>5} rows  conf {conf:>4}  {st}")


@_command()
def review(path: DatasetPath, video_id: str, track: list[int] = typer.Option(..., help="Track id to change (repeat for several)."),
           status: str = typer.Option(..., help="unreviewed, approved or rejected."),
           view: Optional[str] = typer.Option(None, help="The track was made in this view (default: whole-frame rows).")):
    """Approve or reject whole tracks at once."""
    ds = Dataset.open(path)
    n = sum(ds.update_track(video_id, t, view_id=view, status=status) for t in track)
    typer.echo(f"set {n} row(s) of {len(track)} track(s) to {status}")


@_command("add-labels")
def add_labels(path: DatasetPath, labels: list[str]):
    """Add labels to the shared vocabulary."""
    names = [n.strip() for item in labels for n in item.split(",") if n.strip()]      # 'a b' and 'a,b' both work
    if not names:
        raise typer.BadParameter("give at least one label name")
    added = Dataset.open(path).add_labels(names)
    typer.echo(f"added {len(added)} label(s): {', '.join(added) or '(all already existed)'}")


@_command("add-view")
def add_view(path: DatasetPath, view_id: str, video_id: str,
             region: Optional[str] = typer.Option(None, help="x,y,width,height in displayed pixels"),
             frames: list[str] = typer.Option([], help="first,last frame (inclusive); repeat for several time windows"),
             output_size: Optional[str] = typer.Option(None, help="width,height the crop is resized to, if resized"),
             labels: Optional[str] = typer.Option(None, help="comma-separated labels allowed in this view")):
    """Define a crop and/or time ranges of a video."""
    spec: dict = {"view_id": view_id, "video_id": video_id}
    if region:
        x, y, w, h = _ints(region, 4, "--region")
        spec["region"] = {"x": x, "y": y, "width": w, "height": h}
    if len(frames) == 1:
        spec["frame_range"] = tuple(_ints(frames[0], 2, "--frames"))
    elif frames:
        spec["frame_ranges"] = [tuple(_ints(f, 2, "--frames")) for f in frames]
    if output_size:
        spec["output_size"] = tuple(_ints(output_size, 2, "--output-size"))
    if labels:
        spec["allowed_labels"] = [l.strip() for l in labels.split(",") if l.strip()]
    v = Dataset.open(path).add_view(spec)
    typer.echo(f"added view {v.view_id} on {v.video_id}")


def _resolve_video(ds: Dataset, video_id: str, video_path: Optional[Path], roots: list[Path]) -> Path:
    p = video_path or ds.resolve_video_path(video_id, roots)
    if p is None:
        raise typer.BadParameter(f"cannot find the video for '{video_id}'; pass --video-path or --root")
    return Path(p)


@_command()
def preview(path: DatasetPath, video_id: str, out: Path = typer.Option(Path("preview_out"), help="Output folder."),
            frames: Optional[str] = typer.Option(None, help="e.g. '0-100,250'. Default: a spread of annotated frames."),
            every: int = typer.Option(1, help="With --frames, keep every Nth frame."),
            view: Optional[str] = typer.Option(None, help="Show this view's crop and only its annotations."),
            mp4: bool = typer.Option(False, help="Write one MP4 instead of PNG images."),
            video_path: Optional[Path] = typer.Option(None, help="Video file, if the recorded path is stale."),
            root: list[Path] = typer.Option([], help="Folder(s) to search for the video by file name."),
            color: Optional[str] = typer.Option(None, help="Box colour: 'red', '#ff8800' or '255,136,0' for all labels, "
                                                            "or per label: 'person=red;car=#00ff00'. Default: one colour per label."),
            thickness: Optional[int] = typer.Option(None, help="Box line width in pixels. Default: scales with the video."),
            font_scale: Optional[float] = typer.Option(None, help="Label text size, e.g. 0.8. Default: scales with the video."),
            labels: bool = typer.Option(True, "--labels/--no-labels", help="Write label text next to boxes."),
            outline: bool = typer.Option(True, "--outline/--no-outline", help="Dark border around boxes and text.")):
    """Draw the annotations on frames of the real video, to check they line up. Needs OpenCV (the video extra)."""
    from .preview import PreviewStyle, count_drawn, parse_colors, parse_frames, render_preview
    ds = Dataset.open(path)
    meta = ds.video(video_id)
    try:
        chosen = parse_frames(frames, meta.frame_count)[::max(every, 1)] if frames else None
        default_color, label_colors = parse_colors(color) if color else (None, {})
        style = PreviewStyle(color=default_color, label_colors=label_colors, thickness=thickness, font_scale=font_scale,
                             show_labels=labels, outline=outline)
        written = render_preview(ds, video_id, out, frames=chosen, video_path=_resolve_video(ds, video_id, video_path, root),
                                 view_id=view, mp4=mp4, style=style)
    except (ImportError, FileNotFoundError, ValueError, IndexError) as e:
        typer.echo(f"[error] {e}")
        raise typer.Exit(1)
    typer.echo(f"wrote {len(written)} file(s) to {out}")
    rows = ds.annotations(video_id, view_id=view).to_pylist()
    shown = chosen if chosen is not None else None
    if shown is not None:
        n, busy = count_drawn(rows, shown)
        typer.echo(f"{n} of {len(rows)} annotation(s) are active on the {len(shown)} frame(s) shown ({busy} frame(s) have any)")
        if rows and not n:
            first = sorted({r["start_frame"] for r in rows})[:8]
            typer.echo(f"[note] none of the shown frames has an annotation. Annotated frames start at: {first}. "
                       f"With --every N only every Nth frame is drawn, so a single-frame box can be skipped.")
    elif not rows:
        typer.echo("[note] this video has no annotations" + (f" in view '{view}'" if view else "") + ", so frames are plain.")


_LONG_GOP = 30   # mean frames decoded per random access above which check-video suggests re-encoding


def _same_times(a, b) -> bool:
    """Whether two frame indexes put every frame at the same time (within half a frame), whatever their time bases."""
    if a.frame_count != b.frame_count:
        return False
    import numpy as np
    ta = np.asarray(a.pts, np.float64) * (a.timebase.num / a.timebase.den)
    tb = np.asarray(b.pts, np.float64) * (b.timebase.num / b.timebase.den)
    gaps = np.diff(ta)
    return bool(np.all(np.abs(ta - tb) <= 0.5 * (gaps.min() if len(gaps) else 1.0)))


def reencode_command(meta, name: str = "input.mp4") -> str:
    """The ffmpeg command that re-encodes a video with a keyframe every 30 frames, keeping frame timing and audio."""
    stem = name.rsplit(".", 1)[0]
    timing = " -fps_mode passthrough" if meta.is_vfr else ""
    return f"ffmpeg -i {name} -c:v libx264 -crf 18 -g {_LONG_GOP} -keyint_min {_LONG_GOP}{timing} -c:a copy {stem}_gop{_LONG_GOP}.mp4"


@_command("check-video")
def check_video_cmd(path: DatasetPath, video_id: str, video_path: Optional[Path] = typer.Option(None, help="Video file, if the recorded path is stale."),
                    root: list[Path] = typer.Option([], help="Folder(s) to search for the video by file name."),
                    hash: bool = typer.Option(False, help="Also verify the content hash (reads the whole file)."),
                    seek: bool = typer.Option(False, help="Also test that random-access seeking returns exactly the "
                                                          "right frames (decodes the whole video once).")):
    """Check that the video file on disk matches the metadata, and report how costly random access is (keyframe spacing)."""
    from .frames import check_video, seek_mismatches
    from .probe import probe_frame_index
    ds = Dataset.open(path)
    try:
        file = _resolve_video(ds, video_id, video_path, root)
        meta = ds.video(video_id)
        problems = check_video(file, meta, verify_hash=hash)
    except (ImportError, FileNotFoundError, ValueError) as e:
        typer.echo(f"[error] {e}")
        raise typer.Exit(1)
    stored = ds.frame_index(video_id)
    try:
        index = probe_frame_index(file, content_hash=meta.content_hash)      # the file we were given, not the stored copy
    except (ValueError, RuntimeError) as e:
        index = None
        typer.echo(f"[note] could not read the file's keyframes and timestamps: {e}")
    if index is not None and stored is not None:
        if not _same_times(stored, index):
            problems.append("frame timestamps differ from the stored frame index: this file is a different encoding, or was re-timed")
    for p in problems:
        typer.echo(f"[error] {p}")
    if problems:
        typer.echo(f"{len(problems)} problem(s)")
        raise typer.Exit(1)
    typer.echo("ok: file matches the metadata (frame count, size" + (", content hash)" if hash else ")"))
    if not hash and meta.content_hash:
        typer.echo("[note] the content hash was not checked. A file with the same frames, size and timing but different pixels (a re-encode, "
                   "a flipped copy) passes; add --hash to confirm it is the identical file.")
    if stored is None and index is not None:
        typer.echo(f"[note] {video_id} has no stored frame index; run `vidlabel index {path}` to add one "
                   f"(needed to seek in variable-frame-rate video and to plan reads)")
    elif stored is not None and index is not None and stored.keyframes != index.keyframes:
        typer.echo("[note] this file's keyframes differ from the stored index: it was re-encoded. Labels still line up if the "
                   "frames are the same, but the stored index describes the original; register this file as a new video to use it.")
    if index is not None:
        st = index.interval_stats()
        typer.echo(f"keyframes: every {st['median']} frames (shortest {st['min']}, longest {st['max']}); a random frame "
                   f"decodes about {st['mean_cost']:.0f} frames")
        if st["mean_cost"] > _LONG_GOP:
            typer.echo(f"[note] keyframes are far apart, so random access is slow (VideoStream, which reads in order, is "
                       f"unaffected). To make it faster, re-encode with a keyframe every {_LONG_GOP} frames:\n"
                       f"    {reencode_command(meta, file.name)}\n"
                       f"  Re-encoding changes the pixels slightly and makes a different (usually larger) file: register the result as a new "
                       f"video. Or build a frame cache for the frames you train on: `vidlabel cache`.")
    if seek:
        n = meta.frame_count
        positions = sorted({int(n * q / 40) for q in range(40)} | {n - 1})
        try:
            bad = seek_mismatches(file, meta, positions, index=ds.frame_index(video_id))
        except (ImportError, FileNotFoundError, ValueError) as e:
            typer.echo(f"[error] {e}")
            raise typer.Exit(1)
        has_index = ds.frame_index(video_id) is not None
        if bad or (meta.is_vfr and not has_index):
            why = "the file is variable frame rate and has no frame index" if not bad else f"frames {bad[:6]} differ"
            typer.echo(f"[note] seeking is not frame-exact for this file ({why}). Random access will decode from the "
                       f"start and be slow; VideoStream is unaffected. `vidlabel index` fixes variable frame rate.")
        else:
            typer.echo(f"ok: seeking is frame-exact at {len(positions)} positions"
                       + (" (using the frame index)" if has_index else ""))
    raise typer.Exit(0)


@_command("cache")
def cache_cmd(path: DatasetPath, out: Path,
              release: str = typer.Option("latest", help="Release to take the frames from: 'latest', a release id, or 'none' for the live annotations."),
              view: Optional[str] = typer.Option(None, help="Only the frames this view samples."),
              frames: str = typer.Option("annotated", help="'annotated' (frames with annotations) or 'all'."),
              format: str = typer.Option("jpg", help="'jpg' (small, slightly lossy) or 'png' (exact pixels, larger)."),
              quality: int = typer.Option(95, help="JPEG quality, 1-100."),
              root: list[Path] = typer.Option([], help="Folder(s) to search for the videos by file name."),
              overwrite: bool = typer.Option(False, help="Re-decode frames that are already cached.")):
    """Save the frames a training run will use as image files, so random access is a file read. The cache is derived data:
    delete and rebuild it any time. Pass it to FrameSamples(cache=...)."""
    from .cache import FrameCache
    from .samples import FrameSamples
    try:
        samples = FrameSamples(Dataset.open(path), release=None if release == "none" else release, view_id=view,
                               frames=frames, roots=root)
        _, st = FrameCache.build(samples, out, format=format, quality=quality, overwrite=overwrite)
    except (ImportError, FileNotFoundError, ValueError, OSError) as e:
        typer.echo(f"[error] {e}")
        raise typer.Exit(1)
    typer.echo(f"cached {st.written} frame(s) in {st.seconds:.1f}s ({st.bytes / 1e6:.1f} MB, {st.mean_kb:.0f} KB each)"
               + (f"; {st.skipped} were already there" if st.skipped else "") + f" -> {out}")
    if format == "jpg":
        typer.echo("[note] jpg is lossy: pixels differ slightly from the video. Use --format png for exact pixels.")


@_command()
def query(path: DatasetPath, video_id: str,
          kind: Optional[str] = typer.Option(None, help="box, mask or marker."), label: Optional[str] = typer.Option(None, help="Only this label."),
          status: Optional[str] = typer.Option(None, help="unreviewed, approved or rejected."), origin: Optional[str] = typer.Option(None, help="human, model, imported, ..."),
          track: Optional[int] = typer.Option(None, help="Only this track id."), frames: Optional[str] = typer.Option(None, help="A frame range such as 100-200."),
          view: Optional[str] = typer.Option(None, help="Rows made in this view (default: whole-frame rows)."),
          limit: int = typer.Option(100, help="At most this many rows."), offset: int = typer.Option(0, help="Skip this many rows first.")):
    """Print the annotations of one video as JSON (ids are strings; mask pixels are left out). For scripts and agents."""
    ds = Dataset.open(path)
    ids = ds.video_ids()
    if video_id not in ids:
        hint = " The second argument is a video id, not a file path." if any(c in video_id for c in "/\\") or "." in video_id else ""
        raise ValueError(f"no video '{video_id}' in this dataset.{hint} Video ids: {ids[:20]}")
    ds.video(video_id)
    if label is not None and label not in {l.name for l in ds.vocab.labels}:
        raise ValueError(f"no label '{label}'. Labels: {[l.name for l in ds.vocab.labels]}")
    if view is not None and view not in ds.view_ids():
        raise ValueError(f"no view '{view}'. Views: {ds.view_ids()}")
    kw: dict = {"view_id": [view]}
    for k, v in (("kind", kind), ("label", label), ("status", status), ("origin", origin), ("track_id", track)):
        if v is not None:
            kw[k] = v
    if frames:
        a, _, b = frames.partition("-")
        try:
            kw["frames"] = (int(a), int(b or a))
        except ValueError:
            raise ValueError(f"--frames must look like 100-200, not '{frames}'") from None
    rows = ds.annotations(video_id, **kw).to_pylist()
    part = rows[max(0, offset):max(0, offset) + max(1, limit)]
    out = [{k: (str(v) if k == "annotation_id" else v) for k, v in r.items() if k not in ("mask", "mask_codec", "mask_b64") and v is not None} | {"has_mask": r.get("mask") is not None}
           for r in part]
    _emit({"video_id": video_id, "total": len(rows), "offset": max(0, offset), "returned": len(out), "rows": out})


@_command()
def mcp(path: DatasetPath,
        name: str = typer.Option("agent", help="Who the agent is; its proposals are made by 'agent:NAME'.")):
    """Serve the dataset to an AI agent over MCP (standard input and output). The agent can read and propose, never commit."""
    from .mcp_server import serve
    Dataset.open(path)                                       # fail now, in plain words, if this is not a dataset
    serve(path, name)


@_command()
def ui(path: Annotated[Path, typer.Argument(parser=_dataset_arg, autocompletion=_complete_dataset, help="The dataset folder, or a name in the store (a folder that is not a dataset yet starts in setup mode).")] = Path("."),
       host: str = typer.Option("127.0.0.1", help="Address to listen on. The default is this computer only; use 0.0.0.0 to share on your network."),
       port: int = typer.Option(8765, help="Port. If it is busy the next free one is used."),
       no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser window."),
       fs_root: Optional[list[Path]] = typer.Option(None, "--fs-root", help="Only allow the file picker inside this folder (repeat for more). Required for file access when sharing."),
       token: Optional[str] = typer.Option(None, help="Use this access token instead of a random one (so a shared address stays the same).")):
    """Open the local web interface. Needs the "ui" extra of the vidlabel package (see the installation guide)."""
    try:
        import uvicorn
        from .ui.app import create_app
    except ImportError as e:
        typer.echo(f'[error] the web interface needs extra packages: pip install "vidlabel[ui]"  ({e})')
        raise typer.Exit(1)
    import secrets
    import socket
    import threading
    import webbrowser
    for p in range(port, port + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1" if host in ("127.0.0.1", "localhost") else host, p)) != 0:
                port = p
                break
    else:
        typer.echo(f"[error] no free port between {port} and {port + 19}")
        raise typer.Exit(1)
    token = token or secrets.token_urlsafe(24)
    application = create_app(path, token=token, host=host, port=port, fs_roots=fs_root)
    shown = "localhost" if host in ("127.0.0.1", "localhost") else host
    url = f"http://{shown}:{port}/?token={token}"
    typer.echo(f"vidlabel interface for {path.resolve()}\n  open: {url}\n  stop: Ctrl+C")
    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo("[note] shared on your network: anyone with this address can change the dataset. File access is "
                   + ("limited to --fs-root folders." if fs_root else "off (add --fs-root FOLDER to allow one)."))
    if not no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(application, host=host, port=port, log_level="warning")


@_command(dataset=False)
def schema(out: Optional[Path] = typer.Option(None, help="Write the JSON Schema to this file instead of printing it.")):
    """Print (or write) the JSON Schema of the spec."""
    from vidlabel_spec import json_schema, write_json_schema
    if out:
        write_json_schema(out)
        typer.echo(f"wrote {out}")
    else:
        typer.echo(json.dumps(json_schema(), indent=2))


if __name__ == "__main__":
    app()

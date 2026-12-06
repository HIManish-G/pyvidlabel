"""Keeping the videos inside the dataset (copy / move) and inside a release: correctness, and what happens when things go wrong."""
import errno
import json
import os
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner
from vidlabel import Compiled, Dataset, VideoMetadata
from vidlabel.cli import app
from vidlabel_spec import VideoSource
from vidlabel.storage import sha256_file

run = CliRunner().invoke


def _video_file(folder: Path, name: str = "clip.mp4", size: int = 3_000_000, seed: int = 1) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(bytes((i * seed) % 251 for i in range(256)) * (size // 256))
    return p


@pytest.fixture
def env(tmp_path):
    """A dataset with two videos whose files live in an 'inbox' folder outside it."""
    inbox = tmp_path / "inbox"
    ds = Dataset.create(tmp_path / "ds")
    ds.add_labels(["a"])
    files = {}
    for vid, seed in (("v1", 3), ("v2", 7)):
        f = _video_file(inbox, f"{vid}.mp4", seed=seed)
        files[vid] = f
        ds.add_video(VideoMetadata(video_id=vid, frame_count=50, fps={"num": 25, "den": 1}, width=64, height=48,
                                   content_hash=sha256_file(f), sources=[{"uri": str(f)}]))
        ds.add_annotations([{"kind": "box", "label": "a", "start_frame": i, "box": (1, 1, 9, 9), "origin": "human"} for i in range(5)], vid)
    return ds, files, tmp_path


def _sources(ds, vid):
    return [s.uri for s in ds.video(vid).sources]


def test_by_default_nothing_is_moved_or_copied(env):
    ds, files, root = env
    assert not (ds.path / "media").exists() and files["v1"].exists()
    assert ds.resolve_video_path("v1") == files["v1"]


def test_copy_puts_a_verified_copy_inside_and_keeps_the_original(env):
    ds, files, _ = env
    r = ds.store_video("v1", "copy")
    dest = ds.path / "media" / "v1" / "v1.mp4"
    assert r["action"] == "copied" and r["path"] == "media/v1/v1.mp4" and r["left_behind"] is None
    assert dest.read_bytes() == files["v1"].read_bytes() and files["v1"].exists()
    assert _sources(ds, "v1") == ["media/v1/v1.mp4", str(files["v1"])]          # the inside copy first, the original kept as provenance
    assert ds.resolve_video_path("v1") == dest
    assert not list(dest.parent.glob(".*.part"))
    assert ds.validate() == []


def test_move_takes_the_file_into_the_dataset_and_drops_the_old_place(env):
    ds, files, _ = env
    before = files["v2"].read_bytes()
    r = ds.store_video("v2", "move")
    assert r["action"] == "moved" and not files["v2"].exists()
    assert (ds.path / "media" / "v2" / "v2.mp4").read_bytes() == before
    assert _sources(ds, "v2") == ["media/v2/v2.mp4"]


def test_move_across_file_systems_copies_verifies_then_deletes(env, monkeypatch):
    ds, files, _ = env
    monkeypatch.setattr("vidlabel.storage.same_device", lambda a, b: False)
    seen = []
    r = ds.store_video("v1", "move", progress=lambda done, total: seen.append((done, total)))
    assert r["action"] == "moved" and not files["v1"].exists() and seen and seen[-1][0] == seen[-1][1]
    assert sha256_file(ds.path / "media" / "v1" / "v1.mp4") == ds.video("v1").content_hash


def test_storing_twice_changes_nothing(env):
    ds, files, _ = env
    ds.store_video("v1", "copy")
    meta, stamp = ds.video("v1"), (ds.path / "media" / "v1" / "v1.mp4").stat().st_mtime_ns
    assert ds.store_video("v1", "copy")["action"] == "already" and ds.store_video("v1", "move")["action"] == "already"
    assert ds.video("v1") == meta and (ds.path / "media" / "v1" / "v1.mp4").stat().st_mtime_ns == stamp and files["v1"].exists()


def test_the_dataset_folder_can_be_moved_with_its_videos(env):
    ds, files, root = env
    ds.store_video("v1", "move")
    ds.store_video("v2", "copy")
    shutil.rmtree(root / "inbox")                                          # the old places are gone for good
    moved = root / "elsewhere" / "renamed"
    moved.parent.mkdir()
    shutil.move(str(ds.path), str(moved))
    ds2 = Dataset.open(moved)
    assert ds2.resolve_video_path("v1") == moved / "media" / "v1" / "v1.mp4" and ds2.resolve_video_path("v2").exists()


def test_a_file_that_differs_from_the_registered_one_is_refused_and_nothing_is_left(env):
    ds, files, _ = env
    files["v1"].write_bytes(b"not the registered video" * 1000)
    meta = ds.video("v1")
    with pytest.raises(ValueError, match="does not match the file that was registered"):
        ds.store_video("v1", "copy")
    assert ds.video("v1") == meta and not (ds.path / "media").exists()        # nothing, not even an empty folder, is left
    assert files["v1"].exists()
    with pytest.raises(ValueError):
        ds.store_video("v1", "move")
    assert files["v1"].exists() and ds.video("v1") == meta


def test_a_different_file_already_at_the_destination_is_never_overwritten(env):
    ds, files, _ = env
    dest = ds.path / "media" / "v1" / "v1.mp4"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"something else")
    meta = ds.video("v1")
    with pytest.raises(FileExistsError):
        ds.store_video("v1", "move")
    assert dest.read_bytes() == b"something else" and files["v1"].exists() and ds.video("v1") == meta


def test_a_finished_copy_that_was_not_recorded_is_picked_up_again(env):
    ds, files, _ = env
    dest = ds.path / "media" / "v1" / "v1.mp4"
    dest.parent.mkdir(parents=True)
    shutil.copy(files["v1"], dest)                                         # a run that stopped before it wrote the metadata
    r = ds.store_video("v1", "move")
    assert r["action"] == "reused" and _sources(ds, "v1")[0] == "media/v1/v1.mp4" and not files["v1"].exists()


def test_failing_to_record_the_new_place_puts_everything_back(env, monkeypatch):
    ds, files, _ = env
    meta = ds.video("v1")
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr("vidlabel.dataset._write_json", boom)
    with pytest.raises(OSError):
        ds.store_video("v1", "move")                                       # same file system: a rename that must be undone
    assert files["v1"].exists() and not (ds.path / "media" / "v1" / "v1.mp4").exists()
    with pytest.raises(OSError):
        ds.store_video("v1", "copy")
    assert not (ds.path / "media" / "v1" / "v1.mp4").exists()
    monkeypatch.undo()
    assert ds.video("v1") == meta


def test_an_original_that_cannot_be_deleted_is_reported_not_lost(env, monkeypatch):
    ds, files, _ = env
    monkeypatch.setattr("vidlabel.storage.same_device", lambda a, b: False)
    real = Path.unlink
    def unlink(self, *a, **k):
        if self == files["v1"]:
            raise PermissionError("read-only")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", unlink)
    r = ds.store_video("v1", "move")
    assert r["left_behind"] == str(files["v1"]) and (ds.path / "media" / "v1" / "v1.mp4").exists()
    assert _sources(ds, "v1")[0] == "media/v1/v1.mp4"


def test_not_enough_disk_space_is_reported_before_anything_is_written(env, monkeypatch):
    ds, files, _ = env
    monkeypatch.setattr("vidlabel.storage.same_device", lambda a, b: False)
    monkeypatch.setattr("shutil.disk_usage", lambda p: shutil._ntuple_diskusage(10**9, 10**9 - 1000, 1000))
    with pytest.raises(OSError, match="not enough space") as e:
        ds.store_video("v1", "copy")
    assert e.value.errno == errno.ENOSPC
    assert not list((ds.path / "media").rglob("*.part")) and files["v1"].exists()


def test_a_missing_file_says_where_it_looked_and_roots_find_it_by_name(env):
    ds, files, root = env
    new_home = root / "other"
    new_home.mkdir()
    shutil.move(str(files["v1"]), str(new_home / "v1.mp4"))
    with pytest.raises(FileNotFoundError, match="cannot find the file of video 'v1'"):
        ds.store_video("v1", "copy")
    assert ds.store_video("v1", "copy", roots=[new_home])["action"] == "copied"
    with pytest.raises(KeyError):
        ds.store_video("nope", "copy")
    with pytest.raises(ValueError):
        ds.store_video("v1", "link")


def test_a_relative_source_cannot_climb_out_of_the_dataset(env):
    ds, files, root = env
    (root / "secret.mp4").write_bytes(b"x")
    meta = ds.video("v1")
    ds.add_video(meta.model_copy(update={"sources": [VideoSource(uri="../secret.mp4")]}), exist_ok=True)
    assert ds.resolve_video_path("v1") is None


# ---- releases ----

def test_a_release_can_carry_its_videos_and_keeps_its_id(env):
    ds, files, root = env
    plain, _ = ds.build()
    rel, out = ds.build(copy_videos=True)
    assert rel.release_id == plain.release_id                                # the id depends on the table only
    assert sorted(p.name for p in (out / "videos").iterdir()) == ["v1", "v2"]
    for vid in ("v1", "v2"):
        assert (out / "videos" / vid / f"{vid}.mp4").read_bytes() == files[vid].read_bytes()
        meta = VideoMetadata.model_validate_json((out / "videos" / vid / "metadata.json").read_text())
        assert [s.uri for s in meta.sources] == [f"videos/{vid}/{vid}.mp4"]
    on_disk = json.loads((out / "release.json").read_text())
    assert on_disk["extra"]["videos_bundled"] == ["v1", "v2"]
    for name, digest in on_disk["files"].items():                           # every listed file has the hash that is recorded
        assert sha256_file(out / name) == digest, name
    assert b"\r\n" not in (out / "videos" / "v1" / "metadata.json").read_bytes()      # written byte for byte on every platform
    c = Compiled(out)
    assert c.bundled_videos == ["v1", "v2"] and c.video_path("v1") == out / "videos" / "v1" / "v1.mp4" and c.video_path("zz") is None
    assert not list(out.rglob("*.part")) and not list(out.rglob("*.tmp"))


def test_a_bundled_release_still_reads_when_the_original_files_are_gone(env):
    ds, files, root = env
    _, out = ds.build(copy_videos=True)
    for f in files.values():
        f.unlink()
    assert ds.resolve_video_path("v1") is None
    assert ds.resolve_video_path("v1", roots=[out / "videos"]) == out / "videos" / "v1" / "v1.mp4"


def test_a_release_only_carries_the_videos_it_uses(env):
    ds, files, _ = env
    _, out = ds.build(video_ids=["v2"], copy_videos=True)
    assert [p.name for p in (out / "videos").iterdir()] == ["v2"]
    _, out2 = ds.build(video_ids=["v1"], kinds=["marker"], copy_videos=True)     # no rows at all in this release
    assert not (out2 / "videos").exists() or not list((out2 / "videos").iterdir())


def test_bundling_can_be_added_to_a_release_built_without_it_and_repeated(env):
    ds, files, _ = env
    plain, out = ds.build()
    assert not (out / "videos").exists() and Compiled(out).bundled_videos == []
    ds.build(copy_videos=True)
    stamp = (out / "videos" / "v1" / "v1.mp4").stat().st_mtime_ns
    ds.build(copy_videos=True)
    assert (out / "videos" / "v1" / "v1.mp4").stat().st_mtime_ns == stamp and Compiled(out).bundled_videos == ["v1", "v2"]


def test_a_missing_video_stops_bundling_before_anything_is_copied(env):
    ds, files, _ = env
    files["v2"].unlink()
    with pytest.raises(FileNotFoundError, match=r"no file found for \['v2'\]"):
        ds.build(copy_videos=True)
    assert not list((ds.path / "compiled").rglob("videos"))


def test_bundling_a_video_that_is_already_inside_the_dataset(env):
    ds, files, _ = env
    ds.store_video("v1", "move")
    ds.store_video("v2", "move")
    _, out = ds.build(copy_videos=True)
    assert (out / "videos" / "v1" / "v1.mp4").exists() and (ds.path / "media" / "v1" / "v1.mp4").exists()


# ---- command line ----

def test_cli_add_video_flags_and_collect(env):
    ds, files, root = env
    r = run(app, ["add-video", str(ds.path), str(files["v1"]), "--copy", "--move"])
    assert r.exit_code != 0 and "not both" in r.output
    res = run(app, ["collect", str(ds.path)])
    assert res.exit_code != 0 and "exactly one" in res.output
    res = run(app, ["collect", str(ds.path), "v1", "--copy"])
    assert res.exit_code == 0 and "v1: copied to media/v1/v1.mp4" in res.output and files["v1"].exists()
    res = run(app, ["collect", str(ds.path), "--move"])                      # all: v1 is already inside, v2 is moved
    assert res.exit_code == 0 and "already inside" in res.output and "v2: moved to" in res.output and not files["v2"].exists()
    assert Dataset.open(ds.path).resolve_video_path("v2") == ds.path / "media" / "v2" / "v2.mp4"
    res = run(app, ["collect", str(ds.path), "zz", "--copy"])
    assert res.exit_code == 1 and "no video 'zz'" in res.output


def test_cli_collect_goes_on_after_a_failure_and_exits_1(env):
    ds, files, _ = env
    files["v1"].unlink()
    res = run(app, ["collect", str(ds.path), "--copy"])
    assert res.exit_code == 1 and "v1: FAILED, left as it was" in res.output and "v2: copied to" in res.output
    assert (ds.path / "media" / "v2" / "v2.mp4").exists() and not (ds.path / "media" / "v1").exists()


def test_cli_build_copy_json(env):
    ds, files, _ = env
    r = run(app, ["build", str(ds.path), "--copy", "--json"])
    out = json.loads(r.output)
    assert r.exit_code == 0 and out["videos_bundled"] == ["v1", "v2"] and (Path(out["path"]) / "videos" / "v1" / "v1.mp4").exists()
    r = run(app, ["build", str(ds.path), "--json"])
    assert json.loads(r.output)["videos_bundled"] == ["v1", "v2"]          # the release folder still carries them
    files["v1"].unlink()
    shutil.rmtree(ds.path / "compiled")
    r = run(app, ["build", str(ds.path), "--copy", "--json"])
    assert r.exit_code == 1 and "no file found for ['v1']" in json.loads(r.output)["error"]


def test_cli_add_video_copy_with_a_real_file(tmp_path):
    import shutil as sh
    if sh.which("ffmpeg") is None or sh.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")
    from test_ui_server import make_video
    vp = make_video(tmp_path / "in" / "clip.mp4", n=20) if (tmp_path / "in").mkdir() is None else None
    ds = Dataset.create(tmp_path / "d")
    r = run(app, ["add-video", str(ds.path), str(vp), "--move"])
    assert r.exit_code == 0 and "clip: moved to media/clip/clip.mp4" in r.output, r.output
    assert not vp.exists() and Dataset.open(ds.path).video("clip").sources[0].uri == "media/clip/clip.mp4"
    assert Dataset.open(ds.path).video("clip").content_hash == sha256_file(ds.path / "media" / "clip" / "clip.mp4")
    r = run(app, ["add-video", str(ds.path), str(tmp_path / "gone.mp4"), "--copy"])
    assert r.exit_code != 0

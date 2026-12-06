"""The shared store of named datasets, the active dataset, and shell completion. Opt-in: nothing here changes a plain path."""
import json
import os

import pytest
from typer.testing import CliRunner
from vidlabel import Dataset, store
from vidlabel.cli import app

run = CliRunner().invoke


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDLABEL_HOME", str(tmp_path / "vlhome"))
    monkeypatch.delenv("VIDLABEL_DATASET", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path / "vlhome"


def test_nothing_is_created_until_asked(home):
    assert store.names() == [] and store.active_ref() is None
    assert not home.exists()


def test_init_with_a_name_creates_it_in_the_store(home):
    r = run(app, ["init", "--name", "street-cams"])
    assert r.exit_code == 0, r.output
    assert (home / "datasets" / "street-cams" / "manifest.json").is_file()
    assert store.names() == ["street-cams"] and store.has("street-cams")
    assert store.active_ref() is None                                   # creating does not activate


def test_init_needs_exactly_one_of_path_and_name(tmp_path):
    assert run(app, ["init"]).exit_code != 0
    assert run(app, ["init", "x", "--name", "y"]).exit_code != 0
    assert not (tmp_path / "x").exists() and store.names() == []


def test_a_plain_path_still_works_and_stays_out_of_the_store(tmp_path):
    assert run(app, ["init", "local"]).exit_code == 0
    assert (tmp_path / "local" / "manifest.json").exists() and store.names() == []
    assert run(app, ["info", "local"]).exit_code == 0


@pytest.mark.parametrize("bad", ["a/b", "..", ".", "has space", "x:y", ""])
def test_bad_names_are_refused(bad, home):
    r = run(app, ["init", "--name", bad])
    assert r.exit_code != 0
    assert not (home / "datasets").exists() or store.names() == []


def test_a_name_cannot_be_reused(home):
    assert run(app, ["init", "--name", "a"]).exit_code == 0
    r = run(app, ["init", "--name", "a"])
    assert r.exit_code == 1 and "already exists" in r.output


def test_commands_accept_a_name_in_place_of_a_path(home):
    run(app, ["init", "--name", "a"])
    assert run(app, ["add-labels", "a", "cat", "dog"]).exit_code == 0
    assert [l.name for l in Dataset.open(home / "datasets" / "a").vocab.labels] == ["cat", "dog"]


def test_a_folder_that_exists_wins_over_a_name(tmp_path, home):
    run(app, ["init", "--name", "a"])
    Dataset.create(tmp_path / "a")
    Dataset.open(tmp_path / "a").add_labels(["local"])
    assert store.locate("a").resolve() == (tmp_path / "a").resolve()
    assert "vocab: 1" in run(app, ["info", "a"]).output               # the local folder, not the store's empty dataset


def test_activate_and_use_without_naming_a_dataset(home):
    run(app, ["init", "--name", "a"])
    r = run(app, ["activate", "a"])
    assert r.exit_code == 0, r.output
    assert (home / "active").read_text().strip() == "a"
    r = run(app, ["add-labels", "x", "y"])
    assert r.exit_code == 0, r.output
    assert [l.name for l in Dataset.open(home / "datasets" / "a").vocab.labels] == ["x", "y"]
    assert "using dataset 'a'" in r.output                            # always says which dataset it picked


def test_an_explicit_dataset_beats_the_active_one(tmp_path, home):
    run(app, ["init", "--name", "a"])
    run(app, ["init", "other"])
    run(app, ["activate", "a"])
    assert run(app, ["add-labels", "other", "only-here"]).exit_code == 0
    assert [l.name for l in Dataset.open(tmp_path / "other").vocab.labels] == ["only-here"]
    assert Dataset.open(home / "datasets" / "a").vocab.labels == []


def test_active_dataset_fills_in_a_missing_first_argument_with_other_arguments_present(tmp_path, home):
    run(app, ["init", "--name", "a"])
    run(app, ["activate", "a"])
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    r = run(app, ["add-video", str(f)])                                  # fails inside ffprobe, but the dataset was understood
    assert "Missing argument" not in r.output and "unexpected extra" not in r.output.lower()


def test_without_an_active_dataset_a_missing_path_is_an_error(home):
    r = run(app, ["info"])
    assert r.exit_code != 0 and "Missing argument" in r.output


def test_deactivate(home):
    run(app, ["init", "--name", "a"])
    run(app, ["activate", "a"])
    assert run(app, ["deactivate"]).exit_code == 0
    assert store.active_ref() is None
    assert run(app, ["info"]).exit_code != 0


def test_activate_unknown_name_lists_the_known_ones(home):
    run(app, ["init", "--name", "a"])
    r = run(app, ["activate", "nope"])
    assert r.exit_code == 1 and "datasets in the store: a" in r.output
    assert store.active_ref() is None


def test_activate_a_dataset_kept_elsewhere_by_path(tmp_path):
    Dataset.create(tmp_path / "far")
    assert run(app, ["activate", "far"]).exit_code == 0
    assert store.active_ref() == str((tmp_path / "far").resolve())
    assert store.active_path() == (tmp_path / "far").resolve()


def test_the_environment_variable_wins_over_the_file(tmp_path, home, monkeypatch):
    run(app, ["init", "--name", "a"])
    run(app, ["init", "--name", "b"])
    run(app, ["activate", "a"])
    monkeypatch.setenv("VIDLABEL_DATASET", "b")
    assert store.active_ref() == "b" and store.active_source() == "environment"
    assert run(app, ["add-labels", "only-b"]).exit_code == 0
    assert Dataset.open(home / "datasets" / "b").vocab.labels and not Dataset.open(home / "datasets" / "a").vocab.labels


def test_a_deleted_active_dataset_gives_a_clear_error(home):
    import shutil
    run(app, ["init", "--name", "a"])
    run(app, ["activate", "a"])
    shutil.rmtree(home / "datasets" / "a")
    r = run(app, ["info"])
    assert r.exit_code == 1 and "[error]" in r.output


def test_datasets_listing_text_and_json(home):
    run(app, ["init", "--name", "a"])
    run(app, ["init", "--name", "b"])
    run(app, ["activate", "b"])
    j = json.loads(run(app, ["datasets", "--json"]).output)
    assert [d["name"] for d in j["datasets"]] == ["a", "b"] and [d["active"] for d in j["datasets"]] == [False, True]
    assert j["active"] == "b" and j["active_from"] == "file"
    text = run(app, ["datasets"]).output
    assert "* b" in text and "  a" in text


def test_the_active_setting_is_written_atomically_and_leaves_no_temp_files(home):
    run(app, ["init", "--name", "a"])
    run(app, ["activate", "a"])
    assert sorted(p.name for p in home.iterdir()) == ["active", "datasets"]


def test_a_stray_folder_in_the_store_is_not_listed(home):
    run(app, ["init", "--name", "a"])
    (home / "datasets" / "junk").mkdir()
    assert store.names() == ["a"]


def test_shell_completion_offers_store_names(home):
    from vidlabel.cli import _complete_dataset
    run(app, ["init", "--name", "street-cams"])
    run(app, ["init", "--name", "stadium"])
    run(app, ["init", "--name", "zoo"])
    assert _complete_dataset("st") == ["stadium", "street-cams"]
    assert _complete_dataset("") == ["stadium", "street-cams", "zoo"]


def test_real_completion_protocol(home):
    import shutil
    import subprocess
    exe = shutil.which("vidlabel")
    if not exe or os.name == "nt":
        pytest.skip("needs the vidlabel script and a POSIX shell protocol (Windows completes in PowerShell instead)")
    run(app, ["init", "--name", "street-cams"])
    env = dict(os.environ, _VIDLABEL_COMPLETE="complete_bash", COMP_WORDS="vidlabel info str", COMP_CWORD="2")
    out = subprocess.run([exe], env=env, capture_output=True, text=True, timeout=60).stdout
    assert out.split() == ["street-cams"]


def test_help_does_not_pick_up_the_active_dataset(home):
    run(app, ["init", "--name", "a"])
    run(app, ["activate", "a"])
    r = run(app, ["info", "--help"])
    assert r.exit_code == 0 and "using dataset" not in r.output


def test_listing_an_empty_store(home):
    out = run(app, ["datasets"]).output
    assert "no datasets in the store yet" in out and "active: none" in out

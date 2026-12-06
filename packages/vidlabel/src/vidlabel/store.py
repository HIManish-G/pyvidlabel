"""A shared folder of named datasets, and one "active" dataset that commands use when none is named.

Everything here is optional. A dataset is still just a folder, and every command still accepts a path. The store only adds
names: ``vidlabel init --name street-cams`` makes ``<home>/datasets/street-cams``, and ``vidlabel activate street-cams`` makes
later commands use it when they are not given a dataset.

Where things live (``home()``):  the folder in ``$VIDLABEL_HOME`` if set, otherwise ``~/.vidlabel``.

    <home>/datasets/<name>/   datasets created with ``--name``
    <home>/active             the active dataset: a name, or the path of a dataset kept elsewhere

``$VIDLABEL_DATASET`` overrides the ``active`` file for one shell or one program.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from vidlabel_spec._models import _check_id

MANIFEST_FILE = "manifest.json"
HOME_ENV = "VIDLABEL_HOME"
ACTIVE_ENV = "VIDLABEL_DATASET"


def home() -> Path:
    """The folder that holds the store and the active-dataset setting."""
    env = os.environ.get(HOME_ENV, "").strip()
    return Path(os.path.expanduser(env)) if env else Path.home() / ".vidlabel"


def store_dir() -> Path:
    return home() / "datasets"


def check_name(name: str) -> str:
    """A dataset name follows the same rule as a video id, so it is safe as a folder name on every system."""
    try:
        return _check_id(name)
    except ValueError:
        raise ValueError(f"{name!r} is not a usable dataset name: use letters, digits, '.', '_' and '-' only") from None


def path_for(name: str) -> Path:
    return store_dir() / check_name(name)


def is_dataset(path: Path) -> bool:
    return (Path(path) / MANIFEST_FILE).is_file()


def names() -> list[str]:
    """The datasets in the store, sorted."""
    d = store_dir()
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir() and is_dataset(p))


def has(name: str) -> bool:
    try:
        return is_dataset(path_for(name))
    except ValueError:
        return False


def locate(text: str | Path) -> Path:
    """Turn what a person typed into a dataset folder. A folder that exists wins; otherwise a name in the store;
    otherwise the text is returned as a path, so the usual "no such folder" message appears."""
    t = str(text)
    p = Path(os.path.expanduser(t))
    if p.exists():
        return p
    if has(t):
        return path_for(t)
    return p


def create(name: str):
    """Create a new, empty dataset in the store. Refuses a name that is already used."""
    from .dataset import Dataset
    dest = path_for(name)
    if dest.exists():
        raise FileExistsError(f"a dataset named {name!r} already exists in the store ({dest})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return Dataset.create(dest)


# ---------------------------------------------------------------- the active dataset
def _active_file() -> Path:
    return home() / "active"


def active_ref() -> str | None:
    """What is active: a name or a path as it was set, or None. The environment variable wins over the file."""
    env = os.environ.get(ACTIVE_ENV, "").strip()
    if env:
        return env
    try:
        text = _active_file().read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def active_source() -> str | None:
    """Where the active setting comes from: 'environment', 'file' or None."""
    if os.environ.get(ACTIVE_ENV, "").strip():
        return "environment"
    return "file" if active_ref() else None


def active_path() -> Path | None:
    ref = active_ref()
    return locate(ref) if ref else None


def set_active(ref: str | Path) -> Path:
    """Make a dataset the active one. A name in the store is kept as a name; any other folder is kept by its full path."""
    text = str(ref)
    if has(text) and not Path(os.path.expanduser(text)).exists():
        path, keep = path_for(text), text
    else:
        path = Path(os.path.expanduser(text)).resolve()
        keep = str(path)
    if not is_dataset(path):
        near = ", ".join(names()[:8])
        raise FileNotFoundError(f"{text!r} is not a dataset folder or a name in the store"
                                + (f" (datasets in the store: {near})" if near else " (the store is empty)"))
    home().mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=home(), prefix=".active.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(keep + "\n")
        os.replace(tmp, _active_file())
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def clear_active() -> bool:
    """Forget the active dataset. Returns whether there was one in the file."""
    try:
        _active_file().unlink()
        return True
    except FileNotFoundError:
        return False


def listing() -> list[dict]:
    """One row per dataset in the store: name, path, number of videos, and whether it is the active one."""
    act = active_path()
    rows = []
    for n in names():
        p = path_for(n)
        try:
            vids = len(list((p / "videos").iterdir())) if (p / "videos").is_dir() else 0
            spec = json.loads((p / MANIFEST_FILE).read_text(encoding="utf-8")).get("spec_version")
        except (OSError, ValueError):
            vids, spec = None, None
        rows.append({"name": n, "path": str(p), "videos": vids, "spec_version": spec,
                     "active": bool(act) and Path(act).resolve() == p.resolve()})
    return rows

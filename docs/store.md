# The dataset store and the active dataset

A dataset is a folder, and every command accepts a path to it. That does not change. The store is an optional extra for people who
keep several datasets and are tired of typing paths: a shared folder of named datasets, and a way to say "use this one" once.

Nothing is created and no setting is read until you ask for it.

| You want | Use |
|---|---|
| a dataset at a path you choose (default) | `vidlabel init my-data` |
| a named dataset in the store | `vidlabel init --name street-cams` |
| to refer to a stored dataset by name | `vidlabel info street-cams` |
| to stop naming the dataset in every command | `vidlabel activate street-cams` |
| to see what is there | `vidlabel datasets` |

## Where the store is

The store is the folder `datasets` inside the vidlabel home folder: `~/.vidlabel` by default, or the folder named by the
environment variable `VIDLABEL_HOME`.

```
~/.vidlabel/
  datasets/street-cams/     a normal dataset folder
  datasets/stadium/
  active                    the active dataset, if you set one
```

Stored datasets are ordinary dataset folders. You can copy or zip them, and open one by its path as well as by its name. A dataset
kept somewhere else can be made active by its path (`vidlabel activate ./path`) without moving it. Videos are not stored in the home folder unless you ask
([keeping videos with the dataset](storage.md)), and the whole store can be moved with `VIDLABEL_HOME`, for example to a larger disk.

Names follow the rule for video ids: letters, digits, `.`, `_` and `-`.

## Naming a dataset

Wherever a command takes a dataset, you can give a path or a name. If a folder with that name exists in the current directory, the
folder is used; otherwise the name is looked up in the store.

```
vidlabel init --name street-cams
vidlabel add-labels street-cams pedestrian car
vidlabel build street-cams
```

## The active dataset

```
vidlabel activate street-cams       # or: vidlabel activate ./path/to/a/dataset
vidlabel add-labels pedestrian car  # no dataset named: the active one is used
vidlabel info
vidlabel deactivate
```

When a command is run without naming a dataset, it uses the active one and says so on the error stream
(`[using dataset 'street-cams': /home/you/.vidlabel/datasets/street-cams]`), so the output of a command you are reading, or a
program is parsing, stays clean. A dataset you do name always wins over the active one.

To use one dataset for one shell or one program only, set `VIDLABEL_DATASET` to a name or a path. It takes priority over
`vidlabel activate`, and `vidlabel datasets` shows which of the two is in effect.

If the active dataset has been deleted, commands fail with an error that says so. `vidlabel deactivate` clears the setting.

## Tab completion

```
vidlabel --install-completion
```

installs completion for the current shell (bash, zsh, fish and PowerShell). After a restart of the shell, pressing Tab where a dataset
is expected offers the names in the store. Windows `cmd.exe` has no completion; use PowerShell.

## In the web interface

When the interface listens on this computer only, the navigation has a **Datasets** page. It lists the store, opens a dataset
(the page switches to it), makes one the default for commands, and creates a new one by name. A folder that is not a dataset yet
offers the same list when you start the interface in it. `vidlabel ui` with no folder opens the active dataset.

An interface shared over the network does not offer the store, because the store belongs to the person who runs the server.
See [security](security.md).

## From Python

```python
from vidlabel import store

store.names()                    # ['stadium', 'street-cams']
ds = store.create("harbour")     # a new dataset in the store
store.set_active("harbour")
store.active_path()
```

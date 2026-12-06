# Keeping the videos with the dataset

By default a dataset stores annotations and metadata only. Each video's metadata records where its file was seen (`sources`),
and the file stays where it is. That is the right choice while several people or tools use the same footage.

When the work is finished, or when you want a folder you can zip, copy to another machine or hand to someone, you can keep the
video files inside the dataset instead. Nothing is copied or moved unless you ask for it.

| You want | Use |
|---|---|
| leave the videos where they are (default) | nothing |
| keep a copy in the dataset, original untouched | `--copy` |
| relocate the file into the dataset | `--move` |
| a release that carries its own videos | `vidlabel build --copy` |

## Where the files go

```
my-dataset/
  manifest.json
  videos/<video_id>/…            annotations and metadata, as always
  media/<video_id>/<file name>   the video file, when you stored it
  compiled/<release_id>/
    annotations.parquet …
    videos/<video_id>/…          only when the release was built with --copy
```

The video's recorded source becomes the relative path `media/<video_id>/<file name>`. A relative source is read relative to the
dataset folder, so the dataset keeps working when the folder is renamed, moved or copied to another machine.

## Register a video and store it

```
vidlabel add-video my-dataset clip.mp4 --copy
vidlabel add-video my-dataset clip.mp4 --move
```

`--copy` and `--move` are alternatives; giving both is an error. If the video is registered but the file cannot be stored (for
example, the disk is full), the video stays registered with its original source, the error says so, and `vidlabel collect` repeats the step.

## Store videos that are already registered

```
vidlabel collect my-dataset --copy                 # every video
vidlabel collect my-dataset --move v1 v2           # chosen videos
vidlabel collect my-dataset --copy --root /footage # where to search for files that have moved
```

Exactly one of `--copy` and `--move` is required. A video that fails is reported and left as it was; the others continue, and
the command exits with an error code. Running the command again is safe: a video that is already stored is reported as `already`,
and a copy left by an interrupted run is checked and reused.

## What `--copy` and `--move` guarantee

- **The copy is verified.** The file is written under a temporary name next to its destination, hashed while it is read, flushed
  to disk and read back. Only then is it renamed into place. An interrupted copy never leaves a half-written video under the final name.
- **It must be the video that was registered.** If the video has a `content_hash` (from `--hash` when it was added), the file
  that is about to be stored must match it. A different file with the same name is refused and nothing changes.
- **`--copy` never touches the original.** The original path stays in the video's sources, after the dataset copy.
- **`--move` deletes the original only after the stored copy is verified and recorded.** On the same file system the file is
  renamed (after the hash check); across file systems it is copied, verified, recorded and then deleted. If the original cannot be
  deleted, the stored copy stands and the command says which file was left behind. The moved path is dropped from the sources.
- **Space is checked first.** If the destination does not have room for the file, the command stops before writing.
- **Nothing is overwritten.** If a different file already exists at the destination, the command stops with an error.

## Releases that carry their videos

```
vidlabel build my-dataset --copy
vidlabel build my-dataset --copy --root /footage
```

`--copy` places the videos that have rows in the release, together with their metadata and frame index, in
`compiled/<release_id>/videos/<video_id>/`. The metadata copy inside the release points at the file relative to the release
folder. Bundling does not change the release id, which is derived from the annotation table alone, and the hashes of the bundled
files are listed in `release.json`. You can add videos to a release that already exists by building again with `--copy`.

If any video's file cannot be found, the build stops before copying anything and names the videos.

There is no `--move` for a build. A release is one of several views of the dataset, and moving the files into it would take
them away from the dataset and from the other releases.

Reading a bundled release:

```python
from vidlabel.build import Compiled

compiled = Compiled("my-dataset/compiled/r1a2b3c4d5e6")
compiled.bundled_videos            # video ids the release carries
compiled.video_path("v1")          # the file inside the release
```

Because the files sit in a plain folder, `roots=["…/compiled/<id>/videos"]` also lets any existing command find them by file name.

## In the web interface

On the **Videos** page, the add-video card has a *File storage* setting (leave in place, copy, move), and the card
*Keep the videos inside the dataset* stores videos that are already registered. The File column says *in dataset* for a stored
file and *found* for one that is read from somewhere else. On the **Releases** page, *Include copies of the videos in the
release folder* is the `--copy` option of `build`. Moving asks for confirmation. These actions run as jobs with a progress bar,
and a file outside the folders the server was allowed to use is refused.

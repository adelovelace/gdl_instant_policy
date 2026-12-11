# Reference checkpoint (authors' released weights)

`model.pt` here is the **authors'** pre-trained Instant Policy checkpoint, not
one produced by this project. The training checkpoints written here go in
`checkpoints/` alongside this directory; keeping them separate is what keeps
"reference policy vs. reimplementation" unambiguous.

| | |
|---|---|
| source | Google Drive folder linked from `../../../instant_policy/download_weights.sh` |
| size | 471,777,552 bytes (472 MB), upstream mtime 2024-11-19 |
| sha256 | `119fa871091c7082b98d8a795dd80eca38295c4b7ab454e1f88549194bd4a4a5` |
| structure | zip-format torch archive, 341 entries (`archive/data.pkl` + 337 tensor blobs) |

## It is a hard link, not a copy

The same inode is reachable from two paths:

- `../../../instant_policy/checkpoints/model.pt` — where `deploy_sim.py:20`
  looks, so the authors' script runs unmodified
- `checkpoints/reference/model.pt` — here, so the whole project is
  self-contained

One inode, 472 MB of disk, not two. Both paths are a real file to Docker's bind
mount; a symlink would have dangled inside the container, since it would point
outside the mount.

**The file is mode 444 (read-only) deliberately.** Because the two paths share an
inode, writing through either one would change both — so an accidental overwrite
here would silently corrupt the reference policy that `deploy_sim.py` loads.
`chmod u+w` if you ever genuinely need to replace it.

Re-create the link after a fresh clone of the upstream repo:

```sh
ln ../../instant_policy/checkpoints/model.pt checkpoints/reference/model.pt
```

## Loading it executes code

`GraphDiffusion.load_from_checkpoint` unpickles this file, which runs upstream
code at load time. Unavoidable when evaluating someone's released policy and
normal for published checkpoints, but **load it inside the container, not on the
host.** Verify it is at least the expected file first:

```sh
shasum -a 256 checkpoints/reference/model.pt
```

Not version-controlled (472 MB). The checksum above is the provenance the report
cites instead.

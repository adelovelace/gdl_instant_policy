"""Rollout recording: turns an episode into something you can look at.

Deliberately dependency-free. Pillow (already present, pulled in by RLBench)
writes PNG frames and an animated GIF, so recording needs no ffmpeg and no new
packages. MP4 is written instead when an `ffmpeg` binary happens to be
available, since it is smaller for long episodes; adding `ffmpeg` to the
Dockerfile is a one-line change if that becomes the preferred format.

What gets recorded is the RGB frame beside a colourised segmentation mask: the
mask is what the policy's point clouds are segmented by, so seeing them side by
side is what explains a failure ("it never saw the handle") rather than just
showing it.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from eval.obs_config import RECORD_CAMERA


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """RLBench returns float RGB in [0, 1]; PNG wants uint8."""
    if img.dtype == np.uint8:
        return img
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def _colourise_mask(mask: np.ndarray) -> np.ndarray:
    """Map object handles to stable colours.

    Handles are arbitrary integers, so a hash-based palette keeps a given object
    the same colour across frames and across episodes - without that, the video
    flickers and is useless for telling objects apart.
    """
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for handle in np.unique(mask):
        if handle == 0:  # background
            continue
        rng = np.random.default_rng(int(handle))
        out[mask == handle] = rng.integers(60, 256, size=3, dtype=np.int64).astype(np.uint8)
    return out


class Recorder:
    """Collects frames for one episode, then writes them out.

    Holding frames in memory is fine at 128x128: a 200-step episode is ~30 MB.
    """

    def __init__(self, fps: int = 10, with_mask: bool = True, save_frames: bool = False):
        self.fps = fps
        self.with_mask = with_mask
        self.save_frames = save_frames
        self._frames: List[np.ndarray] = []
        self.skipped_no_rgb = 0

    def __len__(self) -> int:
        return len(self._frames)

    def add(self, obs) -> None:
        """Append one frame. Silently cheap when there is nothing to record."""
        rgb = getattr(obs, f"{RECORD_CAMERA}_rgb", None)
        if rgb is None:
            # Recording was requested but RGB is off in the obs config: count it
            # rather than failing mid-rollout, and report it at save time.
            self.skipped_no_rgb += 1
            return
        frame = _to_uint8(np.asarray(rgb))
        if self.with_mask:
            mask = getattr(obs, f"{RECORD_CAMERA}_mask", None)
            if mask is not None:
                frame = np.concatenate([frame, _colourise_mask(np.asarray(mask))], axis=1)
        self._frames.append(frame)

    def save(self, out_dir: Path, stem: str, meta: Optional[dict] = None) -> List[Path]:
        """Write the episode. Returns the paths written."""
        if not self._frames:
            return []
        out_dir.mkdir(parents=True, exist_ok=True)
        written: List[Path] = []
        images = [Image.fromarray(f) for f in self._frames]

        if self.save_frames:
            frame_dir = out_dir / f"{stem}_frames"
            frame_dir.mkdir(exist_ok=True)
            for i, im in enumerate(images):
                p = frame_dir / f"{i:04d}.png"
                im.save(p)
            written.append(frame_dir)

        if shutil.which("ffmpeg"):
            written.append(self._save_mp4(images, out_dir / f"{stem}.mp4"))
        else:
            gif = out_dir / f"{stem}.gif"
            images[0].save(
                gif,
                save_all=True,
                append_images=images[1:],
                duration=int(1000 / self.fps),
                loop=0,
                optimize=True,
            )
            written.append(gif)

        # A still from the final step: the cheapest way to see how it ended.
        last = out_dir / f"{stem}_final.png"
        images[-1].save(last)
        written.append(last)

        if meta is not None:
            p = out_dir / f"{stem}.json"
            p.write_text(json.dumps(meta, indent=2))
            written.append(p)
        return written

    def _save_mp4(self, images: List[Image.Image], path: Path) -> Path:
        """Encode via ffmpeg from PNGs in a temp dir (no pipe format guessing)."""
        with tempfile.TemporaryDirectory() as td:
            for i, im in enumerate(images):
                im.save(Path(td) / f"{i:05d}.png")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-framerate", str(self.fps),
                    "-i", str(Path(td) / "%05d.png"),
                    "-pix_fmt", "yuv420p",
                    # Even dimensions: yuv420p requires it and the side-by-side
                    # layout can produce an odd width.
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    str(path),
                ],
                check=True,
            )
        return path

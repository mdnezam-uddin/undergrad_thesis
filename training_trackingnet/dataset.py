"""
TrackingNet Dataset for AdapTrack-RL
=====================================
Handles both TRAIN and TEST splits.

TRAIN layout:
  data/trackingnet/TRAIN_X/
    anno/   SEQ_NAME.txt   ← full GT, x,y,w,h per line
    frames/ SEQ_NAME/      ← 0.jpg, 1.jpg, ...

TEST layout (confirmed from disk):
  data/trackingnet/TEST/
    anno/   SEQ_NAME.txt   ← SINGLE LINE only (first frame GT)
    SEQ_NAME/              ← frames directly under TEST/ (no frames/ subdir)
    zips/                  ← ignore
"""

import os
import sys
import random
from pathlib import Path
from typing import List, Optional

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class TrackingNetDataset:
    """
    TrackingNet dataset loader compatible with AdapTrack-RL trainer.

    Returns sequences as dicts:
      'frames'   : List[str]          — absolute frame file paths
      'gt_bboxes': np.ndarray (N,4)   — [x,y,w,h] pixel coords
      'name'     : str
    """

    # Folders to skip when scanning TEST/ for sequence dirs
    _SKIP_DIRS = {'anno', 'frames', 'zips', '__pycache__'}

    def __init__(
        self,
        root: str = '/stu_data2/Aziz/AdapTrack-RL/data/trackingnet',
        split: str = 'train',
        max_sequences: Optional[int] = None,
        min_frames: int = 2,
    ):
        self.root       = Path(root)
        self.split      = split
        self.min_frames = min_frames

        self.chunks    = self._get_chunks()
        print(f"[TrackingNetDataset] Chunks found: {self.chunks}")

        self.sequences = self._load_all_sequences(max_sequences)
        print(f"[TrackingNetDataset] Total sequences: {len(self.sequences)}")

    # ── Chunk discovery ───────────────────────────────────────────────

    def _get_chunks(self) -> List[str]:
        if self.split == 'train':
            chunks = [
                f'TRAIN_{i}' for i in range(12)
                if (self.root / f'TRAIN_{i}').is_dir()
            ]
            if not chunks:
                raise RuntimeError(
                    f"No TRAIN_* chunks found in: {self.root}"
                )
            return chunks
        else:
            if (self.root / 'TEST').is_dir():
                return ['TEST']
            raise RuntimeError(
                f"TEST folder not found in: {self.root}\n"
                f"Contents: {[p.name for p in self.root.iterdir()]}"
            )

    # ── Top-level loading ─────────────────────────────────────────────

    def _load_all_sequences(
        self, max_sequences: Optional[int]
    ) -> List[dict]:
        sequences = []
        for chunk in self.chunks:
            chunk_seqs = self._load_chunk(chunk)
            sequences.extend(chunk_seqs)
            if max_sequences and len(sequences) >= max_sequences:
                sequences = sequences[:max_sequences]
                break
        return sequences

    def _load_chunk(self, chunk: str) -> List[dict]:
        chunk_dir = self.root / chunk
        anno_dir  = chunk_dir / 'anno'

        if not anno_dir.is_dir():
            print(f"[TrackingNetDataset] No anno/ in {chunk} — skipping")
            return []

        anno_files = sorted(anno_dir.glob('*.txt'))
        if not anno_files:
            print(f"[TrackingNetDataset] No .txt in {chunk}/anno/")
            return []

        sequences = []
        for anno_file in anno_files:
            seq_name      = anno_file.stem
            seq_frames_dir = self._resolve_frames_dir(chunk_dir, seq_name)

            if seq_frames_dir is None:
                continue   # frames not extracted — skip silently

            seq = self._load_sequence(
                seq_name, anno_file, seq_frames_dir, chunk
            )
            if seq is not None:
                sequences.append(seq)

        return sequences

    # ── Frame directory resolution ────────────────────────────────────

    def _resolve_frames_dir(
        self,
        chunk_dir: Path,
        seq_name:  str,
    ) -> Optional[Path]:
        """
        Try all known layouts in priority order:

        TRAIN:
          1) CHUNK/frames/SEQ_NAME/   ← standard extracted layout
          2) CHUNK/SEQ_NAME/          ← flat extraction

        TEST (confirmed):
          3) CHUNK/SEQ_NAME/          ← frames directly under TEST/
             (no frames/ subdirectory exists in TEST)
        """
        candidates = [
            chunk_dir / 'frames' / seq_name,   # TRAIN standard
            chunk_dir / seq_name,               # TEST confirmed + TRAIN flat
        ]
        for cand in candidates:
            if cand.is_dir():
                imgs = (
                    list(cand.glob('*.jpg')) +
                    list(cand.glob('*.png'))
                )
                if imgs:
                    return cand
        return None

    # ── Sequence loading ──────────────────────────────────────────────

    def _load_sequence(
        self,
        seq_name:   str,
        anno_file:  Path,
        frames_dir: Path,
        chunk:      str,
    ) -> Optional[dict]:

        # ── Load annotation ───────────────────────────────────────────
        anno = self._load_anno(anno_file)
        if anno is None:
            return None

        # ── Collect frame paths ───────────────────────────────────────
        frame_paths = self._collect_frame_paths(frames_dir)

        if len(frame_paths) < self.min_frames:
            return None

        n_frames = len(frame_paths)
        n_anno   = len(anno)

        # ── Align frames ↔ anno ───────────────────────────────────────
        if n_anno >= n_frames:
            # More anno than frames — truncate anno
            anno = anno[:n_frames]
        else:
            # Fewer anno than frames (TEST: only 1 GT row)
            # Pad by repeating the last known box
            pad  = np.tile(anno[-1:], (n_frames - n_anno, 1))
            anno = np.vstack([anno, pad])

        return {
            'frames':    frame_paths,
            'gt_bboxes': anno.astype(np.float32),   # (N,4) pixel xywh
            'name':      f"{chunk}/{seq_name}",
        }

    # ── Annotation loading ────────────────────────────────────────────

    def _load_anno(self, anno_file: Path) -> Optional[np.ndarray]:
        """
        Load TrackingNet annotation (x,y,w,h comma-separated).
        TEST files have only 1 row — that is fine.
        """
        # Try comma delimiter first (standard TrackingNet)
        for delimiter in [',', None]:
            try:
                kwargs = {'dtype': np.float32}
                if delimiter:
                    kwargs['delimiter'] = delimiter
                anno = np.loadtxt(str(anno_file), **kwargs)
                if anno.ndim == 1:
                    anno = anno[np.newaxis, :]
                # Must have at least 4 columns
                if anno.shape[1] < 4:
                    continue
                # Keep only rows with valid w > 0 and h > 0
                valid = (anno[:, 2] > 0) & (anno[:, 3] > 0)
                if not valid.any():
                    return None
                # Truncate at first invalid row to avoid gaps
                first_bad = np.argmax(~valid) if not valid.all() else len(valid)
                return anno[:first_bad]
            except Exception:
                continue

        print(f"[TrackingNetDataset] Failed to load: {anno_file.name}")
        return None

    # ── Frame path collection ─────────────────────────────────────────

    def _collect_frame_paths(self, frames_dir: Path) -> List[str]:
        """
        Collect ALL frame paths from a sequence directory.

        Strategy:
          1) Try sequential 0.jpg, 1.jpg, ... (TrackingNet standard)
          2) Fallback to sorted glob (handles non-standard naming)
        """
        # Count available images first via glob (fast)
        all_imgs = sorted(
            list(frames_dir.glob('*.jpg')) +
            list(frames_dir.glob('*.png')),
            key=lambda p: self._frame_sort_key(p.stem)
        )

        if not all_imgs:
            return []

        # Verify sequential naming works (0.jpg exists)
        if (frames_dir / '0.jpg').exists():
            # Sequential naming confirmed — collect in order
            paths = []
            for i in range(len(all_imgs)):
                p = frames_dir / f'{i}.jpg'
                if not p.exists():
                    p = frames_dir / f'{i:06d}.jpg'
                if p.exists():
                    paths.append(str(p))
                else:
                    break   # stop at first gap
            if paths:
                return paths

        # Fallback: use sorted glob result
        return [str(p) for p in all_imgs]

    @staticmethod
    def _frame_sort_key(stem: str) -> int:
        """Sort frame filenames numerically."""
        try:
            return int(stem)
        except ValueError:
            return 0

    # ── Public interface ──────────────────────────────────────────────

    def sample(self) -> dict:
        """Sample a random sequence for training."""
        return random.choice(self.sequences)

    def __len__(self) -> int:
        return len(self.sequences)

    def get_num_sequences(self) -> int:
        return len(self.sequences)

    # ── Diagnostics ───────────────────────────────────────────────────

    def verify(self, n: int = 5):
        """Detailed sanity check — run before training."""
        print(f"\n[TrackingNetDataset] ── Verification ──────────────────")
        print(f"  Root      : {self.root}")
        print(f"  Split     : {self.split}")
        print(f"  Chunks    : {self.chunks}")
        print(f"  Sequences : {len(self.sequences)}")
        for i, seq in enumerate(self.sequences[:n]):
            print(f"  [{i}] {seq['name']} | "
                  f"frames={len(seq['frames'])} | "
                  f"anno={len(seq['gt_bboxes'])} | "
                  f"bbox[0]={seq['gt_bboxes'][0].tolist()}")
        print(f"[TrackingNetDataset] ── Done ─────────────────────────\n")
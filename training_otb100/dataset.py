"""
OTB100 Dataset for AdapTrack-RL
=================================
Handles OTB100 (OTB-2015) benchmark dataset.

OTB100 layout (confirmed from disk):
  data/OTB100/
    Basketball/
      img/
        0001.jpg  ...
      groundtruth_rect.txt   ← [x, y, w, h] per line
    ...

Known GT format quirks across OTB100 sequences:
  - Comma-separated       : "130,80,85,109"
  - Tab-separated         : "130\t80\t85\t109"
  - Space-separated       : "130 80 85 109"
  - Mixed tab+space       : "130\t 80\t 85\t 109"
  - Header line present   : first line is non-numeric (skip it)
  - Windows line endings  : \r\n  (strip before parsing)
  - Semicolon-separated   : "130;80;85;109"  (rare)
  - Extra trailing columns: keep only first 4
"""

import os
import sys
import re
import random
from pathlib import Path
from typing import List, Optional

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class OTB100Dataset:
    """
    OTB100 dataset loader compatible with AdapTrack-RL trainer.

    Returns sequences as dicts:
      'frames'   : List[str]          — absolute frame file paths
      'gt_bboxes': np.ndarray (N,4)   — [x,y,w,h] pixel coords
      'name'     : str
    """

    def __init__(
        self,
        root: str = '/stu_data2/Aziz/AdapTrack-RL/data/OTB100',
        split: str = 'train',
        max_sequences: Optional[int] = None,
        min_frames: int = 2,
    ):
        self.root       = Path(root)
        self.split      = split
        self.min_frames = min_frames

        if not self.root.is_dir():
            raise RuntimeError(
                f"[OTB100Dataset] Root not found: {self.root}\n"
                f"Please check your dataset path."
            )

        self.sequences = self._load_all_sequences(max_sequences)
        print(f"[OTB100Dataset] Split='{split}' | "
              f"Total sequences: {len(self.sequences)}")

    # ── Top-level loading ──────────────────────────────────────────

    def _load_all_sequences(
        self, max_sequences: Optional[int]
    ) -> List[dict]:
        sequences = []

        seq_dirs = sorted([
            d for d in self.root.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])

        if not seq_dirs:
            raise RuntimeError(
                f"[OTB100Dataset] No subdirectories found in: {self.root}"
            )

        for seq_dir in seq_dirs:
            seq = self._load_sequence(seq_dir)
            if seq is not None:
                sequences.append(seq)

        if not sequences:
            raise RuntimeError(
                f"[OTB100Dataset] No valid sequences loaded from: {self.root}"
            )

        if max_sequences is not None:
            sequences = sequences[:max_sequences]

        return sequences

    # ── Sequence loading ───────────────────────────────────────────

    def _load_sequence(self, seq_dir: Path) -> Optional[dict]:
        seq_name = seq_dir.name

        # ── Find groundtruth file ──────────────────────────────
        gt_file = seq_dir / 'groundtruth_rect.txt'
        if not gt_file.exists():
            nested = list(seq_dir.glob('*/groundtruth_rect.txt'))
            if nested:
                gt_file = nested[0]
                seq_dir = nested[0].parent
            else:
                return None

        # ── Find img directory ─────────────────────────────────
        img_dir = self._resolve_img_dir(seq_dir)
        if img_dir is None:
            return None

        # ── Load annotation ────────────────────────────────────
        anno = self._load_anno(gt_file)
        if anno is None:
            return None

        # ── Collect frame paths ────────────────────────────────
        frame_paths = self._collect_frame_paths(img_dir)
        if len(frame_paths) < self.min_frames:
            return None

        # ── Align frames ↔ anno ────────────────────────────────
        n_frames = len(frame_paths)
        n_anno   = len(anno)

        if n_anno >= n_frames:
            anno = anno[:n_frames]
        else:
            pad  = np.tile(anno[-1:], (n_frames - n_anno, 1))
            anno = np.vstack([anno, pad])

        return {
            'frames':    frame_paths,
            'gt_bboxes': anno.astype(np.float32),
            'name':      seq_name,
        }

    # ── Image directory resolution ─────────────────────────────────

    def _resolve_img_dir(self, seq_dir: Path) -> Optional[Path]:
        candidates = [
            seq_dir / 'img',
            seq_dir,
        ]
        for cand in candidates:
            if cand.is_dir():
                imgs = (
                    list(cand.glob('*.jpg'))  +
                    list(cand.glob('*.jpeg')) +
                    list(cand.glob('*.png'))  +
                    list(cand.glob('*.bmp'))
                )
                if imgs:
                    return cand
        return None

    # ── Annotation loading ─────────────────────────────────────────

    def _load_anno(self, gt_file: Path) -> Optional[np.ndarray]:
        """
        Robust OTB100 GT loader.

        Handles ALL known OTB100 format variants:
          - Comma / tab / space / semicolon / mixed delimiters
          - Non-numeric header lines (skipped automatically)
          - Windows \\r\\n line endings
          - Extra trailing columns (only first 4 kept)
          - Rows with w=0 or h=0 (truncated at first invalid row)
        """
        try:
            raw = gt_file.read_text(encoding='utf-8', errors='replace')
        except Exception as e:
            print(f"[OTB100Dataset] Cannot read: {gt_file} ({e})")
            return None

        rows = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue

            # Replace all known delimiters with a single space
            # Handles: comma, semicolon, tab, multiple spaces
            line = re.sub(r'[,;\t]+', ' ', line)
            line = re.sub(r' +', ' ', line).strip()

            # Try to parse as floats — skip non-numeric header lines
            parts = line.split(' ')
            try:
                vals = [float(p) for p in parts if p]
            except ValueError:
                # Non-numeric line (e.g. header) — skip silently
                continue

            if len(vals) >= 4:
                rows.append(vals[:4])   # keep only x, y, w, h

        if not rows:
            print(f"[OTB100Dataset] Failed to load GT: {gt_file}")
            return None

        anno = np.array(rows, dtype=np.float32)

        # Filter invalid rows (w <= 0 or h <= 0)
        valid = (anno[:, 2] > 0) & (anno[:, 3] > 0)
        if not valid.any():
            print(f"[OTB100Dataset] All GT rows invalid: {gt_file}")
            return None

        # Truncate at first invalid row to avoid gaps
        first_bad = (
            int(np.argmax(~valid)) if not valid.all()
            else len(valid)
        )
        return anno[:first_bad]

    # ── Frame path collection ──────────────────────────────────────

    def _collect_frame_paths(self, img_dir: Path) -> List[str]:
        """
        Collect all frame paths from an image directory.

        Strategy:
          1) Try 1-based sequential: 0001.jpg, 0002.jpg, ...
          2) Try 0-based sequential: 0000.jpg, 0001.jpg, ...
          3) Fallback: sorted glob (handles non-standard naming)
        """
        all_imgs = sorted(
            list(img_dir.glob('*.jpg'))  +
            list(img_dir.glob('*.jpeg')) +
            list(img_dir.glob('*.png'))  +
            list(img_dir.glob('*.bmp')),
            key=lambda p: self._frame_sort_key(p.stem)
        )

        if not all_imgs:
            return []

        first_stem = all_imgs[0].stem
        pad_width  = len(first_stem) if first_stem.isdigit() else 4
        ext        = all_imgs[0].suffix

        # Try 1-based sequential (OTB100 standard: 0001.jpg)
        if (img_dir / f'{"1".zfill(pad_width)}{ext}').exists():
            paths = []
            for i in range(1, len(all_imgs) + 1):
                p = img_dir / f'{str(i).zfill(pad_width)}{ext}'
                if p.exists():
                    paths.append(str(p))
                else:
                    break
            if paths:
                return paths

        # Try 0-based sequential (0000.jpg)
        if (img_dir / f'{"0".zfill(pad_width)}{ext}').exists():
            paths = []
            for i in range(len(all_imgs)):
                p = img_dir / f'{str(i).zfill(pad_width)}{ext}'
                if p.exists():
                    paths.append(str(p))
                else:
                    break
            if paths:
                return paths

        # Fallback: use sorted glob result
        return [str(p) for p in all_imgs]

    @staticmethod
    def _frame_sort_key(stem: str) -> int:
        try:
            return int(stem)
        except ValueError:
            return 0

    # ── Public interface ───────────────────────────────────────────

    def sample(self) -> dict:
        return random.choice(self.sequences)

    def __len__(self) -> int:
        return len(self.sequences)

    def get_num_sequences(self) -> int:
        return len(self.sequences)

    # ── Diagnostics ────────────────────────────────────────────────

    def verify(self, n: int = 5):
        print(f"\n[OTB100Dataset] ── Verification ──────────────────")
        print(f"  Root      : {self.root}")
        print(f"  Split     : {self.split}")
        print(f"  Sequences : {len(self.sequences)}")
        for i, seq in enumerate(self.sequences[:n]):
            print(f"  [{i}] {seq['name']} | "
                  f"frames={len(seq['frames'])} | "
                  f"anno={len(seq['gt_bboxes'])} | "
                  f"bbox[0]={seq['gt_bboxes'][0].tolist()}")
        print(f"[OTB100Dataset] ── Done ─────────────────────────\n")
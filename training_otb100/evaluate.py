"""
OTB100 Evaluator for AdapTrack-RL
===================================
Mirrors training_trackingnet/evaluate.py exactly.
Only differences:
  - Uses OTB100Dataset and OTB100Env
  - Uses deterministic full-set evaluation (no random sampling)
    because OTB100 is only 100 sequences — always eval all.

Computes: AUC (Success), Precision @20px, Normalized Precision @0.5
All metrics follow the official OTB One-Pass Evaluation (OPE) protocol.
"""

import os
import sys
from typing import Dict, Optional

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class OTB100Evaluator:
    """
    Evaluates AdapTrackPolicy on OTB100 sequences.

    Usage:
        evaluator = OTB100Evaluator(env, policy, device)
        metrics   = evaluator.evaluate(val_dataset, n_sequences=100)
    """

    def __init__(self, env, policy, device: str = 'cuda'):
        """
        Args:
            env    : OTB100Env instance
            policy : AdapTrackPolicy instance
            device : torch device string
        """
        self.env    = env
        self.policy = policy
        self.device = device

    def evaluate(
        self,
        dataset,
        n_sequences: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Run tracker on N sequences and compute OTB metrics.

        Args:
            dataset     : OTB100Dataset instance
            n_sequences : number of sequences to evaluate
                          (None = all sequences; OTB100 has 100)

        Returns:
            dict with keys: auc, precision, norm_precision, mean_iou
        """
        self.policy.eval()

        seqs = dataset.sequences
        if n_sequences is not None:
            # Use fixed seed for reproducible eval
            rng  = np.random.RandomState(seed=0)
            idxs = rng.choice(
                len(seqs),
                size=min(n_sequences, len(seqs)),
                replace=False,
            )
            seqs = [seqs[i] for i in sorted(idxs)]

        all_ious       = []
        all_precisions = []
        seq_aucs       = []

        print(f"[OTB100Evaluator] Evaluating {len(seqs)} sequences...")

        with torch.no_grad():
            for idx, seq in enumerate(seqs):
                try:
                    seq_ious, seq_precs = self._run_sequence(seq)
                except Exception as e:
                    print(f"[OTB100Evaluator] Skipping {seq['name']}: {e}")
                    continue

                if seq_ious:
                    all_ious.extend(seq_ious)
                    all_precisions.extend(seq_precs)
                    seq_aucs.append(_compute_auc(seq_ious))

                if (idx + 1) % 10 == 0:
                    cur_auc = _compute_auc(all_ious) if all_ious else 0.0
                    print(f"[OTB100Evaluator]   {idx+1}/{len(seqs)} | "
                          f"running AUC={cur_auc:.4f}")

        self.policy.train()

        # ── Compute final metrics ────────────────────────────────
        auc       = _compute_auc(all_ious)
        precision = _compute_precision_score(all_precisions, threshold=20)
        norm_prec = _compute_norm_precision(all_ious, threshold=0.5)
        mean_iou  = float(np.mean(all_ious)) if all_ious else 0.0

        print(f"\n[OTB100Evaluator] ══════════════════════════════════════")
        print(f"[OTB100Evaluator] Sequences evaluated : {len(seq_aucs)}")
        print(f"[OTB100Evaluator] AUC (Success)       : {auc:.4f}")
        print(f"[OTB100Evaluator] Precision @20px     : {precision:.4f}")
        print(f"[OTB100Evaluator] Norm Precision @0.5 : {norm_prec:.4f}")
        print(f"[OTB100Evaluator] Mean IoU            : {mean_iou:.4f}")
        print(f"[OTB100Evaluator] ══════════════════════════════════════\n")

        return {
            'auc':            auc,
            'precision':      precision,
            'norm_precision': norm_prec,
            'mean_iou':       mean_iou,
        }

    def _run_sequence(self, seq: dict):
        """
        Run tracker on one OTB100 sequence (OPE — no restarts).

        Returns:
            seq_ious  : List[float] — per-frame IoU
            seq_precs : List[float] — per-frame center distance (px)
        """
        frames    = seq['frames']       # List[str]
        gt_bboxes = seq['gt_bboxes']    # np.ndarray (N,4) pixel xywh

        if len(frames) < 2:
            return [], []

        # Reset env — converts gt to normalized cxcywh internally
        s_t = self.env.reset(frames, gt_bboxes)

        seq_ious  = []
        seq_precs = []

        while True:
            bbox_act, tmpl_act, _ = self.policy.act(s_t)

            s_next, _, done, info = self.env.step(
                bbox_action     = bbox_act,
                template_action = tmpl_act.item(),
            )

            seq_ious.append(info.iou)

            prec = _center_precision_pixels(
                info.pred_bbox,
                info.gt_bbox,
                self.env._H or 1,
                self.env._W or 1,
            )
            seq_precs.append(prec)

            if done:
                break
            s_t = s_next

        return seq_ious, seq_precs


# ── Metric helpers ────────────────────────────────────────────────────

def _compute_auc(ious, thresholds=None) -> float:
    """Area Under the Success Curve (IoU thresholds 0→1, 101 points)."""
    if not ious:
        return 0.0
    if thresholds is None:
        thresholds = np.linspace(0, 1, 101)
    arr     = np.array(ious)
    success = [float(np.mean(arr >= t)) for t in thresholds]
    return float(np.mean(success))


def _compute_precision_score(
    precisions, threshold: float = 20
) -> float:
    """Fraction of frames with center error < threshold pixels."""
    if not precisions:
        return 0.0
    return float(np.mean(np.array(precisions) < threshold))


def _compute_norm_precision(ious, threshold: float = 0.5) -> float:
    """Fraction of frames with IoU >= threshold."""
    if not ious:
        return 0.0
    return float(np.mean(np.array(ious) >= threshold))


def _center_precision_pixels(
    pred_box: torch.Tensor,
    gt_box:   torch.Tensor,
    H: int,
    W: int,
) -> float:
    """
    Center distance in pixels.
    Both boxes are normalized cxcywh → multiply by W, H.
    """
    pred = pred_box.detach().cpu().numpy()
    gt   = gt_box.detach().cpu().numpy()

    px = pred[0] * W;  py = pred[1] * H
    gx = gt[0]   * W;  gy = gt[1]   * H

    return float(np.sqrt((px - gx)**2 + (py - gy)**2))
# # training/evaluate.py
# # Evaluation utilities for AdapTrack-RL.

# import random
# import numpy as np
# import torch
# from typing import Dict


# class Evaluator:
#     """Runs policy evaluation over sampled sequences."""

#     def __init__(self, env, policy, device: str = 'cuda'):
#         self.env = env
#         self.policy = policy
#         self.device = device

#     def evaluate(self, dataset, n_sequences: int = 20) -> Dict[str, float]:
#         """
#         Evaluate tracker policy on a subset of sequences.

#         Returns:
#             dict with `mean_iou`, `precision`, and `auc`.
#         """
#         if len(dataset) == 0:
#             return {'mean_iou': 0.0, 'precision': 0.0, 'auc': 0.0}

#         n_eval = min(n_sequences, len(dataset))
#         if hasattr(dataset, 'sequences'):
#             sequences = random.sample(dataset.sequences, n_eval)
#         else:
#             sequences = [dataset.sample() for _ in range(n_eval)]

#         all_ious = []
#         all_success = []

#         for seq in sequences:
#             s_t = self.env.reset(seq['frames'], seq['gt_bboxes'])
#             done = False

#             while not done:
#                 with torch.no_grad():
#                     bbox_act, tmpl_act, _ = self.policy.act(s_t)

#                 tmpl_id = int(tmpl_act.item()) if hasattr(tmpl_act, 'item') else int(tmpl_act)
#                 s_t, _, done, info = self.env.step(
#                     bbox_action=bbox_act,
#                     template_action=tmpl_id
#                 )

#                 iou = float(info.iou)
#                 all_ious.append(iou)
#                 all_success.append(1.0 if iou > 0.5 else 0.0)

#         mean_iou = float(np.mean(all_ious)) if all_ious else 0.0
#         precision = float(np.mean(all_success)) if all_success else 0.0
#         auc = self._success_auc(np.asarray(all_ious, dtype=np.float32))

#         return {
#             'mean_iou': mean_iou,
#             'precision': precision,
#             'auc': auc
#         }

#     @staticmethod
#     def _success_auc(ious: np.ndarray) -> float:
#         """AUC over standard success thresholds from 0.0 to 1.0."""
#         if ious.size == 0:
#             return 0.0

#         thresholds = np.linspace(0.0, 1.0, num=21)
#         success_rates = [(ious >= thr).mean() for thr in thresholds]
#         return float(np.trapz(success_rates, thresholds))




# for official val --------


# training/evaluate.py
# Evaluation utilities for AdapTrack-RL.
#
# CHANGES vs original:
#   [1] Added explicit `ao`  metric  = mean IoU over all frames  (= GOT-10k AO)
#   [2] Added `sr_50`  metric = % frames with IoU >= 0.50        (= GOT-10k SR_0.5)
#   [3] Added `sr_75`  metric = % frames with IoU >= 0.75        (= GOT-10k SR_0.75)
#   [4] Kept legacy `auc` (OTB-style) for internal trend tracking
#   [5] `precision` now explicitly labelled as threshold=0.5 success rate
#        (same as sr_50 — kept for backward compat with existing TensorBoard runs)

import random
import numpy as np
import torch
from typing import Dict


class Evaluator:
    """Runs policy evaluation over sampled sequences."""

    def __init__(self, env, policy, device: str = 'cuda'):
        self.env    = env
        self.policy = policy
        self.device = device

    def evaluate(self, dataset, n_sequences: int = 20) -> Dict[str, float]:
        """
        Evaluate tracker policy on a subset of sequences.

        Returns dict with:
            ao        – mean IoU over all frames          ← GOT-10k AO
            sr_50     – success rate at IoU >= 0.50       ← GOT-10k SR_0.5
            sr_75     – success rate at IoU >= 0.75       ← GOT-10k SR_0.75
            mean_iou  – alias for ao (backward compat)
            precision – alias for sr_50 (backward compat)
            auc       – OTB-style AUC (internal use only)
        """
        if len(dataset) == 0:
            return {
                'ao': 0.0, 'sr_50': 0.0, 'sr_75': 0.0,
                'mean_iou': 0.0, 'precision': 0.0, 'auc': 0.0
            }

        n_eval = min(n_sequences, len(dataset))
        if hasattr(dataset, 'sequences'):
            sequences = random.sample(dataset.sequences, n_eval)
        else:
            sequences = [dataset.sample() for _ in range(n_eval)]

        all_ious = []

        for seq in sequences:
            s_t  = self.env.reset(seq['frames'], seq['gt_bboxes'])
            done = False

            while not done:
                with torch.no_grad():
                    bbox_act, tmpl_act, _ = self.policy.act(s_t)

                tmpl_id = int(tmpl_act.item()) if hasattr(tmpl_act, 'item') else int(tmpl_act)
                s_t, _, done, info = self.env.step(
                    bbox_action     = bbox_act,
                    template_action = tmpl_id
                )
                all_ious.append(float(info.iou))

        ious_arr = np.asarray(all_ious, dtype=np.float32)

        # ── Official GOT-10k metrics ──────────────────────────────────────
        ao     = float(np.mean(ious_arr))   if ious_arr.size > 0 else 0.0
        sr_50  = float((ious_arr >= 0.50).mean()) if ious_arr.size > 0 else 0.0
        sr_75  = float((ious_arr >= 0.75).mean()) if ious_arr.size > 0 else 0.0

        # ── OTB-style AUC (kept for internal trend tracking) ──────────────
        auc = self._success_auc(ious_arr)

        return {
            # GOT-10k standard names
            'ao':        ao,
            'sr_50':     sr_50,
            'sr_75':     sr_75,
            # backward-compat aliases
            'mean_iou':  ao,
            'precision': sr_50,
            'auc':       auc,
        }

    @staticmethod
    def _success_auc(ious: np.ndarray) -> float:
        """AUC over standard OTB success thresholds 0.0 → 1.0 (21 points)."""
        if ious.size == 0:
            return 0.0
        thresholds    = np.linspace(0.0, 1.0, num=21)
        success_rates = [(ious >= thr).mean() for thr in thresholds]
        return float(np.trapz(success_rates, thresholds))
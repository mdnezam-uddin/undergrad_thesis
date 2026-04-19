# adaptrack/reward/reward.py ---for got10k
# Master Composite Reward Function
#
# FORMULA:
#   r_t = α·r₁ + β·r₂ + γ·r₃ + δ·r₄
#
#   r₁ = IoU(b_t, b*_t)           — tracking accuracy   [PRIMARY]
#   r₂ = Δ confidence              — proxy signal        [AUXILIARY]
#   r₃ = -||a¹_t||                 — smoothness penalty  [REGULARIZER]
#   r₄ = quality(z_n) if UPDATE    — template quality    [NOVELTY]
#
# DEFAULT WEIGHTS:
#   α = 1.0  (IoU is primary — highest weight)
#   β = 0.3  (confidence is auxiliary)
#   γ = 0.1  (smoothness is a soft regularizer)
#   δ = 0.5  (template quality is important but secondary to IoU)
#
# WEIGHT TUNING GUIDE:
#   If agent drifts → increase α
#   If agent is jerky → increase γ
#   If agent updates templates badly → increase δ
#   If training is unstable → decrease β (noisy signal)

import torch
from typing import Optional, Dict, Tuple
from dataclasses import dataclass

from .iou_reward          import IoUReward
from .confidence_reward   import ConfidenceReward
from .smoothness_reward   import SmoothnessReward
from .template_reward     import TemplateQualityReward
from .reward_normalizer   import RewardNormalizer


@dataclass
class RewardWeights:
    """Composite reward term weights — α, β, γ, δ."""
    alpha: float = 1.0   # r₁ IoU weight
    beta:  float = 0.3   # r₂ Confidence weight
    gamma: float = 0.1   # r₃ Smoothness weight
    delta: float = 0.5   # r₄ Template quality weight


@dataclass
class RewardInfo:
    """Full reward breakdown for logging and debugging."""
    total:    float
    r1_iou:   float
    r2_conf:  float
    r3_smooth: float
    r4_template: float
    quality:  float       # Raw template quality score
    iou_raw:  float       # Raw IoU before bonus/penalty


class CompositeReward:
    """
    Master Composite Reward Function for AdapTrack-RL.

    USAGE:
        reward_fn = CompositeReward()
        reward_fn.reset()   # At start of each episode

        # Each frame:
        reward, info = reward_fn.compute(
            pred_bbox       = b_t,
            gt_bbox         = b*_t,
            confidence      = c_t,
            bbox_action     = a¹_t,
            template_action = a²_t,
            motion_mag      = ||Δm_t||,
            patch           = current_frame_patch   # optional
        )
    """

    def __init__(self,
                 weights:    RewardWeights = None,
                 normalize:  bool = True,
                 use_gt:     bool = True):
        """
        Args:
            weights   : α, β, γ, δ weight dataclass
            normalize : whether to normalize each term
            use_gt    : True during training (IoU available)
                        False during deployment (use confidence only)
        """
        self.weights   = weights or RewardWeights()
        self.normalize = normalize
        self.use_gt    = use_gt

        # ── Reward Components ────────────────────────────────────
        self.iou_reward      = IoUReward()
        self.conf_reward     = ConfidenceReward()
        self.smooth_reward   = SmoothnessReward()
        self.template_reward = TemplateQualityReward()

        # ── Normalizer ───────────────────────────────────────────
        self.normalizer = RewardNormalizer()

        # ── Step counter ─────────────────────────────────────────
        self.step = 0

    def reset(self):
        """
        Reset all stateful reward components.
        MUST be called at the start of each tracking episode.
        """
        self.conf_reward.reset()
        self.smooth_reward.reset()
        self.template_reward.reset()
        self.step = 0

    def compute(self,
                pred_bbox:       torch.Tensor,
                confidence:      float,
                bbox_action:     torch.Tensor,
                template_action: int,
                motion_mag:      float,
                gt_bbox:         Optional[torch.Tensor] = None,
                patch:           Optional[torch.Tensor] = None
                ) -> Tuple[float, RewardInfo]:
        """
        Compute full composite reward for one timestep.

        Args:
            pred_bbox       : [4] — (cx,cy,w,h) predicted bbox
            confidence      : float ∈ [0,1] — tracker confidence c_t
            bbox_action     : [4] — (Δx,Δy,Δw,Δh) RL correction
            template_action : int — 0/1/2 (KEEP/UPDATE/RESET)
            motion_mag      : float — ||Δm_t||₂ motion magnitude
            gt_bbox         : [4] — ground truth (training only)
            patch           : [3,H,W] — template patch (optional)

        Returns:
            total_reward : float — scalar reward for PPO
            info         : RewardInfo — full breakdown for logging
        """
        w = self.weights

        # ── r₁: IoU Tracking Accuracy ────────────────────────────
        if self.use_gt and gt_bbox is not None:
            r1      = self.iou_reward.compute(pred_bbox, gt_bbox)
            iou_raw = r1
        else:
            # Deployment mode: use confidence as IoU proxy
            r1      = confidence
            iou_raw = confidence

        # ── r₂: Confidence Improvement ───────────────────────────
        r2 = self.conf_reward.update(confidence)

        # ── r₃: Smoothness Penalty ───────────────────────────────
        r3 = self.smooth_reward.compute(bbox_action)

        # ── r₄: Template Quality ─────────────────────────────────
        r4, quality = self.template_reward.compute(
            action      = template_action,
            confidence  = confidence,
            curr_bbox   = pred_bbox,
            motion_mag  = motion_mag,
            patch       = patch
        )

        # ── Normalize each term ───────────────────────────────────
        if self.normalize:
            r1 = self.normalizer.normalize('r1', r1)
            r2 = self.normalizer.normalize('r2', r2)
            r3 = self.normalizer.normalize('r3', r3)
            r4 = self.normalizer.normalize('r4', r4)

        # ── Weighted sum ──────────────────────────────────────────
        total = (w.alpha * r1
                 + w.beta  * r2
                 + w.gamma * r3
                 + w.delta * r4)

        if self.normalize:
            total = self.normalizer.normalize('total', total)

        self.normalizer.step_count += 1
        self.step += 1

        # ── Build info dict for logging ───────────────────────────
        info = RewardInfo(
            total       = total,
            r1_iou      = r1,
            r2_conf     = r2,
            r3_smooth   = r3,
            r4_template = r4,
            quality     = quality,
            iou_raw     = iou_raw
        )

        return float(total), info

    def get_diagnostics(self) -> Dict[str, float]:
        """
        Returns full diagnostic dict for TensorBoard logging.
        Call this every N steps.
        """
        diag = {}

        # Normalizer running stats
        diag.update(self.normalizer.get_stats())

        # Confidence trend
        diag['conf_trend_str'] = self.conf_reward.get_trend()

        # Smoothness score
        diag['smoothness_score'] = self.smooth_reward.get_smoothness_score()

        return diag








































# # adaptrack/reward/reward.py — v9
# #
# # LESSONS FROM v2–v8:
# #
# #   v2–v7  Per-term normalization destroyed r1 primacy.
# #          r2 (conf delta) SNR≈0.03 — pure noise.
# #          r3 (smoothness, λ=3.0) penalised ALL bbox actions →
# #            optimal policy = "output zeros" = do nothing.
# #
# #   v8     Δ-IoU bonus (w=3.0) caused reward hacking:
# #            policy deliberately degraded IoU on frame t,
# #            recovered on frame t+1 → collected +0.27 bonus.
# #          Evidence: Prec@20px 0.3236 → 0.2959 monotonic decline.
# #          AUC 0.6879 → 0.6798 over 125k steps.
# #
# # v9 DESIGN PRINCIPLES:
# #   1. Minimal, unhackable reward: r_t = IoU(b_hat, gt)
# #      b_hat = raw OSTrack output (NOT RL-corrected b_star).
# #      Rewarding b_hat means the policy gets credit only for
# #      what it causally controls: template selection.
# #
# #   2. Normalize TOTAL reward only (Welford online).
# #      Never normalize individual terms — destroys signal hierarchy.
# #
# #   3. No Δ-IoU (hackable), no smoothness (do-nothing),
# #      no conf delta (noise).
# #
# # WHY b_hat NOT b_star:
# #   b_star = b_hat + bbox_action  (RL correction applied after inference)
# #   OSTrack's visual features were computed from the uncorrected crop.
# #   The bbox correction has NO causal effect on OSTrack's internal state.
# #   → Rewarding b_star gives the policy credit for something it doesn't
# #     actually control, leading to reward hacking (v8).
# #   → Rewarding b_hat gives credit only for template decisions, which
# #     ARE causally upstream of OSTrack inference.
# #
# # BACKWARD COMPATIBILITY:
# #   compute() accepts all legacy kwargs (bbox_action, motion_mag, patch,
# #   confidence, template_action) but ignores them.
# #   RewardWeights dataclass keeps legacy fields (beta, gamma, delta)
# #   so existing YAML configs load without error.

# import torch
# import numpy as np
# from typing import Optional, Tuple
# from dataclasses import dataclass, field


# # ── Reward weights ────────────────────────────────────────────────────

# @dataclass
# class RewardWeights:
#     """
#     v9 weights.  Only `alpha` is used; all others are kept for
#     YAML / legacy-config compatibility and are silently ignored.
#     """
#     alpha:   float = 1.0   # IoU weight (active)
#     # ── legacy fields — ignored in v9 ──────────────────────────
#     beta:    float = 0.0   # was r2 conf-delta  (removed: SNR too low)
#     gamma:   float = 0.0   # was r3 smoothness  (removed: taught do-nothing)
#     delta:   float = 0.0   # was r4 template    (absorbed into action space)
#     w_delta: float = 0.0   # was Δ-IoU bonus    (removed: reward hacking)
#     w_gate:  float = 0.0   # was template gate  (removed)


# # ── Reward info ───────────────────────────────────────────────────────

# @dataclass
# class RewardInfo:
#     """
#     Reward breakdown for logging / StepInfo.
#     Legacy fields kept so env.py getattr() fallbacks still work.
#     """
#     total:       float
#     r_abs:       float          # = alpha * IoU(b_hat, gt)
#     iou_raw:     float          # raw IoU value for TensorBoard
#     # legacy fields (always 0 in v9) ─────────────────────────────
#     r_delta:     float = 0.0
#     r_gate:      float = 0.0
#     delta_iou:   float = 0.0
#     # kept so `getattr(info, "quality", ...)` works in old env.py
#     quality:     float = 0.0
#     # kept so `info.r1_iou` etc. work if any logging code uses them
#     r1_iou:      float = 0.0
#     r2_conf:     float = 0.0
#     r3_smooth:   float = 0.0
#     r4_template: float = 0.0


# # ── Running normalizer ────────────────────────────────────────────────

# class RunningNormalizer:
#     """
#     Welford online mean/variance normalizer.
#     Applied to the TOTAL reward only — never to individual terms.

#     During warm-up (first `warmup` steps) returns the raw value
#     clipped to [-clip, +clip] so the critic sees reasonable targets
#     before statistics are reliable.
#     """

#     def __init__(self, clip: float = 5.0, warmup: int = 200):
#         self.clip    = clip
#         self.warmup  = warmup
#         self.mean    = 0.0
#         self.M2      = 0.0
#         self.count   = 0

#     def __call__(self, x: float) -> float:
#         self.count += 1
#         delta       = x - self.mean
#         self.mean  += delta / self.count
#         delta2      = x - self.mean
#         self.M2    += delta * delta2
#         var         = self.M2 / self.count if self.count > 1 else 1.0
#         std         = float(np.sqrt(var + 1e-8))

#         if self.count < self.warmup:
#             return float(np.clip(x, -self.clip, self.clip))
#         return float(np.clip((x - self.mean) / std, -self.clip, self.clip))

#     @property
#     def std(self) -> float:
#         var = self.M2 / max(self.count - 1, 1)
#         return float(np.sqrt(var + 1e-8))


# # ── Main reward class ─────────────────────────────────────────────────

# class CompositeReward:
#     """
#     v9 Composite Reward — pure IoU on b_hat, total normalization only.

#     The policy controls template selection (KEEP / UPDATE / RESET).
#     Template selection is causally upstream of OSTrack inference:
#       good template → better attention features → better b_hat → higher AUC.

#     BBox correction (bbox_action) is disabled in v9 (env sets b_star=b_hat).
#     Even if bbox_action were non-zero, this reward ignores b_star entirely.

#     Usage (unchanged from v2–v8):
#         reward_fn = CompositeReward(weights, normalize=True)
#         reward_fn.reset()          # start of episode
#         r, info = reward_fn.compute(
#             pred_bbox       = b_star,   # ignored — b_hat used for reward
#             gt_bbox         = gt,
#             b_hat           = b_hat,    # raw OSTrack output ← KEY
#             confidence      = conf,     # accepted, not used
#             template_action = action,   # accepted, not used
#             bbox_action     = a1,       # accepted, not used
#             motion_mag      = mag,      # accepted, not used
#             patch           = patch,    # accepted, not used
#         )
#     """

#     def __init__(self,
#                  weights:   RewardWeights = None,
#                  normalize: bool = True,
#                  use_gt:    bool = True):
#         """
#         Args:
#             weights   : RewardWeights (only .alpha is used)
#             normalize : apply Welford normalization to total reward
#             use_gt    : legacy flag — always True in training; ignored
#         """
#         self.w         = weights or RewardWeights()
#         self.normalize = normalize
#         self.norm      = RunningNormalizer(clip=5.0, warmup=200)
#         self.step      = 0

#     # ── Episode lifecycle ──────────────────────────────────────────

#     def reset(self):
#         """Call at the start of each tracking episode."""
#         self.step = 0
#         # Note: RunningNormalizer keeps stats across episodes (intentional).
#         # Resetting it would discard the running mean/std, destabilising
#         # the critic during the warm-up of every new episode.

#     # ── IoU helper ─────────────────────────────────────────────────

#     @staticmethod
#     def _giou(pred: torch.Tensor,
#               gt:   torch.Tensor,
#               eps:  float = 1e-7) -> float:
#         """
#         Generalised IoU shifted to [0, 1].

#         GIoU ∈ [-1, 1]  →  (GIoU + 1) / 2 ∈ [0, 1]

#         Using GIoU instead of plain IoU provides a gradient signal
#         even when boxes do not overlap (IoU would be 0 for all
#         non-overlapping cases, giving no ordering information).
#         """
#         def to_xyxy(b):
#             cx, cy, w, h = float(b[0]), float(b[1]), float(b[2]), float(b[3])
#             return cx - w/2, cy - h/2, cx + w/2, cy + h/2

#         px1, py1, px2, py2 = to_xyxy(pred)
#         gx1, gy1, gx2, gy2 = to_xyxy(gt)

#         # Intersection
#         iw = max(0.0, min(px2, gx2) - max(px1, gx1))
#         ih = max(0.0, min(py2, gy2) - max(py1, gy1))
#         inter = iw * ih

#         # Union
#         pa    = float(pred[2] * pred[3])
#         ga    = float(gt[2]   * gt[3])
#         union = pa + ga - inter + eps
#         iou   = inter / union

#         # Enclosing box
#         enc_w = max(px2, gx2) - min(px1, gx1)
#         enc_h = max(py2, gy2) - min(py1, gy1)
#         enc   = max(eps, enc_w * enc_h)

#         giou = iou - (enc - union) / enc
#         return float((giou + 1.0) / 2.0)   # shift to [0, 1]

#     # ── Main compute ───────────────────────────────────────────────

#     def compute(self,
#                 pred_bbox:       torch.Tensor,
#                 gt_bbox:         torch.Tensor,
#                 b_hat:           Optional[torch.Tensor] = None,
#                 confidence:      float = 0.0,
#                 template_action: int   = 0,
#                 bbox_action:     Optional[torch.Tensor] = None,
#                 motion_mag:      float = 0.0,
#                 patch:           Optional[torch.Tensor] = None,
#                 ) -> Tuple[float, RewardInfo]:
#         """
#         Compute v9 reward for one timestep.

#         Args:
#             pred_bbox       : b_star — RL-corrected bbox.
#                               Used ONLY for iou_raw logging.
#                               NOT used for the actual reward signal.
#             gt_bbox         : ground-truth bbox (cx,cy,w,h) normalised.
#             b_hat           : raw OSTrack output bbox.
#                               Used for the reward signal.
#                               If None (e.g. old env.py), falls back to
#                               pred_bbox (b_star ≈ b_hat when max_delta=0).
#             confidence      : ignored in v9 (kept for API compat).
#             template_action : ignored in v9 (kept for API compat).
#             bbox_action     : ignored in v9 (kept for API compat).
#             motion_mag      : ignored in v9 (kept for API compat).
#             patch           : ignored in v9 (kept for API compat).

#         Returns:
#             total_reward : float  (normalised scalar for PPO)
#             info         : RewardInfo  (breakdown for logging)
#         """
#         # Use b_hat for reward; fall back to pred_bbox if not provided.
#         reward_bbox = b_hat if b_hat is not None else pred_bbox

#         # ── r_abs: GIoU(b_hat, gt) ────────────────────────────────
#         iou_raw = self._giou(reward_bbox, gt_bbox)
#         r_abs   = self.w.alpha * iou_raw

#         # ── Normalise total ───────────────────────────────────────
#         total_raw = r_abs
#         total     = self.norm(total_raw) if self.normalize else total_raw

#         self.step += 1

#         info = RewardInfo(
#             total   = float(total),
#             r_abs   = float(r_abs),
#             iou_raw = float(iou_raw),
#             # legacy fields — all zero
#             r1_iou  = float(iou_raw),   # kept for any logging that reads r1_iou
#         )
#         return float(total), info

#     # ── Diagnostics ────────────────────────────────────────────────

#     def get_diagnostics(self) -> dict:
#         """Running normaliser stats for TensorBoard."""
#         return {
#             'reward_norm_mean': float(self.norm.mean),
#             'reward_norm_std':  float(self.norm.std),
#             'reward_norm_count': int(self.norm.count),
#         }
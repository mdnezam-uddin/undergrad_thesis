# training_trackingnet/env.py — v9
#
# KEY CHANGES vs v8:
#
#   [1] BBox action DISABLED:
#         b_star = b_hat  (no RL correction applied)
#         Rationale: RL bbox correction is applied AFTER OSTrack inference.
#         OSTrack's visual features were computed from the uncorrected crop.
#         The correction has no causal effect on the tracker's internal state.
#         In v5–v8, the policy could only hurt AUC, never help it.
#
#   [2] b_hat passed to reward:
#         reward_fn.compute(..., b_hat=b_hat)
#         The reward now measures raw OSTrack quality, not RL-corrected quality.
#         This ensures the policy gets credit only for template decisions.
#
#   [3] Template update uses b_hat (not b_star):
#         self.tracker.update_template(frame_ref, b_hat)
#         Since b_star == b_hat in v9, this is equivalent, but made explicit.
#
#   [4] _check_done uses b_hat IoU:
#         Episode termination based on raw tracker quality, not RL correction.
#
# WHAT IS UNCHANGED:
#   - OSTrackWrapper, StateComposer, BBoxMotionEstimator usage
#   - Coordinate conversion (pixel xywh → normalised cxcywh)
#   - State composition (_compose_state)
#   - All frame loading helpers
#   - StepInfo construction (all fields preserved)

import os
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.env import OSTrackWrapper, EnvConfig, StepInfo
from input.motion_estimator import BBoxMotionEstimator
from perception.state_composer import StateComposer
from reward.iou_reward import compute_iou
from reward.reward import CompositeReward, RewardWeights


class TrackingNetEnv:
    """
    TrackingNet RL environment — v9.

    v9 policy controls TEMPLATE SELECTION only (KEEP / UPDATE / RESET).
    BBox correction is disabled: b_star = b_hat at every step.

    Template selection is causally upstream of OSTrack inference:
      good template → better cross-attention features → better b_hat → higher AUC.

    TrackingNet annotations are pixel-space xywh; converted to
    normalised cxcywh at reset() — unchanged from v7/v8.
    """

    def __init__(
        self,
        ostrack_model=None,
        config: EnvConfig = None,
        reward_weights: RewardWeights = None,
        reward_normalize: bool = True,
        ostrack_param_name: str = "vitb_384_mae_ce_32x4_got10k_ep100",
    ):
        _ = ostrack_model  # kept for trainer API compatibility

        self.config = config or EnvConfig()
        self.device = self.config.device

        self.tracker = OSTrackWrapper(
            parameter_name=ostrack_param_name,
            dataset_name="gotv",
            feat_dim=512,
            device=self.device,
        )
        self.motion_estimator = BBoxMotionEstimator()
        self.state_composer   = StateComposer(feat_dim=512)
        self.reward_fn = CompositeReward(
            weights=reward_weights or RewardWeights(),
            normalize=reward_normalize,
            use_gt=True,
        )

        self.frames:           List[object]          = []
        self.gt_bboxes:        List[torch.Tensor]    = []
        self.frame_idx:        int                   = 0
        self.curr_bbox:        Optional[torch.Tensor] = None
        self._tau:             int                   = 0
        self._episode_rewards: List[float]           = []

        self._H: Optional[int] = None
        self._W: Optional[int] = None

    # ── Coordinate helpers ─────────────────────────────────────────────

    def _xywh_pixel_to_norm_cxcywh(
        self, xywh: np.ndarray, H: int, W: int
    ) -> torch.Tensor:
        """TrackingNet pixel xywh → normalised cxcywh."""
        x, y, w, h = float(xywh[0]), float(xywh[1]), float(xywh[2]), float(xywh[3])
        return torch.tensor(
            [(x + w/2)/W, (y + h/2)/H, w/W, h/H], dtype=torch.float32
        )

    def _get_frame_hw(self, frame_ref) -> Tuple[int, int]:
        if isinstance(frame_ref, np.ndarray):
            return frame_ref.shape[0], frame_ref.shape[1]
        img = cv2.imread(str(frame_ref))
        if img is None:
            raise FileNotFoundError(f"Cannot read frame: {frame_ref}")
        return img.shape[0], img.shape[1]

    # ── Episode lifecycle ──────────────────────────────────────────────

    def reset(
        self,
        frames: List[object],
        gt_bboxes_xywh: np.ndarray,
    ) -> torch.Tensor:
        """
        Reset for a new TrackingNet sequence.

        Args:
            frames          : list of file paths or np.ndarray images
            gt_bboxes_xywh  : (N, 4) pixel xywh annotations

        Returns:
            s_0 : [516] initial RL state
        """
        assert len(frames) == len(gt_bboxes_xywh), (
            f"Frame/anno mismatch: {len(frames)} vs {len(gt_bboxes_xywh)}"
        )
        assert len(frames) >= 2, "Need at least 2 frames per episode"

        self._H, self._W = self._get_frame_hw(frames[0])
        self.frames = frames

        self.gt_bboxes = [
            self._xywh_pixel_to_norm_cxcywh(gt_bboxes_xywh[i], self._H, self._W)
            for i in range(len(gt_bboxes_xywh))
        ]

        self.frame_idx        = 1
        self._tau             = 0
        self._episode_rewards = []

        self.reward_fn.reset()
        self.motion_estimator.reset()

        init_bbox = self.gt_bboxes[0].clone()
        self.curr_bbox = init_bbox.clone()
        self.tracker.initialize(self.frames[0], init_bbox)
        self.motion_estimator.update(init_bbox)

        return self._compose_state(init_bbox)

    # ── Step ───────────────────────────────────────────────────────────

    def step(
        self,
        bbox_action: torch.Tensor,
        template_action: int,
    ) -> Tuple[torch.Tensor, float, bool, StepInfo]:
        """
        Execute one RL step.

        v9 change: bbox_action is IGNORED.
          b_star = b_hat  (no correction applied)
        The policy controls template selection only.

        Args:
            bbox_action     : [4] — accepted for API compat, NOT applied.
            template_action : int — 0=KEEP, 1=UPDATE, 2=RESET.

        Returns:
            (s_next, reward, done, info)
        """
        bbox_action_cpu = torch.as_tensor(
            bbox_action, dtype=torch.float32
        ).detach().cpu()

        # ── Guard: past sequence end ─────────────────────────────────
        if self.frame_idx >= len(self.frames):
            pred_bbox = (self.curr_bbox.clone()
                         if self.curr_bbox is not None
                         else torch.zeros(4, dtype=torch.float32))
            gt_bbox = self.gt_bboxes[-1].clone()
            terminal_info = StepInfo(
                frame_idx       = self.frame_idx,
                pred_bbox       = pred_bbox,
                gt_bbox         = gt_bbox,
                iou             = float(compute_iou(pred_bbox, gt_bbox).item()),
                confidence      = self.tracker.get_confidence(),
                template_action = int(template_action),
                quality         = 0.0,
                reward_info     = None,
                done            = True,
                fail_reason     = "sequence_end_guard",
                b_hat           = pred_bbox.clone(),
                b_star          = pred_bbox.clone(),
                a1              = bbox_action_cpu,
                a2              = int(template_action),
            )
            s_next = torch.zeros(self.state_composer.dim, dtype=torch.float32)
            return s_next, 0.0, True, terminal_info

        frame_ref = self.frames[self.frame_idx]
        gt_bbox   = self.gt_bboxes[self.frame_idx]

        # ── OSTrack inference ────────────────────────────────────────
        b_hat = self.tracker.track(frame_ref).detach().cpu()

        # ── v9: NO bbox correction — b_star = b_hat ──────────────────
        # bbox_action is stored in the PPO buffer (policy still outputs it)
        # but it has zero effect on tracking. The policy learns to output
        # near-zero actions naturally once it receives no reward signal
        # for bbox corrections.
        b_star = b_hat.clone()
        self.curr_bbox = b_star.clone()

        # Feed b_star back to tracker (= b_hat, so no change to tracker state)
        self.tracker.set_state_bbox(b_star)

        # ── Template management ──────────────────────────────────────
        if template_action == 1:       # UPDATE
            self.tracker.update_template(frame_ref, b_hat)
            self._tau = 0
        elif template_action == 2:     # RESET
            self.tracker.reset_template()
            self._tau = 0
        else:                          # KEEP
            self._tau += 1

        # ── Reward ───────────────────────────────────────────────────
        conf       = self.tracker.get_confidence()
        motion_mag = self.motion_estimator.get_motion_magnitude()

        reward, reward_info = self.reward_fn.compute(
            pred_bbox       = b_star,
            gt_bbox         = gt_bbox,
            b_hat           = b_hat,           # ← reward uses raw OSTrack output
            confidence      = conf,
            template_action = int(template_action),
            bbox_action     = bbox_action_cpu,
            motion_mag      = motion_mag,
        )
        self._episode_rewards.append(float(reward))

        # ── Done check (based on b_hat IoU — raw tracker quality) ────
        plain_iou  = float(compute_iou(b_hat, gt_bbox).item())
        done, fail = self._check_done(plain_iou)

        self.motion_estimator.update(b_hat)
        self.frame_idx += 1

        if not done and self.frame_idx < len(self.frames):
            s_next = self._compose_state(b_hat)
        else:
            done   = True
            s_next = torch.zeros(
                self.state_composer.dim, dtype=torch.float32
            )

        # quality field: use r_gate if present, else 0
        quality = float(getattr(reward_info, "r_gate",
                        getattr(reward_info, "quality", 0.0)))

        info = StepInfo(
            frame_idx       = self.frame_idx,
            pred_bbox       = b_star,
            gt_bbox         = gt_bbox,
            iou             = plain_iou,
            confidence      = conf,
            template_action = int(template_action),
            quality         = quality,
            reward_info     = reward_info,
            done            = done,
            fail_reason     = fail,
            b_hat           = b_hat,
            b_star          = b_star,
            a1              = bbox_action_cpu,
            a2              = int(template_action),
        )

        return s_next, float(reward), done, info

    # ── State composition ──────────────────────────────────────────────

    def _compose_state(self, bbox_now: torch.Tensor) -> torch.Tensor:
        feat    = self.tracker.get_features(self.device).unsqueeze(0)
        conf    = torch.tensor(
            [[self.tracker.get_confidence()]],
            dtype=torch.float32, device=self.device,
        )
        delta_m = self.motion_estimator.get_delta().to(self.device)
        tau     = torch.tensor(
            [float(self._tau) / float(max(1, self.config.max_steps))],
            dtype=torch.float32, device=self.device,
        )
        s_t = self.state_composer.compose(feat, conf, delta_m, tau)
        return s_t.squeeze(0).detach().cpu()

    def episode_return(self) -> float:
        return float(sum(self._episode_rewards))

    # ── Frame helpers ──────────────────────────────────────────────────

    def _get_frame_np(self, frame_ref) -> np.ndarray:
        if isinstance(frame_ref, np.ndarray):
            return frame_ref
        img = cv2.imread(str(frame_ref))
        if img is None:
            raise FileNotFoundError(f"Cannot read frame: {frame_ref}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _crop_patch(
        self, frame: np.ndarray, bbox: torch.Tensor, out_size: int
    ) -> np.ndarray:
        H, W = frame.shape[:2]
        cx, cy, bw, bh = [float(v) for v in bbox.tolist()]
        cx_px = int(cx * W);  cy_px = int(cy * H)
        bw_px = max(2, int(bw * W * self.config.context_ratio))
        bh_px = max(2, int(bh * H * self.config.context_ratio))
        x1 = cx_px - bw_px // 2;  y1 = cy_px - bh_px // 2
        x2 = cx_px + bw_px // 2;  y2 = cy_px + bh_px // 2
        pl = max(0, -x1);  pt = max(0, -y1)
        pr = max(0, x2-W); pb = max(0, y2-H)
        if pl or pt or pr or pb:
            frame = cv2.copyMakeBorder(
                frame, pt, pb, pl, pr, cv2.BORDER_REPLICATE
            )
            x1+=pl; x2+=pl; y1+=pt; y2+=pt
        crop = frame[max(0,y1):max(y1+1,y2), max(0,x1):max(x1+1,x2)]
        return cv2.resize(
            crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR
        )

    def _check_done(self, iou: float) -> Tuple[bool, str]:
        """Episode termination based on raw b_hat IoU."""
        if self.frame_idx >= len(self.frames) - 1:
            return True, "sequence_end"
        if self.frame_idx >= self.config.max_steps:
            return True, "max_steps"
        if iou < self.config.fail_threshold:
            return True, "tracking_failure"
        return False, ""
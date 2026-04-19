# adaptrack/training/env.py
# Tracking environment driven by OSTrack's own stateful tracking loop.

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from input.motion_estimator import BBoxMotionEstimator
from perception.state_composer import StateComposer
from reward.iou_reward import compute_iou
from reward.reward import CompositeReward, RewardWeights


@dataclass
class EnvConfig:
    search_size: int = 384
    template_size: int = 192
    context_ratio: float = 2.0
    max_steps: int = 300
    fail_threshold: float = 0.1
    device: str = "cuda"


@dataclass
class StepInfo:
    frame_idx: int
    pred_bbox: torch.Tensor
    gt_bbox: torch.Tensor
    iou: float
    confidence: float
    template_action: int
    quality: float
    reward_info: object
    done: bool
    fail_reason: str = ""
    b_hat: Optional[torch.Tensor] = None
    b_star: Optional[torch.Tensor] = None
    a1: Optional[torch.Tensor] = None
    a2: Optional[int] = None


class OSTrackWrapper:
    """Thin stateful wrapper around lib.test.evaluation.Tracker('ostrack', ...)."""

    def __init__(self, parameter_name: str, dataset_name: str = "gotv", feat_dim: int = 512, device: str = "cuda"):
        from lib.test.evaluation.tracker import Tracker as EvalTracker

        self._factory = EvalTracker("ostrack", parameter_name, dataset_name)
        params = self._factory.get_parameters()
        params.debug = 0
        self._tracker = self._factory.create_tracker(params)

        self._feat_dim = feat_dim
        self._device = device
        self._H = None
        self._W = None
        self._last_bbox_norm = None
        self._last_conf = 0.5
        self._last_feat = None

        # ViT-B embed dim(768) -> state feat dim(512)
        self.feat_proj = torch.nn.Linear(768, feat_dim).to(device)
        torch.nn.init.orthogonal_(self.feat_proj.weight)
        torch.nn.init.constant_(self.feat_proj.bias, 0.0)

        self._z0_frame = None
        self._z0_bbox = None
        self._feat_warn_shown = False
        self._min_box_px = 2.0

    @staticmethod
    def _load_frame(frame_ref):
        if isinstance(frame_ref, np.ndarray):
            return frame_ref
        img = cv2.imread(str(frame_ref))
        if img is None:
            raise FileNotFoundError(f"Could not read frame: {frame_ref}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _norm_cxcywh_to_xywh(norm_box: torch.Tensor, H: int, W: int) -> List[float]:
        cx, cy, bw, bh = [float(x) for x in norm_box.tolist()]
        w = bw * W
        h = bh * H
        x = cx * W - 0.5 * w
        y = cy * H - 0.5 * h
        return [x, y, w, h]

    @staticmethod
    def _xywh_to_norm_cxcywh(xywh: List[float], H: int, W: int) -> torch.Tensor:
        x, y, w, h = [float(v) for v in xywh]
        cx = (x + 0.5 * w) / W
        cy = (y + 0.5 * h) / H
        bw = w / W
        bh = h / H
        return torch.tensor([cx, cy, bw, bh], dtype=torch.float32)

    def _sanitize_norm_bbox(self, norm_box: torch.Tensor) -> torch.Tensor:
        b = torch.as_tensor(norm_box, dtype=torch.float32).detach().cpu().clone()

        if self._H is None or self._W is None:
            b = torch.nan_to_num(b, nan=0.5, posinf=1.0, neginf=0.0)
            b[:2] = b[:2].clamp(0.0, 1.0)
            b[2:] = b[2:].clamp(1e-3, 1.0)
            return b

        min_bw = max(self._min_box_px / float(self._W), 1e-4)
        min_bh = max(self._min_box_px / float(self._H), 1e-4)

        b = torch.nan_to_num(b, nan=0.5, posinf=1.0, neginf=0.0)
        b[2] = b[2].clamp(min_bw, 1.0)
        b[3] = b[3].clamp(min_bh, 1.0)
        b[0] = b[0].clamp(0.5 * b[2], 1.0 - 0.5 * b[2])
        b[1] = b[1].clamp(0.5 * b[3], 1.0 - 0.5 * b[3])
        return b

    def sanitize_bbox(self, norm_box: torch.Tensor) -> torch.Tensor:
        return self._sanitize_norm_bbox(norm_box)

    def _sanitize_tracker_state_xywh(self) -> None:
        if self._H is None or self._W is None or not hasattr(self._tracker, "state"):
            return
        state = getattr(self._tracker, "state", None)
        if state is None:
            return
        try:
            x, y, w, h = [float(v) for v in state]
        except Exception:
            return

        w = float(np.clip(np.nan_to_num(w, nan=self._min_box_px), self._min_box_px, float(self._W)))
        h = float(np.clip(np.nan_to_num(h, nan=self._min_box_px), self._min_box_px, float(self._H)))
        cx = float(np.nan_to_num(x + 0.5 * w, nan=0.5 * self._W))
        cy = float(np.nan_to_num(y + 0.5 * h, nan=0.5 * self._H))
        cx = float(np.clip(cx, 0.5 * w, float(self._W) - 0.5 * w))
        cy = float(np.clip(cy, 0.5 * h, float(self._H) - 0.5 * h))
        self._tracker.state = [cx - 0.5 * w, cy - 0.5 * h, w, h]

    def initialize(self, frame_ref, init_bbox_norm: torch.Tensor) -> None:
        frame = self._load_frame(frame_ref)
        self._H, self._W = frame.shape[:2]
        init_bbox_norm = self._sanitize_norm_bbox(init_bbox_norm)
        init_xywh = self._norm_cxcywh_to_xywh(init_bbox_norm, self._H, self._W)
        self._tracker.initialize(frame, {"init_bbox": init_xywh})
        self._last_bbox_norm = init_bbox_norm.detach().cpu().clone()
        self._last_conf = 0.5
        self._last_feat = torch.zeros(self._feat_dim, dtype=torch.float32)

        self._z0_frame = frame_ref
        self._z0_bbox = init_bbox_norm.detach().cpu().clone()

    def track(self, frame_ref) -> torch.Tensor:
        frame = self._load_frame(frame_ref)
        if self._H is None or self._W is None:
            self._H, self._W = frame.shape[:2]

        try:
            out = self._tracker.track(frame, info={})
        except Exception as e:
            # Recover from invalid/tiny tracker state and keep training alive.
            if "Too small bounding box" in str(e):
                self._sanitize_tracker_state_xywh()
                try:
                    out = self._tracker.track(frame, info={})
                except Exception:
                    if self._last_bbox_norm is not None:
                        self._last_conf = 0.0
                        if self._last_feat is None:
                            self._last_feat = torch.zeros(self._feat_dim, dtype=torch.float32)
                        return self._last_bbox_norm.clone()
                    raise
            else:
                raise
        pred_xywh = out["target_bbox"]
        pred_norm = self._sanitize_norm_bbox(self._xywh_to_norm_cxcywh(pred_xywh, self._H, self._W))
        self._last_bbox_norm = pred_norm.clone()

        if "confidence" in out:
            self._last_conf = float(out["confidence"])
        elif "score" in out:
            self._last_conf = float(out["score"])
        elif hasattr(self._tracker, "state_score"):
            self._last_conf = float(self._tracker.state_score)
        else:
            self._last_conf = 0.5

        self._last_feat = self._extract_features()
        return pred_norm

    def _extract_features(self) -> torch.Tensor:
        feat = None

        for attr in [
            "last_backbone_feat",
            "search_feat",
            "feat",
            "enc_opt",
            "backbone_feat",
            "output_embed",
        ]:
            if hasattr(self._tracker, attr):
                feat = getattr(self._tracker, attr)
                if feat is not None:
                    break

        if feat is None and hasattr(self._tracker, "network"):
            net = self._tracker.network
            for attr in ["search_feat", "feat", "enc_opt", "backbone_feat", "output_embed"]:
                if hasattr(net, attr):
                    feat = getattr(net, attr)
                    if feat is not None:
                        break

        if feat is None:
            if not self._feat_warn_shown:
                attrs = [a for a in dir(self._tracker) if "feat" in a.lower() or "embed" in a.lower()]
                print("WARNING: OSTrackWrapper cannot find backbone features. "
                      f"Available feature attrs: {attrs}")
                self._feat_warn_shown = True
            return torch.zeros(self._feat_dim, dtype=torch.float32)

        if isinstance(feat, (list, tuple)) and len(feat) > 0:
            feat = feat[-1]

        if not isinstance(feat, torch.Tensor):
            return torch.zeros(self._feat_dim, dtype=torch.float32)

        f = feat.detach().float()
        if f.dim() == 3:
            # [B, N, D] -> [D]
            f = f.mean(dim=1).squeeze(0)
        elif f.dim() == 2:
            # [N, D] or [B, D]
            f = f.mean(dim=0)
        elif f.dim() == 1:
            pass
        else:
            f = f.flatten()

        if f.shape[0] != self._feat_dim:
            if f.shape[0] < 768:
                f = torch.nn.functional.pad(f, (0, 768 - f.shape[0]))
            else:
                f = f[:768]
            f = self.feat_proj(f.to(self._device)).detach().cpu()
        else:
            f = f.detach().cpu()

        return f

    def set_state_bbox(self, bbox_norm: torch.Tensor) -> None:
        if self._H is None or self._W is None:
            return
        bbox_norm = self._sanitize_norm_bbox(bbox_norm)
        xywh = self._norm_cxcywh_to_xywh(bbox_norm.detach().cpu(), self._H, self._W)
        self._tracker.state = xywh
        self._last_bbox_norm = bbox_norm.detach().cpu().clone()

    def update_template(self, frame_ref, bbox_norm: torch.Tensor) -> None:
        frame = self._load_frame(frame_ref)
        bbox_norm = self._sanitize_norm_bbox(bbox_norm)
        xywh = self._norm_cxcywh_to_xywh(bbox_norm.detach().cpu(), self._H, self._W)
        if hasattr(self._tracker, "update_template"):
            # Skip invalid tiny boxes that cannot produce a valid template crop.
            if xywh[2] < 2.0 or xywh[3] < 2.0:
                return
            try:
                self._tracker.update_template(frame, xywh)
            except Exception:
                return

    def reset_template(self) -> None:
        if self._z0_frame is None or self._z0_bbox is None:
            return
        frame = self._load_frame(self._z0_frame)
        xywh = self._norm_cxcywh_to_xywh(self._z0_bbox.detach().cpu(), self._H, self._W)
        if hasattr(self._tracker, "update_template"):
            try:
                self._tracker.update_template(frame, xywh)
            except Exception:
                return

    def get_features(self, device: str) -> torch.Tensor:
        if self._last_feat is not None:
            return self._last_feat.to(device)
        return torch.zeros(self._feat_dim, dtype=torch.float32, device=device)

    def get_confidence(self) -> float:
        return float(self._last_conf)


class TrackingEnv:
    """
    Tracking environment where bbox source is OSTrack itself.
    RL only refines OSTrack prediction and optionally controls template action.
    """

    def __init__(
        self,
        ostrack_model=None,
        config: EnvConfig = None,
        reward_weights: RewardWeights = None,
        reward_normalize: bool = True,
        ostrack_param_name: str = "vitb_384_mae_ce_32x4_got10k_ep100",
    ):
        _ = ostrack_model  # Kept for compatibility with trainer wiring.

        self.config = config or EnvConfig()
        self.device = self.config.device

        self.tracker = OSTrackWrapper(
            parameter_name=ostrack_param_name,
            dataset_name="gotv",
            feat_dim=512,
            device=self.device,
        )
        self.motion_estimator = BBoxMotionEstimator()
        self.state_composer = StateComposer(feat_dim=512)
        self.reward_fn = CompositeReward(
            weights=reward_weights or RewardWeights(),
            normalize=reward_normalize,
            use_gt=True,
        )

        self.frames: List[object] = []
        self.gt_bboxes: List[torch.Tensor] = []
        self.frame_idx: int = 0
        self.curr_bbox: Optional[torch.Tensor] = None
        self._tau: int = 0
        self._episode_rewards: List[float] = []

    def reset(self, frames: List[object], gt_bboxes: List[torch.Tensor]) -> torch.Tensor:
        assert len(frames) == len(gt_bboxes), "frames and gt_bboxes must have same length"
        assert len(frames) >= 2, "Need at least 2 frames per episode"

        self.frames = frames
        self.gt_bboxes = [torch.as_tensor(b, dtype=torch.float32).detach().cpu() for b in gt_bboxes]
        self.frame_idx = 1
        self._tau = 0
        self._episode_rewards = []

        self.reward_fn.reset()
        self.motion_estimator.reset()

        init_bbox = self.gt_bboxes[0].clone()
        self.curr_bbox = init_bbox.clone()
        self.tracker.initialize(self.frames[0], init_bbox)
        self.motion_estimator.update(init_bbox)

        return self._compose_state(init_bbox)

    def step(self, bbox_action: torch.Tensor, template_action: int) -> Tuple[torch.Tensor, float, bool, StepInfo]:
        # Defensive guard: if trainer calls step at/past sequence end,
        # return a terminal transition instead of indexing out of bounds.
        if self.frame_idx >= len(self.frames):
            pred_bbox = self.curr_bbox.clone() if self.curr_bbox is not None else torch.zeros(4, dtype=torch.float32)
            gt_bbox = self.gt_bboxes[-1].clone() if len(self.gt_bboxes) > 0 else pred_bbox.clone()
            terminal_info = StepInfo(
                frame_idx=self.frame_idx,
                pred_bbox=pred_bbox,
                gt_bbox=gt_bbox,
                iou=float(compute_iou(pred_bbox, gt_bbox).item()) if pred_bbox.numel() == 4 else 0.0,
                confidence=self.tracker.get_confidence(),
                template_action=int(template_action),
                quality=0.0,
                reward_info=None,
                done=True,
                fail_reason="sequence_end_guard",
                b_hat=pred_bbox.clone(),
                b_star=pred_bbox.clone(),
                a1=torch.as_tensor(bbox_action, dtype=torch.float32).detach().cpu(),
                a2=int(template_action),
            )
            s_next = torch.zeros(self.state_composer.dim, dtype=torch.float32)
            return s_next, 0.0, True, terminal_info

        frame_ref = self.frames[self.frame_idx]
        gt_bbox = self.gt_bboxes[self.frame_idx]

        b_hat = self.tracker.track(frame_ref).detach().cpu()

        bbox_action_cpu = torch.as_tensor(bbox_action, dtype=torch.float32).detach().cpu()
        b_star = self.tracker.sanitize_bbox((b_hat + bbox_action_cpu).clamp(0.0, 1.0))
        self.curr_bbox = b_star.clone()

        # Ensure OSTrack next-step search is centered on the refined box.
        self.tracker.set_state_bbox(b_star)

        if template_action == 1:
            self.tracker.update_template(frame_ref, b_star)
            self._tau = 0
        elif template_action == 2:
            self.tracker.reset_template()
            self._tau = 0
        else:
            self._tau += 1

        frame_np = self._get_frame(frame_ref)
        patch = self._crop_patch(frame_np, b_star, self.config.template_size)

        motion_mag = self.motion_estimator.get_motion_magnitude()
        conf = self.tracker.get_confidence()

        reward, reward_info = self.reward_fn.compute(
            pred_bbox=b_star,
            confidence=conf,
            bbox_action=bbox_action_cpu,
            template_action=int(template_action),
            motion_mag=motion_mag,
            gt_bbox=gt_bbox,
            patch=patch,
        )
        self._episode_rewards.append(float(reward))

        plain_iou = float(compute_iou(b_star, gt_bbox).item())
        done, fail_reason = self._check_done(plain_iou)

        self.motion_estimator.update(b_star)

        self.frame_idx += 1
        if not done and self.frame_idx < len(self.frames):
            s_next = self._compose_state(b_star)
        else:
            done = True
            s_next = torch.zeros(self.state_composer.dim, dtype=torch.float32)

        info = StepInfo(
            frame_idx=self.frame_idx,
            pred_bbox=b_star,
            gt_bbox=gt_bbox,
            iou=plain_iou,
            confidence=conf,
            template_action=int(template_action),
            quality=reward_info.quality,
            reward_info=reward_info,
            done=done,
            fail_reason=fail_reason,
            b_hat=b_hat,
            b_star=b_star,
            a1=bbox_action_cpu,
            a2=int(template_action),
        )

        return s_next, float(reward), done, info

    def _compose_state(self, bbox_now: torch.Tensor) -> torch.Tensor:
        feat = self.tracker.get_features(self.device).unsqueeze(0)  # [1,512]
        conf = torch.tensor([[self.tracker.get_confidence()]], dtype=torch.float32, device=self.device)
        delta_m = self.motion_estimator.get_delta().to(self.device)
        tau = torch.tensor([float(self._tau) / float(max(1, self.config.max_steps))], dtype=torch.float32,
                           device=self.device)
        s_t = self.state_composer.compose(feat, conf, delta_m, tau)
        return s_t.squeeze(0).detach().cpu()

    def _get_frame(self, frame_ref) -> np.ndarray:
        if isinstance(frame_ref, np.ndarray):
            return frame_ref
        img = cv2.imread(str(frame_ref))
        if img is None:
            raise FileNotFoundError(f"Could not read frame: {frame_ref}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _crop_patch(self, frame: np.ndarray, bbox: torch.Tensor, out_size: int) -> np.ndarray:
        H, W = frame.shape[:2]
        cx, cy, bw, bh = [float(v) for v in bbox.tolist()]

        cx_px = int(cx * W)
        cy_px = int(cy * H)
        bw_px = max(2, int(bw * W * self.config.context_ratio))
        bh_px = max(2, int(bh * H * self.config.context_ratio))

        x1 = cx_px - bw_px // 2
        y1 = cy_px - bh_px // 2
        x2 = cx_px + bw_px // 2
        y2 = cy_px + bh_px // 2

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - W)
        pad_bottom = max(0, y2 - H)

        if pad_left or pad_top or pad_right or pad_bottom:
            frame = cv2.copyMakeBorder(frame, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE)
            x1 += pad_left
            x2 += pad_left
            y1 += pad_top
            y2 += pad_top

        crop = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
        return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    def _check_done(self, iou: float) -> Tuple[bool, str]:
        if self.frame_idx >= len(self.frames) - 1:
            return True, "sequence_end"
        if self.frame_idx >= self.config.max_steps:
            return True, "max_steps"
        if iou < self.config.fail_threshold:
            return True, "tracking_failure"
        return False, ""

    def episode_return(self) -> float:
        return float(sum(self._episode_rewards))

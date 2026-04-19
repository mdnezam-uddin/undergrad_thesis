# adaptrack/reward/template_reward.py
# r₄ = quality(z_n) if UPDATE else 0 — Template update quality gate
#
# WHY THIS IS A KEY NOVELTY:
#   Most trackers update templates blindly (every N frames, or when
#   confidence > threshold). This leads to "template corruption":
#   the agent updates with a blurry, occluded, or motion-blurred frame,
#   permanently degrading the template bank.
#
#   r₄ provides a QUALITY GATE: the agent is only rewarded for UPDATE
#   actions when the new template is actually high quality.
#   This teaches the agent: "only update when you have a GOOD frame".
#
# RANGE: [-0.5, +1.0]
#   Positive: high-quality update → reward
#   Zero:     KEEP or RESET action → no template quality signal
#   Negative: UPDATE with bad frame → penalty (discourage bad updates)
#
# RESET HANDLING:
#   RESET action gets a small reward if confidence was LOW
#   (good recovery) or a small penalty if confidence was HIGH
#   (unnecessary reset that discards good templates).

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


# Template action codes (must match actor.py)
ACTION_KEEP   = 0
ACTION_UPDATE = 1
ACTION_RESET  = 2


class TemplateQualityReward:
    """
    r₄ — Template update quality reward.

    QUALITY METRICS (weighted combination):
        q₁ = confidence score c_t          (is tracker sure about this frame?)
        q₂ = sharpness score               (is the frame in focus?)
        q₃ = IoU with previous bbox        (is the object stable/not occluded?)
        q₄ = 1 - motion_magnitude          (is the object not blurry from motion?)

    FORMULA:
        quality = w₁·q₁ + w₂·q₂ + w₃·q₃ + w₄·q₄  ∈ [0, 1]

        if action == UPDATE:
            r₄ = quality - quality_threshold
            (positive if quality > threshold, negative otherwise)

        if action == RESET:
            r₄ = reset_bonus if c_{t-1} < low_conf_threshold
                 else -reset_penalty

        if action == KEEP:
            r₄ = 0.0  (no template quality signal)
    """

    def __init__(self,
                 w_confidence:  float = 0.4,
                 w_sharpness:   float = 0.2,
                 w_stability:   float = 0.3,
                 w_motion:      float = 0.1,
                 quality_threshold:    float = 0.6,
                 low_conf_threshold:   float = 0.3,
                 reset_bonus:          float = 0.3,
                 reset_penalty:        float = 0.2,
                 bad_update_penalty:   float = 0.5):

        self.w_confidence  = w_confidence
        self.w_sharpness   = w_sharpness
        self.w_stability   = w_stability
        self.w_motion      = w_motion

        self.quality_threshold  = quality_threshold
        self.low_conf_threshold = low_conf_threshold
        self.reset_bonus        = reset_bonus
        self.reset_penalty      = reset_penalty
        self.bad_update_penalty = bad_update_penalty

        self.prev_conf = None
        self.prev_bbox = None

    def reset(self):
        """Call at start of each tracking sequence."""
        self.prev_conf = None
        self.prev_bbox = None

    def _compute_sharpness(self, patch) -> float:
        """
        Estimate image sharpness using Laplacian variance.
        High variance = sharp edges = good template.

        Args:
            patch : [3, H, W] — template image patch

        Returns:
            sharpness ∈ [0, 1]
        """
        if isinstance(patch, np.ndarray):
            patch = torch.from_numpy(patch)

        # Support either [H, W, 3] or [3, H, W] patch layout.
        if patch.dim() != 3:
            return 0.5
        if patch.shape[0] == 3:
            chw = patch
        else:
            chw = patch.permute(2, 0, 1)

        chw = chw.float()
        if chw.max().item() > 1.0:
            chw = chw / 255.0

        # Convert to grayscale
        gray = 0.299 * chw[0] + 0.587 * chw[1] + 0.114 * chw[2]
        gray = gray.unsqueeze(0).unsqueeze(0)   # [1, 1, H, W]

        # Laplacian kernel
        laplacian_kernel = torch.tensor(
            [[[[0,  1, 0],
               [1, -4, 1],
               [0,  1, 0]]]], dtype=torch.float32
        ).to(gray.device)

        # Apply Laplacian filter
        lap = F.conv2d(gray, laplacian_kernel, padding=1)

        # Variance of Laplacian = sharpness measure
        variance = lap.var().item()

        # Normalize to [0, 1] with sigmoid-like mapping
        sharpness = 1.0 - torch.exp(
            torch.tensor(-variance / 0.01)
        ).item()

        return float(min(max(sharpness, 0.0), 1.0))

    def _compute_stability(self,
                            curr_bbox: torch.Tensor,
                            prev_bbox: Optional[torch.Tensor]) -> float:
        """
        Measures how stable the bbox is between frames.
        Stable bbox = object not occluded/jumping = good template candidate.

        Returns stability ∈ [0, 1]
        """
        if prev_bbox is None:
            return 1.0

        # Center displacement (normalized)
        curr_center = curr_bbox[:2]
        prev_center = prev_bbox[:2]
        displacement = torch.norm(curr_center - prev_center).item()

        # Size change ratio
        curr_size = curr_bbox[2] * curr_bbox[3]
        prev_size = prev_bbox[2] * prev_bbox[3]
        size_ratio = abs(curr_size.item() - prev_size.item()) / (prev_size.item() + 1e-6)

        # Stability = inverse of total change
        instability = displacement + 0.5 * size_ratio
        stability   = max(0.0, 1.0 - instability * 5.0)

        return float(stability)

    def compute_quality(self,
                        confidence:   float,
                        curr_bbox:    torch.Tensor,
                        motion_mag:   float,
                        patch:        Optional[torch.Tensor] = None
                        ) -> float:
        """
        Compute overall template quality score.

        Args:
            confidence : c_t ∈ [0,1]
            curr_bbox  : [4] current bbox
            motion_mag : ||Δm_t||₂ — motion magnitude
            patch      : [3, H, W] template image (optional)

        Returns:
            quality ∈ [0, 1]
        """
        # q₁: Confidence
        q1 = confidence

        # q₂: Sharpness (if patch provided)
        q2 = self._compute_sharpness(patch) if patch is not None else 0.5

        # q₃: Stability
        q3 = self._compute_stability(curr_bbox, self.prev_bbox)

        # q₄: Low motion = not blurry
        q4 = max(0.0, 1.0 - motion_mag * 3.0)

        quality = (self.w_confidence * q1
                   + self.w_sharpness  * q2
                   + self.w_stability  * q3
                   + self.w_motion     * q4)

        return float(quality)

    def compute(self,
                action:       int,
                confidence:   float,
                curr_bbox:    torch.Tensor,
                motion_mag:   float,
                patch:        Optional[torch.Tensor] = None
                ) -> tuple:
        """
        Compute r₄ based on template action taken.

        Args:
            action      : 0/1/2 (KEEP/UPDATE/RESET)
            confidence  : c_t ∈ [0,1]
            curr_bbox   : [4]
            motion_mag  : ||Δm_t||₂
            patch       : [3, H, W] (optional, for sharpness)

        Returns:
            r4      : float — template quality reward
            quality : float — raw quality score (for logging)
        """
        quality = self.compute_quality(confidence, curr_bbox,
                                       motion_mag, patch)

        if action == ACTION_UPDATE:
            # Reward good updates, penalize bad ones
            if quality >= self.quality_threshold:
                r4 = quality - self.quality_threshold    # ∈ [0, 0.4]
            else:
                r4 = -self.bad_update_penalty * (
                    self.quality_threshold - quality
                )                                        # ∈ [-0.3, 0]

        elif action == ACTION_RESET:
            # Reward RESET if tracker was struggling
            if (self.prev_conf is not None
                    and self.prev_conf < self.low_conf_threshold):
                r4 = self.reset_bonus     # Good recovery
            else:
                r4 = -self.reset_penalty  # Unnecessary reset

        else:  # ACTION_KEEP
            r4 = 0.0   # No template quality signal for KEEP

        # Update state
        self.prev_conf = confidence
        self.prev_bbox = curr_bbox.clone()

        return float(r4), float(quality)
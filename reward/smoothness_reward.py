# adaptrack/reward/smoothness_reward.py
# r₃ = -||a¹_t||  — BBox smoothness penalty
#
# WHY THIS EXISTS:
#   In robotics, the tracking output drives physical actuators
#   (camera pan/tilt, robot arm, drone gimbal).
#   Large sudden bbox jumps → jerky actuator commands → mechanical wear,
#   instability, and poor visual tracking for downstream tasks.
#
#   r₃ penalizes large bbox corrections, encouraging the agent to
#   make SMALL, SMOOTH, INCREMENTAL adjustments.
#
# RANGE: (-∞, 0]  — always non-positive (pure penalty)
#
# DESIGN BALANCE:
#   Too large β (weight) → agent never corrects bbox even when needed
#   Too small β          → agent makes wild jumps
#   β = 0.1 is empirically good starting point

import torch
import numpy as np
from collections import deque


class SmoothnessReward:
    """
    r₃ — BBox correction smoothness penalty.

    FORMULA:
        r₃ = -λ_size  · ||a¹_t||₂              (L2 magnitude penalty)
           - λ_accel  · ||a¹_t - a¹_{t-1}||₂   (acceleration penalty)
           - λ_aspect · |Δw - Δh|               (aspect ratio jerk)

    THREE COMPONENTS:
        1. Magnitude penalty  : penalizes large single-step corrections
        2. Acceleration penalty: penalizes sudden CHANGES in correction
           (jerk) — even if each step is small, rapid direction changes
           are bad for actuators
        3. Aspect ratio jerk  : penalizes inconsistent w/h changes
           (object shouldn't suddenly become much wider/taller)
    """

    def __init__(self,
                 lambda_size:   float = 3.0,
                 lambda_accel:  float = 1.0,
                 lambda_aspect: float = 0.5,
                 max_penalty:   float = 1.0):

        self.lambda_size   = lambda_size
        self.lambda_accel  = lambda_accel
        self.lambda_aspect = lambda_aspect
        self.max_penalty   = max_penalty

        self.prev_action   = None

        # History for smoothness analysis
        self.action_history = deque(maxlen=10)

    def reset(self):
        """Call at start of each tracking sequence."""
        self.prev_action    = None
        self.action_history.clear()

    def compute(self, bbox_action: torch.Tensor) -> float:
        """
        Compute r₃ for current bbox refinement action.

        Args:
            bbox_action : [4] — (Δx, Δy, Δw, Δh) correction vector

        Returns:
            r3 : float ≤ 0
        """
        a = bbox_action.detach().cpu()

        # ── Component 1: Magnitude penalty ──────────────────────
        magnitude = torch.norm(a, p=2).item()
        r3_size   = -self.lambda_size * magnitude

        # ── Component 2: Acceleration penalty ───────────────────
        if self.prev_action is not None:
            accel    = torch.norm(a - self.prev_action, p=2).item()
            r3_accel = -self.lambda_accel * accel
        else:
            r3_accel = 0.0

        # ── Component 3: Aspect ratio jerk ──────────────────────
        # Δw and Δh should change together (object scales uniformly)
        delta_w, delta_h = a[2].item(), a[3].item()
        aspect_jerk      = abs(delta_w - delta_h)
        r3_aspect        = -self.lambda_aspect * aspect_jerk

        # ── Total smoothness penalty ─────────────────────────────
        r3 = r3_size + r3_accel + r3_aspect

        # Clip to prevent extreme penalties from dominating
        r3 = max(r3, -self.max_penalty)

        # Update state
        self.prev_action = a.clone()
        self.action_history.append(magnitude)

        return float(r3)

    def get_smoothness_score(self) -> float:
        """
        Returns a smoothness score ∈ [0, 1] for logging.
        1.0 = perfectly smooth, 0.0 = very jerky
        """
        if len(self.action_history) < 2:
            return 1.0
        magnitudes = list(self.action_history)
        variance   = np.var(magnitudes)
        # Exponential decay: high variance → low score
        return float(np.exp(-variance * 10))
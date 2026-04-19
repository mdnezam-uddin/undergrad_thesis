# adaptrack/reward/confidence_reward.py
# r₂ = c_t - c_{t-1} — Confidence improvement reward
#
# WHY THIS EXISTS:
#   IoU requires ground truth — unavailable at test time.
#   The tracker's confidence score c_t ∈ [0,1] is a PROXY for
#   tracking quality that's always available.
#
#   r₂ rewards the agent for taking actions that INCREASE confidence.
#   This means: if UPDATE improved confidence → positive reward.
#                if RESET recovered from low confidence → positive reward.
#                if KEEP maintained high confidence → small positive reward.
#
# RANGE: [-1.0, +1.0]  (difference of two [0,1] values)
#
# IMPORTANT DESIGN NOTE:
#   We reward CHANGE in confidence, not absolute confidence.
#   This prevents the agent from learning to always pick high-confidence
#   frames (which would bias toward easy scenes).

import torch
from collections import deque


class ConfidenceReward:
    """
    r₂ — Confidence delta reward.

    FORMULA:
        r₂ = w_pos · max(0, c_t - c_{t-1})      ← reward improvement
           - w_neg · max(0, c_{t-1} - c_t)       ← penalize degradation

    ASYMMETRIC WEIGHTING:
        w_pos > w_neg: improvements are rewarded more than
        degradations are penalized. This encourages exploration
        of UPDATE/RESET actions even when risky.

    SMOOTHING:
        Uses EMA of confidence to reduce noise from single-frame
        confidence fluctuations.
    """

    def __init__(self,
                 w_pos:        float = 1.0,
                 w_neg:        float = 0.5,
                 ema_alpha:    float = 0.8,
                 window_size:  int   = 5):

        self.w_pos       = w_pos
        self.w_neg       = w_neg
        self.ema_alpha   = ema_alpha

        # EMA smoothed confidence
        self.ema_conf    = None
        self.prev_conf   = None

        # Rolling window for trend detection
        self.conf_window = deque(maxlen=window_size)

    def reset(self):
        """Call at start of each tracking sequence."""
        self.ema_conf  = None
        self.prev_conf = None
        self.conf_window.clear()

    def update(self, c_t: float) -> float:
        """
        Compute r₂ for current frame.

        Args:
            c_t : float ∈ [0,1] — current confidence score

        Returns:
            r2  : float — confidence improvement reward
        """
        # Initialize on first call
        if self.ema_conf is None:
            self.ema_conf  = c_t
            self.prev_conf = c_t
            self.conf_window.append(c_t)
            return 0.0

        # Update EMA
        self.ema_conf = (self.ema_alpha * self.ema_conf
                         + (1 - self.ema_alpha) * c_t)

        # Compute delta
        delta = self.ema_conf - self.prev_conf

        # Asymmetric reward
        if delta >= 0:
            r2 = self.w_pos * delta
        else:
            r2 = self.w_neg * delta     # w_neg < w_pos → smaller penalty

        # Update window and prev
        self.conf_window.append(c_t)
        self.prev_conf = self.ema_conf

        return float(r2)

    def get_trend(self) -> str:
        """
        Returns confidence trend for logging/diagnostics.
        'rising' | 'falling' | 'stable'
        """
        if len(self.conf_window) < 3:
            return 'stable'
        vals = list(self.conf_window)
        slope = (vals[-1] - vals[0]) / len(vals)
        if slope >  0.05: return 'rising'
        if slope < -0.05: return 'falling'
        return 'stable'
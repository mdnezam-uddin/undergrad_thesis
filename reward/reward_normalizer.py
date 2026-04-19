# adaptrack/reward/reward_normalizer.py
# Running mean/std normalizer for reward stability
#
# WHY NORMALIZE REWARDS:
#   Raw rewards from different terms have different scales:
#     r₁ (IoU)         ∈ [0, 1.5]
#     r₂ (confidence)  ∈ [-1, 1]
#     r₃ (smoothness)  ∈ [-2, 0]
#     r₄ (template)    ∈ [-0.5, 1]
#
#   Without normalization, the PPO value function must learn to
#   predict rewards of wildly different magnitudes across episodes.
#   Normalizing to zero-mean, unit-variance stabilizes critic training
#   and prevents any single reward term from dominating.
#
# METHOD: Welford's online algorithm
#   Computes running mean and variance in a single pass,
#   numerically stable, no need to store all past rewards.

import numpy as np
from collections import deque


class RunningMeanStd:
    """
    Welford's online algorithm for running mean and variance.

    UPDATE RULE:
        n    ← n + 1
        δ    ← x - mean
        mean ← mean + δ/n
        δ₂   ← x - mean
        M₂   ← M₂ + δ·δ₂
        var  ← M₂ / (n - 1)
    """

    def __init__(self, epsilon: float = 1e-4):
        self.mean    = 0.0
        self.var     = 1.0
        self.count   = epsilon   # Avoid division by zero at start
        self._M2     = 0.0

    def update(self, x: float):
        self.count += 1
        delta      = x - self.mean
        self.mean += delta / self.count
        delta2     = x - self.mean
        self._M2  += delta * delta2
        if self.count > 1:
            self.var = self._M2 / (self.count - 1)

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var + 1e-8))


class RewardNormalizer:
    """
    Per-term and composite reward normalizer.

    FEATURES:
        - Tracks running stats for each reward term independently
        - Clips normalized rewards to [-clip_range, +clip_range]
        - Provides detailed per-term breakdown for TensorBoard logging
        - Warm-up period: uses raw rewards for first N steps
          (before stats are meaningful)
    """

    def __init__(self,
                 clip_range:  float = 5.0,
                 warmup_steps: int  = 100):

        self.clip_range   = clip_range
        self.warmup_steps = warmup_steps
        self.step_count   = 0

        # Separate normalizer per reward term
        self.normalizers = {
            'r1': RunningMeanStd(),
            'r2': RunningMeanStd(),
            'r3': RunningMeanStd(),
            'r4': RunningMeanStd(),
            'total': RunningMeanStd()
        }

        # History for diagnostics
        self.history = {k: deque(maxlen=1000)
                        for k in self.normalizers}

    def normalize(self, key: str, value: float) -> float:
        """
        Normalize a single reward value using running stats.

        Args:
            key   : 'r1' | 'r2' | 'r3' | 'r4' | 'total'
            value : raw reward

        Returns:
            normalized reward ∈ [-clip_range, +clip_range]
        """
        norm = self.normalizers[key]
        norm.update(value)
        self.history[key].append(value)

        # During warm-up, return raw value (stats not yet reliable)
        if self.step_count < self.warmup_steps:
            return float(np.clip(value, -self.clip_range, self.clip_range))

        normalized = (value - norm.mean) / norm.std
        return float(np.clip(normalized, -self.clip_range, self.clip_range))

    def get_stats(self) -> dict:
        """Returns current running stats for all terms — for logging."""
        stats = {}
        for k, norm in self.normalizers.items():
            stats[f'{k}_mean'] = norm.mean
            stats[f'{k}_std'] = norm.std
        return stats
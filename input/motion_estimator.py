import torch


class BBoxMotionEstimator:
    """Tracks smoothed center displacement from normalized cx,cy,w,h boxes."""

    def __init__(self, smooth_alpha: float = 0.7):
        self.smooth_alpha = smooth_alpha
        self.reset()

    def reset(self):
        self.prev_bbox = None
        self.delta = torch.zeros(2, dtype=torch.float32)

    def update(self, bbox):
        curr = torch.as_tensor(bbox, dtype=torch.float32).detach().cpu()
        if self.prev_bbox is None:
            self.prev_bbox = curr
            self.delta.zero_()
            return

        # BBoxes are (cx, cy, w, h), so motion is center delta.
        raw_delta = curr[:2] - self.prev_bbox[:2]
        self.delta = self.smooth_alpha * self.delta + (1.0 - self.smooth_alpha) * raw_delta
        self.prev_bbox = curr

    def get_delta(self) -> torch.Tensor:
        return self.delta.clone()

    def get_motion_magnitude(self) -> float:
        return float(torch.norm(self.delta, p=2).item())


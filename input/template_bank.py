import torch
from enum import IntEnum
from typing import List


class TemplateAction(IntEnum):
    KEEP = 0
    UPDATE = 1
    RESET = 2


class TemplateBank:
    """Template memory used by TrackingEnv for KEEP/UPDATE/RESET control."""

    def __init__(self, max_templates: int = 5):
        self.max_templates = max_templates
        self.templates: List[torch.Tensor] = []
        self.template_age = 0
        self.update_count = 0
        self._anchor = None

    def initialize(self, template_patch):
        t = self._to_chw_uint8(template_patch)
        self._anchor = t.clone()
        self.templates = [t.clone()]
        self.template_age = 0
        self.update_count = 0

    def apply_action(self, action: TemplateAction, current_patch):
        self.template_age += 1

        if action == TemplateAction.KEEP:
            return

        if action == TemplateAction.UPDATE:
            t = self._to_chw_uint8(current_patch)
            if len(self.templates) < self.max_templates:
                self.templates.append(t)
            else:
                # Keep anchor in slot 0 and rotate dynamic slots.
                self.templates = [self.templates[0]] + self.templates[2:] + [t]
            self.template_age = 0
            self.update_count += 1
            return

        if action == TemplateAction.RESET:
            if self._anchor is not None:
                self.templates = [self._anchor.clone()]
            self.template_age = 0
            return

        raise ValueError(f"Unknown template action: {action}")

    def get_weighted_template(self) -> torch.Tensor:
        if not self.templates:
            raise RuntimeError("TemplateBank is empty. Call initialize() first.")
        stacked = torch.stack(self.templates, dim=0).float()
        return stacked.mean(dim=0).clamp(0.0, 255.0).to(torch.uint8)

    def get_state_feature(self) -> torch.Tensor:
        # Age feature in [0, 1], capped at 200 frames.
        norm_age = min(self.template_age / 200.0, 1.0)
        return torch.tensor([norm_age], dtype=torch.float32)

    @staticmethod
    def _to_chw_uint8(patch) -> torch.Tensor:
        t = torch.as_tensor(patch)
        if t.dim() != 3:
            raise ValueError("Expected image patch with shape [H,W,3] or [3,H,W]")
        if t.shape[0] == 3:
            chw = t
        else:
            chw = t.permute(2, 0, 1)
        if chw.dtype != torch.uint8:
            chw = chw.clamp(0.0, 255.0).to(torch.uint8)
        return chw.contiguous()

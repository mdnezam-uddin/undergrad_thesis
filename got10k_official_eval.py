#!/usr/bin/env python
# got10k_official_eval.py  — place at AdapTrack-RL repo root
# ============================================================
# Runs AdapTrack-RL through the OFFICIAL GOT-10k evaluation
# protocol and reports AO (%), SR_0.5 (%), SR_0.75 (%).
#
# Val  split → local metrics printed to terminal
# Test split → per-sequence txt files ready for server upload
#
# Usage (val):
#   python got10k_official_eval.py \
#     --config configs/got10k_best_output_vfinal.yaml \
#     --ckpt   checkpoints/stable/official_eval/adaptrack_rl_got10k_best_output_vfinal/best.pth \
#     --data   /stu_data2/Aziz/AdapTrack-RL/data/got10k \
#     --split  val
#
# Usage (test — for server submission):
#   python got10k_official_eval.py \
#     --config configs/got10k_best_output_vfinal.yaml \
#     --ckpt   checkpoints/stable/official_eval/adaptrack_rl_got10k_best_output_vfinal/best.pth \
#     --data   /stu_data2/Aziz/AdapTrack-RL/data/got10k \
#     --split  test

import argparse
import sys
import yaml
import torch
import numpy as np
from pathlib import Path
from PIL import Image as PILImage

# ── AdapTrack-RL repo root on path ────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ── OSTrack lib/ on path (must come BEFORE any training.env import) ───────
OSTRACK_ROOT = REPO_ROOT / "backbone" / "OSTrack"
if str(OSTRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(OSTRACK_ROOT))

# ── got10k official toolkit ───────────────────────────────────────────────
from got10k.experiments import ExperimentGOT10k
from got10k.trackers    import Tracker as GOT10kBaseTracker

# ── AdapTrack-RL imports ──────────────────────────────────────────────────
from training.env  import TrackingEnv, EnvConfig
from rl.policy     import AdapTrackPolicy
from rl.ppo        import PPOConfig
from reward.reward import RewardWeights


# ══════════════════════════════════════════════════════════════════════════
# Utility: PIL Image → numpy RGB array
# ══════════════════════════════════════════════════════════════════════════
def to_numpy(image) -> np.ndarray:
    """
    Accept either a PIL Image or a numpy array and always return
    a uint8 H×W×3 numpy array in RGB order.
    got10k v0.1.3 passes PIL Images; our env expects numpy arrays.
    """
    if isinstance(image, np.ndarray):
        return image
    # PIL Image → numpy
    img = image.convert("RGB")
    return np.array(img, dtype=np.uint8)


# ══════════════════════════════════════════════════════════════════════════
# GOT-10k Tracker Wrapper
# ══════════════════════════════════════════════════════════════════════════
class AdapTrackGOT10kTracker(GOT10kBaseTracker):
    """
    Adapts AdapTrack-RL to the got10k toolkit Tracker interface.

    The toolkit calls:
        tracker.init(image, box)   — frame 0, GT box [x,y,w,h] pixels
        tracker.update(image)      — frames 1…N  → returns [x,y,w,h] pixels

    Protocol notes (GOT-10k one-shot rule):
        • init() is called ONCE with the ground-truth box.
        • update() must return a prediction for every subsequent frame.
        • No peeking at future GT — reward computation is disabled here.
    """

    name = "AdapTrack-RL"

    def __init__(self, cfg: dict, policy: AdapTrackPolicy, device: str = "cuda"):
        super().__init__(name=self.name, is_deterministic=True)

        self.policy = policy
        self.device = device

        # ── Build env (fail_threshold=0 — never terminate early in eval) ──
        cfg_e = cfg["env"]
        env_config = EnvConfig(
            search_size    = cfg_e["search_size"],
            template_size  = cfg_e["template_size"],
            context_ratio  = cfg_e["context_ratio"],
            max_steps      = cfg_e["max_steps"],
            fail_threshold = 0.0,   # never terminate early during eval
            device         = device,
        )
        cfg_r = cfg["reward"]
        reward_weights = RewardWeights(
            alpha = cfg_r["alpha"],
            beta  = cfg_r["beta"],
            gamma = cfg_r["gamma"],
            delta = cfg_r["delta"],
        )

        # Infer OSTrack param name from checkpoint path
        ckpt_path  = cfg["model"]["ostrack_ckpt"].lower()
        param_name = (
            "vitb_256_mae_ce_32x4_got10k_ep100"
            if "vitb_256" in ckpt_path
            else "vitb_384_mae_ce_32x4_got10k_ep100"
        )

        self.env = TrackingEnv(
            ostrack_model      = None,
            ostrack_param_name = param_name,
            config             = env_config,
            reward_weights     = reward_weights,
            reward_normalize   = cfg_r.get("normalize", True),
        )

        # ── Per-sequence state ────────────────────────────────────────────
        self._H            = None
        self._W            = None
        self._s_t          = None
        self._done         = False
        self._init_bbox    = None   # normalized cx,cy,w,h of frame-0 GT
        self._last_xywh    = None   # last pixel prediction (fallback)
        self._first_update = True
        self._frame0       = None   # numpy array of frame 0

    # ── Coordinate helpers ────────────────────────────────────────────────
    def _px_xywh_to_norm_cxcywh(self, x, y, w, h) -> torch.Tensor:
        return torch.tensor([
            (x + w / 2) / self._W,
            (y + h / 2) / self._H,
            w / self._W,
            h / self._H,
        ], dtype=torch.float32)

    def _norm_cxcywh_to_px_xywh(self, t: torch.Tensor):
        cx, cy, bw, bh = t.tolist()
        return [
            (cx - bw / 2) * self._W,
            (cy - bh / 2) * self._H,
            bw * self._W,
            bh * self._H,
        ]

    # ── GOT-10k interface ─────────────────────────────────────────────────
    def init(self, image, box):
        """
        Called once per sequence with the first-frame GT box.
        image : PIL Image OR numpy H×W×3 RGB array (got10k v0.1.3 → PIL)
        box   : [x, y, w, h] in pixel coordinates
        """
        # ← FIX: convert PIL → numpy before accessing .shape
        image = to_numpy(image)

        self._H, self._W   = image.shape[:2]
        x, y, w, h         = [float(v) for v in box]
        self._init_bbox    = self._px_xywh_to_norm_cxcywh(x, y, w, h)
        self._last_xywh    = [x, y, w, h]
        self._s_t          = None
        self._done         = False
        self._first_update = True
        self._frame0       = image   # store numpy array for env.reset()

    def update(self, image):
        """
        Called for every frame after init.
        image : PIL Image OR numpy H×W×3 RGB array
        Returns predicted box as [x, y, w, h] in pixel coordinates.
        """
        # ← FIX: convert PIL → numpy before passing to env
        image = to_numpy(image)

        # ── Tracker lost — repeat last known box ─────────────────────────
        if self._done:
            return self._last_xywh

        # ── First update: env.reset() requires ≥ 2 frames ────────────────
        if self._first_update:
            self._first_update = False
            frames    = [self._frame0, image]
            gt_bboxes = [self._init_bbox.clone(), self._init_bbox.clone()]
            self._s_t = self.env.reset(frames, gt_bboxes)
            # env consumed frame 1 during reset; return init box as
            # prediction for frame 1 (no step needed yet)
            self._last_xywh = [
                float(self._init_bbox[0] - self._init_bbox[2] / 2) * self._W,
                float(self._init_bbox[1] - self._init_bbox[3] / 2) * self._H,
                float(self._init_bbox[2]) * self._W,
                float(self._init_bbox[3]) * self._H,
            ]
            return self._last_xywh

        # ── Subsequent frames: inject into env and step ───────────────────
        # Append new frame so env.step() → tracker.track(frame_ref) works
        self.env.frames.append(image)
        # Dummy GT — only used for reward (discarded during eval)
        self.env.gt_bboxes.append(self._init_bbox.clone())

        # ── Policy inference ──────────────────────────────────────────────
        with torch.no_grad():
            bbox_act, tmpl_act, _ = self.policy.act(self._s_t)

        tmpl_id = int(tmpl_act.item()) if hasattr(tmpl_act, "item") else int(tmpl_act)

        self._s_t, _, self._done, info = self.env.step(
            bbox_action     = bbox_act,
            template_action = tmpl_id,
        )

        self._last_xywh = self._norm_cxcywh_to_px_xywh(info.pred_bbox)
        return self._last_xywh


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════
def load_config(path: str) -> dict:
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def build_policy(cfg: dict, ckpt_path: str, device: str) -> AdapTrackPolicy:
    cfg_m   = cfg["model"]
    cfg_ppo = cfg["ppo"]
    cfg_r   = cfg.get("rollout", {})

    ppo_config = PPOConfig(
        clip_eps      = cfg_ppo["clip_eps"],
        vf_coef       = cfg_ppo["vf_coef"],
        entropy_coef  = cfg_ppo["entropy_coef"],
        lr_actor      = cfg_ppo["lr_actor"],
        lr_critic     = cfg_ppo["lr_critic"],
        max_grad_norm = cfg_ppo["max_grad_norm"],
        n_epochs      = cfg_ppo["n_epochs"],
        batch_size    = cfg_ppo["batch_size"],
        gamma         = cfg_ppo["gamma"],
        gae_lambda    = cfg_ppo["gae_lambda"],
    )
    policy = AdapTrackPolicy(
        state_dim        = cfg_m["state_dim"],
        max_delta        = cfg_m["max_delta"],
        temperature      = cfg_m["temperature"],
        config           = ppo_config,
        rollout_capacity = cfg_r.get("capacity", 2048),
        device           = device,
    )

    ckpt_abs = Path(ckpt_path)
    if not ckpt_abs.is_absolute():
        ckpt_abs = REPO_ROOT / ckpt_abs
    assert ckpt_abs.exists(), f"Checkpoint not found: {ckpt_abs}"

    policy.load(str(ckpt_abs))
    policy.actor.eval()
    policy.critic.eval()
    print(f"[Eval] ✓ Policy loaded from {ckpt_abs}")
    return policy


def print_results(tracker_name: str, performance: dict):
    p = performance.get(tracker_name, {})
    # got10k toolkit may return keys as 'ao'/'sr_0.5'/'sr_0.75'
    # or uppercase 'AO'/'SR50'/'SR75' depending on version — handle both
    ao   = p.get("ao",      p.get("AO",    0))
    sr50 = p.get("sr_0.5",  p.get("SR50",  p.get("sr50",  0)))
    sr75 = p.get("sr_0.75", p.get("SR75",  p.get("sr75",  0)))
    print("\n" + "=" * 55)
    print(f"  AdapTrack-RL — Official GOT-10k Val Results")
    print("=" * 55)
    print(f"  AO       : {ao   * 100:.2f} %")
    print(f"  SR_0.5   : {sr50 * 100:.2f} %")
    print(f"  SR_0.75  : {sr75 * 100:.2f} %")
    print("=" * 55)


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Official GOT-10k evaluation for AdapTrack-RL"
    )
    parser.add_argument(
        "--config",
        default="configs/got10k_best_output_vfinal.yaml",
        help="Path to YAML config (absolute or relative to repo root)",
    )
    parser.add_argument(
        "--ckpt",
        default=(
            "checkpoints/stable/official_eval/"
            "adaptrack_rl_got10k_best_output_vfinal/best.pth"
        ),
        help="Path to best.pth checkpoint (absolute or relative to repo root)",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Root of GOT-10k dataset — must contain val/ and/or test/ subdirs",
    )
    parser.add_argument(
        "--split",
        default="val",
        choices=["val", "test"],
        help="'val' → local AO/SR  |  'test' → generate submission zip",
    )
    parser.add_argument(
        "--result_dir",
        default="results/got10k_official",
        help="Directory to save per-sequence result .txt files",
    )
    parser.add_argument(
        "--report_dir",
        default="reports/got10k_official",
        help="Directory to save the final performance report",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="'cuda' or 'cpu'",
    )
    args = parser.parse_args()

    # ── Resolve result/report dirs relative to repo root ─────────────────
    result_dir = Path(args.result_dir)
    report_dir = Path(args.report_dir)
    if not result_dir.is_absolute():
        result_dir = REPO_ROOT / result_dir
    if not report_dir.is_absolute():
        report_dir = REPO_ROOT / report_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # ── Load config + build policy ────────────────────────────────────────
    cfg    = load_config(args.config)
    policy = build_policy(cfg, args.ckpt, args.device)

    # ── Build tracker wrapper ─────────────────────────────────────────────
    tracker = AdapTrackGOT10kTracker(cfg, policy, device=args.device)

    # ── Run official experiment ───────────────────────────────────────────
    experiment = ExperimentGOT10k(
        root_dir   = args.data,
        subset     = args.split,
        result_dir = str(result_dir),
        report_dir = str(report_dir),
    )

    print(f"\n[Eval] Running official GOT-10k '{args.split}' evaluation...")
    print(f"[Eval] Dataset  : {args.data}")
    print(f"[Eval] Results  → {result_dir}")
    if args.split == "val":
        print(f"[Eval] Report   → {report_dir}")

    experiment.run(tracker, visualize=False)

    # ── Report (val only — test GT is withheld by the server) ────────────
    if args.split == "val":
        print("\n[Eval] Computing AO / SR metrics...")
        performance = experiment.report([tracker.name])
        print_results(tracker.name, performance)
        print(f"\n[Eval] Full JSON report saved to: {report_dir}")
    else:
        print("\n[Eval] ✓ Test results saved.")
        print(f"[Eval] Now zip and submit:")
        print(f"\n  cd {result_dir}")
        print(f"  zip -r AdapTrack-RL.zip AdapTrack-RL/")
        print(f"\n  Upload AdapTrack-RL.zip to:")
        print(f"  http://got-10k.aitestunion.com/submit_instructions\n")


if __name__ == "__main__":
    main()
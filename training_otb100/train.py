"""
AdapTrack-RL — OTB100 Trainer
================================
Mirrors training_trackingnet/train.py exactly.
Only differences:
  - Uses OTB100Dataset   instead of TrackingNetDataset
  - Uses OTB100Env       instead of TrackingNetEnv
  - Uses OTB100Evaluator instead of TrackingNetEvaluator

All RL components (policy, PPO, rollout buffer) are IDENTICAL.

Usage:
  # Fine-tune from TrackingNet v10 best checkpoint:
  python training_otb100/train.py \\
      --config configs/otb100/otb100_v1.yaml \\
      --resume checkpoints/trackingnet/adaptrack_rl_trackingnet_v10/best.pth

  # Resume from a previous OTB100 checkpoint:
  python training_otb100/train.py \\
      --config configs/otb100/otb100_v1.yaml \\
      --resume checkpoints/otb100/adaptrack_rl_otb100_v1/best.pth
"""

import os
import sys
import time
import random
import yaml
import numpy as np
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rl.policy                        import AdapTrackPolicy
from rl.ppo                           import PPOConfig
from reward.reward                    import RewardWeights
from training_otb100.env              import OTB100Env, EnvConfig
from training_otb100.dataset          import OTB100Dataset
from training_otb100.evaluate         import OTB100Evaluator


# ── Config loader ─────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = Path(PROJECT_ROOT) / cfg_path
    with open(cfg_path, 'r') as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Main Trainer ──────────────────────────────────────────────────────

class AdapTrackTrainerOTB:
    """
    AdapTrack-RL Trainer for OTB100.
    Identical structure to AdapTrackTrainerTN in training_trackingnet/train.py.
    """

    def __init__(self, config_path: str):
        self.cfg    = load_config(config_path)
        self.device = self.cfg['env']['device']

        set_seed(self.cfg['training']['seed'])

        print("[Trainer-OTB] Building components...")
        self._build_models()
        self._build_policy()
        self._build_env()
        self._link_feat_proj_to_optimizer()
        self._build_datasets()

        # ── Logging ───────────────────────────────────────────
        log_dir  = self.cfg['logging']['log_dir']
        ckpt_dir = self.cfg['logging']['ckpt_dir']
        os.makedirs(log_dir,  exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)

        # ── Evaluator ─────────────────────────────────────────
        self.evaluator = OTB100Evaluator(
            env    = self.env,
            policy = self.policy,
            device = self.device,
        )

        # ── Training state ────────────────────────────────────
        self.global_step   = 0
        self.episode_count = 0
        self.best_auc      = 0.0
        self.stop_training = False

        cfg_t = self.cfg.get('training', {})
        self.eval_n_sequences = int(cfg_t.get('eval_n_sequences', 100))

        # ── Early stopping ────────────────────────────────────
        self.auc_history  = []
        self.es_enabled   = bool(cfg_t.get('early_stop_enabled', False))
        self.es_window    = int(cfg_t.get('early_stop_ma_window', 5))
        self.es_patience  = int(cfg_t.get('early_stop_patience', 20))
        self.es_min_steps = int(cfg_t.get('early_stop_min_steps', 40000))
        self.es_min_delta = float(cfg_t.get('early_stop_min_delta', 0.0002))
        self.es_best_ma   = float('-inf')
        self.es_bad_evals = 0

        print("[Trainer-OTB] Ready.")

    # ── Component builders ─────────────────────────────────────────

    def _build_models(self):
        cfg = self.cfg['model']
        self.ostrack            = self._load_ostrack(cfg['ostrack_ckpt'])
        self.ostrack_param_name = self._infer_param_name(cfg['ostrack_ckpt'])

    def _infer_param_name(self, ckpt_path: str) -> str:
        if 'vitb_256' in str(ckpt_path).lower():
            return 'vitb_256_mae_ce_32x4_got10k_ep100'
        return 'vitb_384_mae_ce_32x4_got10k_ep100'

    def _load_ostrack(self, ckpt_path: str):
        """Load OSTrack backbone — identical to training_trackingnet/train.py."""
        try:
            repo_root    = Path(PROJECT_ROOT)
            ostrack_root = repo_root / 'backbone' / 'OSTrack'

            ckpt_file = Path(ckpt_path)
            if not ckpt_file.is_absolute():
                ckpt_file = repo_root / ckpt_file

            ckpt_name = ckpt_file.as_posix().lower()
            if 'vitb_384' in ckpt_name:
                cfg_name = 'vitb_384_mae_ce_32x4_got10k_ep100.yaml'
            elif 'vitb_256' in ckpt_name:
                cfg_name = 'vitb_256_mae_ce_32x4_got10k_ep100.yaml'
            else:
                cfg_name = 'vitb_384_mae_ce_32x4_got10k_ep100.yaml'

            cfg_file = (
                ostrack_root / 'experiments' / 'ostrack' / cfg_name
            )

            if str(ostrack_root) not in sys.path:
                sys.path.insert(0, str(ostrack_root))

            from lib.models.ostrack import build_ostrack
            from lib.config.ostrack.config import cfg as ostrack_cfg
            from lib.config.ostrack.config import update_config_from_file

            update_config_from_file(str(cfg_file), ostrack_cfg)
            ostrack_cfg.MODEL.PRETRAIN_FILE = ''
            model = build_ostrack(ostrack_cfg)
            ckpt  = torch.load(str(ckpt_file), map_location='cpu')
            model.load_state_dict(ckpt['net'], strict=True)
            model.eval()
            print(f"[Trainer-OTB] OSTrack loaded: {ckpt_file.name}")
            return model

        except Exception as e:
            print(f"[Trainer-OTB] WARNING: OSTrack load failed ({e})")
            return None

    def _build_policy(self):
        cfg_m   = self.cfg['model']
        cfg_ppo = self.cfg['ppo']
        cfg_r   = self.cfg.get('rollout', {})

        ppo_config = PPOConfig(
            clip_eps      = cfg_ppo['clip_eps'],
            vf_coef       = cfg_ppo['vf_coef'],
            entropy_coef  = cfg_ppo['entropy_coef'],
            lr_actor      = cfg_ppo['lr_actor'],
            lr_critic     = cfg_ppo['lr_critic'],
            max_grad_norm = cfg_ppo['max_grad_norm'],
            n_epochs      = cfg_ppo['n_epochs'],
            batch_size    = cfg_ppo['batch_size'],
            gamma         = cfg_ppo['gamma'],
            gae_lambda    = cfg_ppo['gae_lambda'],
        )

        self.policy = AdapTrackPolicy(
            state_dim        = cfg_m['state_dim'],
            max_delta        = cfg_m['max_delta'],
            temperature      = cfg_m['temperature'],
            config           = ppo_config,
            rollout_capacity = cfg_r.get('capacity', 16384),
            device           = self.device,
        )

    def _build_env(self):
        cfg_e = self.cfg['env']
        cfg_r = self.cfg['reward']

        env_config = EnvConfig(
            search_size    = cfg_e['search_size'],
            template_size  = cfg_e['template_size'],
            context_ratio  = cfg_e['context_ratio'],
            max_steps      = cfg_e['max_steps'],
            fail_threshold = cfg_e['fail_threshold'],
            device         = cfg_e['device'],
        )

        reward_weights = RewardWeights(
            alpha = cfg_r['alpha'],
            beta  = cfg_r['beta'],
            gamma = cfg_r['gamma'],
            delta = cfg_r['delta'],
        )

        self.env = OTB100Env(
            ostrack_model      = self.ostrack,
            ostrack_param_name = self.ostrack_param_name,
            config             = env_config,
            reward_weights     = reward_weights,
            reward_normalize   = cfg_r.get('normalize', True),
        )

    def _build_datasets(self):
        # OTB100 uses the same sequences for train and val
        # (standard OPE protocol — no separate train/val split)
        train_ds_cfg = self.cfg['dataset']['train'][0]
        self.train_dataset = OTB100Dataset(
            root          = train_ds_cfg['path'],
            split         = 'train',
            max_sequences = train_ds_cfg.get('max_sequences', None),
        )

        val_ds_cfg = self.cfg['dataset']['val'][0]
        self.val_dataset = OTB100Dataset(
            root          = val_ds_cfg['path'],
            split         = 'val',
            max_sequences = val_ds_cfg.get('max_sequences', 100),
        )

        print(f"[Trainer-OTB] Train seqs : {len(self.train_dataset)}")
        print(f"[Trainer-OTB] Val   seqs : {len(self.val_dataset)}")

    def _link_feat_proj_to_optimizer(self):
        """Register feat_proj with actor optimizer — same as TrackingNet trainer."""
        feat_proj = getattr(self.env.tracker, 'feat_proj', None)
        if feat_proj is None:
            print("[Trainer-OTB] WARNING: feat_proj not found")
            return
        self.policy.ppo.actor_opt.add_param_group({
            'params': list(feat_proj.parameters()),
            'lr':     self.cfg['ppo']['lr_actor'] * 0.1,
        })
        print(f"[Trainer-OTB] feat_proj registered "
              f"(lr={self.cfg['ppo']['lr_actor'] * 0.1:.2e})")

    # ── Main training loop ─────────────────────────────────────────

    def train(self):
        cfg     = self.cfg['training']
        total   = cfg['total_steps']
        t_start = time.time()

        print(f"\n{'='*60}")
        print(f"  AdapTrack-RL  ——  OTB100 Training")
        print(f"  Total steps  : {total:,}")
        print(f"  Device       : {self.device}")
        print(f"  Train seqs   : {len(self.train_dataset)}")
        print(f"  Val   seqs   : {len(self.val_dataset)}")
        print(f"{'='*60}\n")

        s_t = self._start_new_episode()

        while self.global_step < total:

            # ── Act ─────────────────────────────────────────
            bbox_act, tmpl_act, log_prob = self.policy.act(s_t)

            # ── Step ────────────────────────────────────────
            s_next, reward, done, info = self.env.step(
                bbox_action     = bbox_act,
                template_action = tmpl_act.item(),
            )

            # ── Store transition ─────────────────────────────
            self.policy.store_transition(
                s_t             = s_t,
                bbox_action     = bbox_act,
                template_action = tmpl_act,
                log_prob        = log_prob,
                reward          = reward,
                done            = done,
            )

            # ── PPO update ───────────────────────────────────
            if self.policy.buffer.is_full():
                ppo_stats = self.policy.update(s_next)
                self._log_ppo(ppo_stats)

            # ── Advance ──────────────────────────────────────
            self.global_step += 1
            s_t = s_next

            # ── Episode end ───────────────────────────────────
            if done:
                ep_return = self.env.episode_return()
                self._log_episode(ep_return, info)
                self.episode_count += 1
                s_t = self._start_new_episode()

            # ── Periodic logging ──────────────────────────────
            if self.global_step % cfg['log_every'] == 0:
                self._log_step(t_start)

            # ── Periodic evaluation ───────────────────────────
            if self.global_step % cfg['eval_every'] == 0:
                self._run_evaluation()
                if self.stop_training:
                    break

            # ── Periodic checkpoint ───────────────────────────
            if self.global_step % cfg['save_every'] == 0:
                self._save_checkpoint()

        print("\n[Trainer-OTB] Training complete!")
        self._save_checkpoint(final=True)

    def _start_new_episode(self) -> torch.Tensor:
        seq = self.train_dataset.sample()
        return self.env.reset(seq['frames'], seq['gt_bboxes'])

    # ── Logging ────────────────────────────────────────────────────

    def _log_ppo(self, stats: Dict[str, float]):
        for k, v in stats.items():
            self.writer.add_scalar(f'PPO/{k}', v, self.global_step)

    def _log_episode(self, ep_return: float, info):
        self.writer.add_scalar(
            'Episode/return',     ep_return,       self.episode_count)
        self.writer.add_scalar(
            'Episode/final_iou',  info.iou,        self.episode_count)
        self.writer.add_scalar(
            'Episode/final_conf', info.confidence, self.episode_count)

    def _log_step(self, t_start: float):
        elapsed = time.time() - t_start
        sps     = self.global_step / max(elapsed, 1e-6)
        print(f"[Step {self.global_step:>8,}] "
              f"Episodes: {self.episode_count:>5,} | "
              f"Steps/sec: {sps:>6.1f}")
        self.writer.add_scalar(
            'Train/steps_per_sec', sps, self.global_step
        )

    # ── Evaluation + checkpointing ─────────────────────────────────

    def _run_evaluation(self):
        print(f"\n[Eval] Step {self.global_step:,} ──────────────────────")
        metrics = self.evaluator.evaluate(
            self.val_dataset,
            n_sequences=self.eval_n_sequences,
        )
        for k, v in metrics.items():
            self.writer.add_scalar(f'Eval/{k}', v, self.global_step)

        print(f"[Eval] AUC={metrics.get('auc', 0):.4f} | "
              f"Prec={metrics.get('precision', 0):.4f} | "
              f"mIoU={metrics.get('mean_iou', 0):.4f}")

        # ── Save best checkpoint ───────────────────────────────
        if metrics.get('auc', 0) > self.best_auc:
            self.best_auc = metrics['auc']
            self._save_checkpoint(tag='best')
            print(f"[Eval] ★ New best AUC: {self.best_auc:.4f}")

        # ── Early stopping logic ───────────────────────────────
        auc = float(metrics.get('auc', 0.0))
        self.auc_history.append(auc)

        if len(self.auc_history) >= self.es_window:
            ma = float(np.mean(self.auc_history[-self.es_window:]))
            self.writer.add_scalar('Eval/auc_ma', ma, self.global_step)
            print(f"[Eval] AUC_MA{self.es_window}={ma:.4f}")

            if self.es_enabled and self.global_step >= self.es_min_steps:
                if ma > (self.es_best_ma + self.es_min_delta):
                    # Improvement found — reset counter
                    self.es_best_ma   = ma
                    self.es_bad_evals = 0
                    print(f"[Eval] EarlyStop: improved → "
                          f"best_MA={self.es_best_ma:.4f}, counter reset")
                else:
                    # No improvement
                    self.es_bad_evals += 1
                    print(f"[Eval] EarlyStop: "
                          f"{self.es_bad_evals}/{self.es_patience} "
                          f"(best_MA={self.es_best_ma:.4f})")
                    if self.es_bad_evals >= self.es_patience:
                        print(
                            f"\n[Trainer-OTB] ══ Early stopping triggered "
                            f"at step {self.global_step:,} ══"
                        )
                        print(
                            f"[Trainer-OTB] No improvement for "
                            f"{self.es_patience} consecutive evals."
                        )
                        self._save_checkpoint(tag='early_stop')
                        self.stop_training = True

    def _save_checkpoint(self, tag: str = '', final: bool = False):
        ckpt_dir = Path(self.cfg['logging']['ckpt_dir'])

        if final:
            name = 'final.pth'
        elif tag:
            name = f'{tag}.pth'
        else:
            name = f'step_{self.global_step:08d}.pth'

        path = ckpt_dir / name
        self.policy.save(str(path))

        # Save feat_proj state alongside policy — same as TrackingNet trainer
        feat_proj = getattr(self.env.tracker, 'feat_proj', None)
        if feat_proj is not None:
            torch.save(
                {
                    'feat_proj': feat_proj.state_dict(),
                    'step':      self.global_step,
                    'episode':   self.episode_count,
                    'best_auc':  self.best_auc,
                },
                str(ckpt_dir / f'perception_{name}'),
            )

        print(f"[Trainer-OTB] Saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='AdapTrack-RL OTB100 Trainer'
    )
    parser.add_argument(
        '--config', type=str,
        default='configs/otb100/otb100_v1.yaml',
        help='Path to YAML config file',
    )
    parser.add_argument(
        '--resume', type=str, default='',
        help=(
            'Path to checkpoint to resume from. '
            'Use TrackingNet v10 best.pth for fine-tuning, '
            'or a previous OTB100 checkpoint to continue training.'
        ),
    )
    args = parser.parse_args()

    trainer = AdapTrackTrainerOTB(args.config)

    # ── Resume / fine-tune ─────────────────────────────────────────
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = Path(PROJECT_ROOT) / resume_path
        if resume_path.exists():
            trainer.policy.load(str(resume_path))
            print(f"[Trainer-OTB] Resumed from: {resume_path}")

            # Also try to load matching perception checkpoint
            perception_path = resume_path.parent / f'perception_{resume_path.name}'
            if perception_path.exists():
                ckpt = torch.load(str(perception_path), map_location='cpu')
                feat_proj = getattr(trainer.env.tracker, 'feat_proj', None)
                if feat_proj is not None and 'feat_proj' in ckpt:
                    feat_proj.load_state_dict(ckpt['feat_proj'])
                    print(f"[Trainer-OTB] feat_proj loaded from: "
                          f"{perception_path.name}")
        else:
            print(f"[Trainer-OTB] WARNING: Resume path not found: "
                  f"{resume_path}")

    trainer.train()


if __name__ == '__main__':
    main()

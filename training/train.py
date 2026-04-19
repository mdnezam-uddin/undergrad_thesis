# # adaptrack/training/train.py
# # Main Training Script for AdapTrack-RL
# #
# # TRAINING LOOP OVERVIEW:
# #
# #   for each global step:
# #       1. Sample a video sequence from dataset
# #       2. Reset environment → s_0
# #       3. Rollout: collect T steps of (s,a,r,done)
# #           a. policy.act(s_t)          → (a¹, a², log_prob)
# #           b. env.step(a¹, a²)         → (s_{t+1}, r_t, done, info)
# #           c. policy.store_transition()
# #       4. When buffer full → PPO update
# #       5. Log metrics to TensorBoard / W&B
# #       6. Evaluate on val set every eval_every steps
# #       7. Save checkpoint every save_every steps

# import os
# import sys
# import time
# import random
# import yaml
# import numpy as np
# import torch
# from pathlib import Path
# from torch.utils.tensorboard import SummaryWriter
# from typing import Dict, List, Optional

# from rl.policy                    import AdapTrackPolicy
# from rl.ppo                       import PPOConfig
# from reward.reward                import RewardWeights
# from training.env                 import TrackingEnv, EnvConfig
# from training.evaluate            import Evaluator


# # ── Utility: Load Config ───────────────────────────────────────────────────
# def load_config(path: str) -> dict:
#     cfg_path = Path(path)
#     if not cfg_path.is_absolute():
#         repo_root = Path(__file__).resolve().parents[1]
#         cfg_path = repo_root / cfg_path
#     with open(cfg_path, 'r') as f:
#         return yaml.safe_load(f)


# def set_seed(seed: int):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)


# # ── Dataset Loader ─────────────────────────────────────────────────────────
# class TrackingDataset:
#     """
#     Loads video sequences from GOT-10k / LaSOT / TrackingNet.

#     Each sequence is a dict:
#         {
#                     'frames'   : List[str],          # frame paths (loaded lazily)
#           'gt_bboxes': List[torch.Tensor], # (cx,cy,w,h) normalized
#           'name'     : str                 # sequence name
#         }
#     """

#     def __init__(self, dataset_configs: List[dict]):
#         self.repo_root = Path(__file__).resolve().parents[1]
#         self.sequences = []
#         for ds_cfg in dataset_configs:
#             seqs = self._load_dataset(
#                 ds_cfg['path'],
#                 ds_cfg['name'],
#                 ds_cfg.get('max_sequences', None),
#             )
#             self.sequences.extend(seqs)
#         print(f"[Dataset] Loaded {len(self.sequences)} sequences total")

#     def _load_dataset(self, root: str, name: str, max_sequences: Optional[int] = None) -> list:
#         """Load sequence list from dataset root directory."""
#         sequences = []
#         root_path = Path(root)
#         if not root_path.is_absolute():
#             root_path = self.repo_root / root_path

#         if not root_path.exists():
#             print(f"[Dataset] WARNING: {root} not found — skipping")
#             return sequences

#         def has_gt(p: Path) -> bool:
#             return (p / 'groundtruth.txt').exists() or (p / 'groundtruth_rect.txt').exists()

#         # Support both flat sequence folders and split-style layouts
#         # such as GOT-10k: root/{train,val,test}/GOT-10k_*/.
#         seq_dirs = []
#         for child in sorted(root_path.iterdir()):
#             if not child.is_dir():
#                 continue
#             if has_gt(child):
#                 seq_dirs.append(child)
#                 continue

#             # One additional level for common split folders.
#             for sub in sorted(child.iterdir()):
#                 if sub.is_dir() and has_gt(sub):
#                     seq_dirs.append(sub)

#         if max_sequences is not None:
#             seq_dirs = seq_dirs[:int(max_sequences)]

#         for seq_dir in seq_dirs:
#             try:
#                 seq = self._load_sequence(seq_dir, name)
#                 if seq and len(seq['frames']) > 10:
#                     sequences.append(seq)
#             except Exception as e:
#                 print(f"[Dataset] Failed to load {seq_dir.name}: {e}")

#         print(f"[Dataset] {name}: {len(sequences)} sequences")
#         return sequences

#     def _load_sequence(self, seq_dir: Path, dataset_name: str) -> dict:
#         """Load a single sequence: frames + ground truth bboxes."""
#         import cv2

#         # Load ground truth file (GOT-10k format: x,y,w,h per line)
#         gt_file = seq_dir / 'groundtruth.txt'
#         if not gt_file.exists():
#             gt_file = seq_dir / 'groundtruth_rect.txt'
#         if not gt_file.exists():
#             return None

#         # OTB-style files can use commas, tabs, or spaces and may contain
#         # occasional malformed rows; parse defensively and keep valid boxes.
#         gt_rows = []
#         with open(gt_file, 'r') as f:
#             for line in f:
#                 line = line.strip()
#                 if not line:
#                     continue
#                 tokens = line.replace('\t', ',').replace(' ', ',').split(',')
#                 nums = []
#                 for tok in tokens:
#                     tok = tok.strip()
#                     if not tok:
#                         continue
#                     try:
#                         nums.append(float(tok))
#                     except ValueError:
#                         continue
#                 if len(nums) >= 4:
#                     gt_rows.append(nums[:4])

#         if not gt_rows:
#             return None
#         gt_raw = np.asarray(gt_rows, dtype=np.float32)

#         # Load frame paths
#         frame_dir = seq_dir / 'img'
#         if not frame_dir.exists():
#             frame_dir = seq_dir
#         frame_paths = sorted(frame_dir.glob('*.jpg')) + \
#                       sorted(frame_dir.glob('*.png'))

#         if len(frame_paths) != len(gt_raw):
#             min_len = min(len(frame_paths), len(gt_raw))
#             frame_paths = frame_paths[:min_len]
#             gt_raw      = gt_raw[:min_len]

#         if len(frame_paths) == 0:
#             return None

#         # Read only first frame to derive spatial normalization.
#         first_img = cv2.imread(str(frame_paths[0]))
#         if first_img is None:
#             return None

#         # Convert GT to (cx, cy, w, h) normalized
#         H, W = first_img.shape[:2]
#         gt_bboxes = []
#         for row in gt_raw:
#             x, y, w, h = row[:4]
#             cx = (x + w / 2) / W
#             cy = (y + h / 2) / H
#             nw = w / W
#             nh = h / H
#             gt_bboxes.append(torch.tensor([cx, cy, nw, nh],
#                                           dtype=torch.float32))

#         return {
#             'frames':    [str(fp) for fp in frame_paths],
#             'gt_bboxes': gt_bboxes,
#             'name':      f"{dataset_name}/{seq_dir.name}"
#         }

#     def sample(self) -> dict:
#         """Sample a random sequence for training."""
#         return random.choice(self.sequences)

#     def __len__(self):
#         return len(self.sequences)


# # ── Main Trainer ───────────────────────────────────────────────────────────
# class AdapTrackTrainer:
#     """
#     Main training orchestrator for AdapTrack-RL.

#     RESPONSIBILITIES:
#         - Build all model components
#         - Run rollout collection loop
#         - Trigger PPO updates
#         - Log metrics to TensorBoard
#         - Save/load checkpoints
#         - Run periodic evaluation
#     """

#     def __init__(self, config_path: str):
#         self.cfg    = load_config(config_path)
#         self.device = self.cfg['env']['device']

#         set_seed(self.cfg['training']['seed'])

#         # ── Build Components ───────────────────────────────────────
#         print("[Trainer] Building model components...")
#         self._build_models()
#         self._build_policy()
#         self._build_env()
#         self._link_feat_proj_to_optimizer()
#         self._build_dataset()

#         # ── Logging ───────────────────────────────────────────────
#         log_dir = self.cfg['logging']['log_dir']
#         os.makedirs(log_dir, exist_ok=True)
#         os.makedirs(self.cfg['logging']['ckpt_dir'], exist_ok=True)
#         self.writer = SummaryWriter(log_dir)

#         # ── Evaluator ─────────────────────────────────────────────
#         self.evaluator = Evaluator(
#             env    = self.env,
#             policy = self.policy,
#             device = self.device
#         )

#         # ── Training state ────────────────────────────────────────
#         self.global_step    = 0
#         self.episode_count  = 0
#         self.best_auc       = 0.0
#         self.stop_training  = False

#         # ── Evaluation / Early-stop controls ─────────────────────
#         cfg_t = self.cfg.get('training', {})
#         self.eval_n_sequences = int(cfg_t.get('eval_n_sequences', 20))

#         self.auc_history = []
#         self.es_enabled = bool(cfg_t.get('early_stop_enabled', False))
#         self.es_window = int(cfg_t.get('early_stop_ma_window', 3))
#         self.es_patience = int(cfg_t.get('early_stop_patience', 4))
#         self.es_min_steps = int(cfg_t.get('early_stop_min_steps', 0))
#         self.es_min_delta = float(cfg_t.get('early_stop_min_delta', 0.0))
#         self.es_best_ma = float('-inf')
#         self.es_bad_evals = 0

#         print("[Trainer] Ready to train!")

#     def _build_models(self):
#         """Load OSTrack and keep only components required by current env."""
#         cfg = self.cfg['model']

#         self.ostrack = self._load_ostrack(cfg['ostrack_ckpt'])
#         self.ostrack_param_name = self._infer_ostrack_param_name(cfg['ostrack_ckpt'])

#     def _infer_ostrack_param_name(self, ckpt_path: str) -> str:
#         ckpt_name = str(ckpt_path).lower()
#         if 'vitb_256' in ckpt_name:
#             return 'vitb_256_mae_ce_32x4_got10k_ep100'
#         return 'vitb_384_mae_ce_32x4_got10k_ep100'

#     def _load_ostrack(self, ckpt_path: str):
#         """Load pretrained OSTrack model."""
#         try:
#             repo_root = Path(__file__).resolve().parents[1]
#             ostrack_root = repo_root / 'backbone' / 'OSTrack'

#             ckpt_file = Path(ckpt_path)
#             if not ckpt_file.is_absolute():
#                 ckpt_file = repo_root / ckpt_file

#             ckpt_name = ckpt_file.as_posix().lower()
#             if 'vitb_384' in ckpt_name:
#                 cfg_name = 'vitb_384_mae_ce_32x4_got10k_ep100.yaml'
#             elif 'vitb_256' in ckpt_name:
#                 cfg_name = 'vitb_256_mae_ce_32x4_got10k_ep100.yaml'
#             else:
#                 cfg_name = 'vitb_384_mae_ce_32x4_got10k_ep100.yaml'
#             cfg_file = ostrack_root / 'experiments' / 'ostrack' / cfg_name

#             if str(ostrack_root) not in sys.path:
#                 sys.path.insert(0, str(ostrack_root))

#             # Standard OSTrack loading
#             from lib.models.ostrack import build_ostrack
#             from lib.config.ostrack.config import cfg as ostrack_cfg
#             from lib.config.ostrack.config import update_config_from_file
#             update_config_from_file(str(cfg_file), ostrack_cfg)
#             # We load task checkpoint right after model construction.
#             # Avoid dependency on optional MAE pretrain file path.
#             ostrack_cfg.MODEL.PRETRAIN_FILE = ''
#             model = build_ostrack(ostrack_cfg)
#             ckpt  = torch.load(str(ckpt_file), map_location='cpu')
#             model.load_state_dict(ckpt['net'], strict=True)
#             model.eval()
#             print(f"[Trainer] OSTrack loaded from {ckpt_file}")
#             return model
#         except Exception as e:
#             print(f"[Trainer] WARNING: Could not load OSTrack ({e})")
#             print("[Trainer] Using dummy backbone for testing")
#             return self._build_dummy_backbone()

#     def _build_dummy_backbone(self):
#         """Dummy backbone for unit testing without OSTrack."""
#         class DummyBackbone(torch.nn.Module):
#             embed_dim = 768
#             def forward(self, t, s): 
#                 B = t.shape[0]
#                 return torch.randn(B, 197, 768, device=t.device)
#             def patch_embed(self, x):
#                 return torch.randn(x.shape[0], 196, 768, device=x.device)
#         return type('DummyOSTrack', (), {'backbone': DummyBackbone()})()

#     def _build_policy(self):
#         """Build RL policy (actor + critic + PPO engine)."""
#         cfg_m   = self.cfg['model']
#         cfg_ppo = self.cfg['ppo']
#         cfg_rollout = self.cfg.get('rollout', {})

#         ppo_config = PPOConfig(
#             clip_eps      = cfg_ppo['clip_eps'],
#             vf_coef       = cfg_ppo['vf_coef'],
#             entropy_coef  = cfg_ppo['entropy_coef'],
#             lr_actor      = cfg_ppo['lr_actor'],
#             lr_critic     = cfg_ppo['lr_critic'],
#             max_grad_norm = cfg_ppo['max_grad_norm'],
#             n_epochs      = cfg_ppo['n_epochs'],
#             batch_size    = cfg_ppo['batch_size'],
#             gamma         = cfg_ppo['gamma'],
#             gae_lambda    = cfg_ppo['gae_lambda']
#         )

#         self.policy = AdapTrackPolicy(
#             state_dim   = cfg_m['state_dim'],
#             max_delta   = cfg_m['max_delta'],
#             temperature = cfg_m['temperature'],
#             config      = ppo_config,
#             rollout_capacity = cfg_rollout.get('capacity', 2048),
#             device      = self.device
#         )

#     def _build_env(self):
#         """Build tracking environment."""
#         cfg_e = self.cfg['env']
#         cfg_r = self.cfg['reward']

#         env_config = EnvConfig(
#             search_size    = cfg_e['search_size'],
#             template_size  = cfg_e['template_size'],
#             context_ratio  = cfg_e['context_ratio'],
#             max_steps      = cfg_e['max_steps'],
#             fail_threshold = cfg_e['fail_threshold'],
#             device         = cfg_e['device']
#         )

#         reward_weights = RewardWeights(
#             alpha = cfg_r['alpha'],
#             beta  = cfg_r['beta'],
#             gamma = cfg_r['gamma'],
#             delta = cfg_r['delta']
#         )

#         self.env = TrackingEnv(
#             ostrack_model  = self.ostrack,
#             ostrack_param_name = self.ostrack_param_name,
#             config         = env_config,
#             reward_weights = reward_weights,
#             reward_normalize = cfg_r.get('normalize', True)
#         )

#     def _build_dataset(self):
#         """Load training and validation datasets."""
#         self.train_dataset = TrackingDataset(
#             self.cfg['dataset']['train']
#         )
#         self.val_dataset = TrackingDataset(
#             self.cfg['dataset']['val']
#         )

#     def _link_feat_proj_to_optimizer(self):
#         """Register feature projection parameters with actor optimizer."""
#         feat_proj = getattr(self.env.tracker, 'feat_proj', None)
#         if feat_proj is None:
#             print("[Trainer] WARNING: feat_proj not found on env tracker")
#             return

#         feat_proj_params = list(feat_proj.parameters())
#         self.policy.ppo.actor_opt.add_param_group({
#             'params': feat_proj_params,
#             'lr': self.cfg['ppo']['lr_actor'] * 0.1,
#         })
#         print(f"[Trainer] feat_proj registered with actor optimizer "
#               f"(lr={self.cfg['ppo']['lr_actor'] * 0.1:.2e})")

#     # ──────────────────────────────────────────────────────────────
#     # MAIN TRAINING LOOP
#     # ──────────────────────────────────────────────────────────────
#     def train(self):
#         """
#         Main training loop.

#         STRUCTURE:
#             while global_step < total_steps:
#                 1. Sample sequence → reset env → get s_0
#                 2. Rollout loop:
#                     act → step → store → check buffer
#                 3. PPO update when buffer full
#                 4. Log / eval / save on schedule
#         """
#         cfg       = self.cfg['training']
#         total     = cfg['total_steps']
#         t_start   = time.time()

#         print(f"\n{'='*60}")
#         print(f"  AdapTrack-RL Training")
#         print(f"  Total steps : {total:,}")
#         print(f"  Device      : {self.device}")
#         print(f"  Sequences   : {len(self.train_dataset)}")
#         print(f"{'='*60}\n")

#         s_t = self._start_new_episode()

#         while self.global_step < total:

#             # ── Act ───────────────────────────────────────────────
#             bbox_act, tmpl_act, log_prob = self.policy.act(s_t)

#             # ── Step ──────────────────────────────────────────────
#             s_next, reward, done, info = self.env.step(
#                 bbox_action     = bbox_act,
#                 template_action = tmpl_act.item()
#             )

#             # ── Store Transition ──────────────────────────────────
#             self.policy.store_transition(
#                 s_t             = s_t,
#                 bbox_action     = bbox_act,
#                 template_action = tmpl_act,
#                 log_prob        = log_prob,
#                 reward          = reward,
#                 done            = done
#             )

#             # ── PPO Update ────────────────────────────────────────
#             if self.policy.buffer.is_full():
#                 ppo_stats = self.policy.update(s_next)
#                 self._log_ppo(ppo_stats)

#             # ── Advance ───────────────────────────────────────────
#             self.global_step += 1
#             s_t = s_next

#             # ── Episode End ───────────────────────────────────────
#             if done:
#                 ep_return = self.env.episode_return()
#                 self._log_episode(ep_return, info)
#                 self.episode_count += 1
#                 s_t = self._start_new_episode()

#             # ── Periodic Logging ──────────────────────────────────
#             if self.global_step % cfg['log_every'] == 0:
#                 self._log_step(t_start)

#             # ── Periodic Evaluation ───────────────────────────────
#             if self.global_step % cfg['eval_every'] == 0:
#                 self._run_evaluation()
#                 if self.stop_training:
#                     break

#             # ── Periodic Checkpoint ───────────────────────────────
#             if self.global_step % cfg['save_every'] == 0:
#                 self._save_checkpoint()

#         print("\n[Trainer] Training complete!")
#         self._save_checkpoint(final=True)

#     def _start_new_episode(self) -> torch.Tensor:
#         """Sample a new sequence and reset the environment."""
#         seq = self.train_dataset.sample()
#         s_0 = self.env.reset(seq['frames'], seq['gt_bboxes'])
#         return s_0

#     # ──────────────────────────────────────────────────────────────
#     # LOGGING
#     # ──────────────────────────────────────────────────────────────
#     def _log_ppo(self, stats: Dict[str, float]):
#         for k, v in stats.items():
#             self.writer.add_scalar(f'PPO/{k}', v, self.global_step)

#     def _log_episode(self, ep_return: float, info):
#         self.writer.add_scalar('Episode/return',     ep_return,
#                                self.episode_count)
#         self.writer.add_scalar('Episode/final_iou',  info.iou,
#                                self.episode_count)
#         self.writer.add_scalar('Episode/final_conf', info.confidence,
#                                self.episode_count)

#     def _log_step(self, t_start: float):
#         elapsed = time.time() - t_start
#         sps     = self.global_step / elapsed
#         print(f"[Step {self.global_step:>8,}] "
#               f"Episodes: {self.episode_count:>5,} | "
#               f"Steps/sec: {sps:>6.1f}")
#         self.writer.add_scalar('Train/steps_per_sec', sps,
#                                self.global_step)

#     # ──────────────────────────────────────────────────────────────
#     # EVALUATION + CHECKPOINTING
#     # ──────────────────────────────────────────────────────────────
#     def _run_evaluation(self):
#         print(f"\n[Eval] Running evaluation at step {self.global_step:,}...")
#         metrics = self.evaluator.evaluate(
#             self.val_dataset, n_sequences=self.eval_n_sequences
#         )
#         for k, v in metrics.items():
#             self.writer.add_scalar(f'Eval/{k}', v, self.global_step)

#         print(f"[Eval] AUC={metrics.get('auc', 0):.4f} | "
#               f"Prec={metrics.get('precision', 0):.4f} | "
#               f"mIoU={metrics.get('mean_iou', 0):.4f}")

#         # Save best model
#         if metrics.get('auc', 0) > self.best_auc:
#             self.best_auc = metrics['auc']
#             self._save_checkpoint(tag='best')
#             print(f"[Eval] ★ New best AUC: {self.best_auc:.4f}")

#         # Optional automatic early stopping on moving-average AUC.
#         auc = float(metrics.get('auc', 0.0))
#         self.auc_history.append(auc)
#         if len(self.auc_history) >= self.es_window:
#             ma = float(np.mean(self.auc_history[-self.es_window:]))
#             self.writer.add_scalar('Eval/auc_ma', ma, self.global_step)
#             print(f"[Eval] AUC_MA{self.es_window}={ma:.4f}")

#             if self.es_enabled and self.global_step >= self.es_min_steps:
#                 if ma > (self.es_best_ma + self.es_min_delta):
#                     self.es_best_ma = ma
#                     self.es_bad_evals = 0
#                 else:
#                     self.es_bad_evals += 1
#                     print(f"[Eval] EarlyStop counter: {self.es_bad_evals}/{self.es_patience}")
#                     if self.es_bad_evals >= self.es_patience:
#                         print(
#                             "[Trainer] Early stopping triggered "
#                             f"(AUC_MA{self.es_window} did not improve for {self.es_patience} evals)."
#                         )
#                         self._save_checkpoint(tag='early_stop')
#                         self.stop_training = True

#     def _save_checkpoint(self, tag: str = '', final: bool = False):
#         ckpt_dir = Path(self.cfg['logging']['ckpt_dir'])
#         if final:
#             name = 'final.pth'
#         elif tag:
#             name = f'{tag}.pth'
#         else:
#             name = f'step_{self.global_step:08d}.pth'

#         path = ckpt_dir / name
#         self.policy.save(str(path))

#         # Save the only trainable perception component used by the env.
#         torch.save({
#             'feat_proj': self.env.tracker.feat_proj.state_dict(),
#             'step':       self.global_step,
#             'episode':    self.episode_count,
#             'best_auc':   self.best_auc
#         }, str(ckpt_dir / f'perception_{name}'))

#         print(f"[Trainer] Saved checkpoint → {path}")


# # ── Entry Point ────────────────────────────────────────────────────────────
# def main():
#     import argparse
#     parser = argparse.ArgumentParser(description='Train AdapTrack-RL')
#     parser.add_argument('--config', type=str,
#                         default='configs/default.yaml')
#     parser.add_argument('--resume', type=str, default='',
#                         help='Path to checkpoint to resume from')
#     args = parser.parse_args()

#     trainer = AdapTrackTrainer(args.config)

#     if args.resume:
#         trainer.policy.load(args.resume)
#         print(f"[Trainer] Resumed from {args.resume}")

#     trainer.train()


# if __name__ == '__main__':
#     main()



# for official val


# ── DROP-IN REPLACEMENT for _run_evaluation() in training/train.py ────────
#
# Paste this method inside class AdapTrackTrainer, replacing the existing
# _run_evaluation() method. Everything else in train.py stays identical.
#
# Changes:
#   [1] Logs ao / sr_50 / sr_75 to TensorBoard (GOT-10k standard names)
#   [2] Best-model selection now uses AO instead of OTB-AUC
#   [3] Early-stop MA computed on AO
#   [4] Print line shows AO / SR_0.5 / SR_0.75 clearly

def _run_evaluation(self):
    print(f"\n[Eval] Running evaluation at step {self.global_step:,}...")
    metrics = self.evaluator.evaluate(
        self.val_dataset, n_sequences=self.eval_n_sequences
    )

    # ── Log ALL metrics to TensorBoard ───────────────────────────────────
    for k, v in metrics.items():
        self.writer.add_scalar(f'Eval/{k}', v, self.global_step)

    ao    = metrics.get('ao',    0.0)
    sr50  = metrics.get('sr_50', 0.0)
    sr75  = metrics.get('sr_75', 0.0)
    auc   = metrics.get('auc',   0.0)

    print(
        f"[Eval] AO={ao:.4f} | "
        f"SR_0.5={sr50:.4f} | "
        f"SR_0.75={sr75:.4f} | "
        f"AUC(OTB)={auc:.4f}"
    )

    # ── Save best model (criterion: AO, matching GOT-10k standard) ───────
    if ao > self.best_auc:          # variable reused; semantically now best_ao
        self.best_auc = ao
        self._save_checkpoint(tag='best')
        print(f"[Eval] ★ New best AO: {self.best_auc:.4f}")

    # ── Early stopping on moving-average AO ──────────────────────────────
    self.auc_history.append(ao)
    if len(self.auc_history) >= self.es_window:
        ma = float(np.mean(self.auc_history[-self.es_window:]))
        self.writer.add_scalar('Eval/ao_ma', ma, self.global_step)
        print(f"[Eval] AO_MA{self.es_window}={ma:.4f}")

        if self.es_enabled and self.global_step >= self.es_min_steps:
            if ma > (self.es_best_ma + self.es_min_delta):
                self.es_best_ma  = ma
                self.es_bad_evals = 0
            else:
                self.es_bad_evals += 1
                print(
                    f"[Eval] EarlyStop counter: "
                    f"{self.es_bad_evals}/{self.es_patience}"
                )
                if self.es_bad_evals >= self.es_patience:
                    print(
                        "[Trainer] Early stopping triggered "
                        f"(AO_MA{self.es_window} did not improve "
                        f"for {self.es_patience} evals)."
                    )
                    self._save_checkpoint(tag='early_stop')
                    self.stop_training = True
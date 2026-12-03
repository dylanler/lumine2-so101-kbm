"""Replicated Lumine 2 Pixel-to-30Hz-KBM SASH Architecture for SO-101 Manipulation.

Faithfully replicates Lumine 2's core paradigm:
- Pure Pixels-In (5 Hz RGB stream from `front` + `wrist` cameras, or `front` only for H5a)
  -> GroupNorm Pretrained ResNet18 + Stride-4/8 Feature Pyramid + CoordConv + SpatialSoftmax
  -> Pixel-Estimated Visual Keypoint Bottleneck (supervised via training-only auxiliary loss;
     100% predicted from raw pixels at inference time with zero ground-truth state!).
- Two-Timescale SASH Causal Transformer:
  * Upper episodic reasoning memory (up to K_e past `(vis, thought, action)` subtask episodes)
  * Lower sawtooth recent window (up to K_r consecutive 5 Hz `(vis, action)` frames; resets on
    each new Adaptive Thinking emission in 'sash' mode).
- Exact Lumine 2 30 Hz KBM Wire-Format Output:
  [<|thought_start|>...<|thought_end|>]<|action_start|>dx dy wheel<|action_sep|>K1...K6<|action_end|>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .protocol import NUM_CHUNK, format_lumine2_action

ACTIVE_KEYS: tuple[str, ...] = (
    "W", "S", "A", "D", "Space", "Ctrl", "R", "F", "Q", "E", "LB", "RB"
)
KEY_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(ACTIVE_KEYS)}
KEY_LOWER_TO_IDX: dict[str, int] = {
    "w": 0, "s": 1, "a": 2, "d": 3, "space": 4, "ctrl": 5,
    "r": 6, "f": 7, "q": 8, "e": 9, "lmb": 10, "lb": 10, "rmb": 11, "rb": 11,
}

TASK_NAMES: tuple[str, ...] = (
    "pick_place_red",
    "multi_pick_place",
    "arrange_line",
    "stack_blocks",
)
TASK_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(TASK_NAMES)}

MOUSE_SCALES = np.array([260.0, 260.0, 45.0], dtype=np.float32)

THOUGHT_VOCAB: list[str] = [
    "",  # 0 = no thought
    "Move above the red cube with gripper open to align for pickup.",
    "Aligned over the red cube; descend vertically onto it.",
    "Jaws surround the red cube; close gripper with LB to grasp securely.",
    "Grasped the red cube; lift straight up to clear obstacles.",
    "Transport the red cube horizontally over the green box.",
    "Positioned above the green box; lower the red cube into place.",
    "Open gripper with RB to release the red cube at the green box.",
    "Lift gripper clear of the red cube and prepare for next stage.",
    "Move above the blue cube with gripper open to align for pickup.",
    "Aligned over the blue cube; descend vertically onto it.",
    "Jaws surround the blue cube; close gripper with LB to grasp securely.",
    "Grasped the blue cube; lift straight up to clear obstacles.",
    "Transport the blue cube horizontally over the green box.",
    "Positioned above the green box; lower the blue cube into place.",
    "Open gripper with RB to release the blue cube at the green box.",
    "Lift gripper clear of the blue cube and prepare for next stage.",
    "Transport the red cube horizontally over the red target pad.",
    "Positioned above the red target pad; lower the red cube into place.",
    "Open gripper with RB to release the red cube at the red target pad.",
    "Transport the blue cube horizontally over the blue target pad.",
    "Positioned above the blue target pad; lower the blue cube into place.",
    "Open gripper with RB to release the blue cube at the blue target pad.",
    "Move above the yellow cube with gripper open to align for pickup.",
    "Aligned over the yellow cube; descend vertically onto it.",
    "Jaws surround the yellow cube; close gripper with LB to grasp securely.",
    "Grasped the yellow cube; lift straight up to clear obstacles.",
    "Transport the yellow cube horizontally over the yellow target pad.",
    "Positioned above the yellow target pad; lower the yellow cube into place.",
    "Open gripper with RB to release the yellow cube at the yellow target pad.",
    "Lift gripper clear of the yellow cube and prepare for next stage.",
    "Transport the red cube horizontally over the top of blue cube.",
    "Positioned above the top of blue cube; lower the red cube into place.",
    "Open gripper with RB to release the red cube at the top of blue cube.",
]
THOUGHT_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(THOUGHT_VOCAB)}


def encode_action_to_vector(mouse_header: Sequence[int], key_slices: Sequence[Sequence[str]]) -> np.ndarray:
    m = np.asarray(mouse_header, dtype=np.float32) / MOUSE_SCALES
    m = np.clip(m, -1.5, 1.5)
    k = np.zeros((NUM_CHUNK, len(ACTIVE_KEYS)), dtype=np.float32)
    for s_idx, ks in enumerate(key_slices[:NUM_CHUNK]):
        for key in ks:
            idx = KEY_LOWER_TO_IDX.get(key.casefold())
            if idx is not None:
                k[s_idx, idx] = 1.0
    return np.concatenate([m, k.reshape(-1)], axis=0)


def decode_predictions_to_lumine2_string(
    mouse_norm: np.ndarray,
    key_probs: np.ndarray,
    emit_thought_prob: float,
    thought_id: int,
    enable_mouse: bool = True,
    key_threshold: float = 0.5,
    thought_threshold: float = 0.5,
    allow_thought: bool = True,
) -> tuple[str, str, np.ndarray]:
    if enable_mouse:
        mouse_raw = np.round(mouse_norm * MOUSE_SCALES).astype(int)
        dx = int(np.clip(mouse_raw[0], -260, 260))
        dy = int(np.clip(mouse_raw[1], -260, 260))
        wh = int(np.clip(mouse_raw[2], -45, 45))
    else:
        dx, dy, wh = 0, 0, 0

    probs_2d = key_probs.reshape(NUM_CHUNK, len(ACTIVE_KEYS))
    key_mat = probs_2d >= key_threshold
    opposites = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
    key_slices: list[list[str]] = []
    for s in range(NUM_CHUNK):
        row = key_mat[s].copy()
        for a, b in opposites:
            if row[a] and row[b]:
                if probs_2d[s, a] >= probs_2d[s, b]:
                    row[b] = False
                else:
                    row[a] = False
        key_slices.append([ACTIVE_KEYS[i] for i in range(len(ACTIVE_KEYS)) if row[i]])

    thought = ""
    if allow_thought and emit_thought_prob >= thought_threshold and 0 < thought_id < len(THOUGHT_VOCAB):
        thought = THOUGHT_VOCAB[thought_id]

    raw_str = format_lumine2_action(dx, dy, wh, key_slices, thought=thought if thought else None)
    act_vec = encode_action_to_vector((dx, dy, wh), key_slices)
    return raw_str, thought, act_vec


class SpatialSoftmax(nn.Module):
    def __init__(self, height: int, width: int, temperature: float = 0.35):
        super().__init__()
        self.height = height
        self.width = width
        self.temperature = nn.Parameter(torch.tensor(float(temperature)))
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1), persistent=False)
        self.register_buffer("pos_y", pos_y.reshape(-1), persistent=False)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        if H != self.height or W != self.width:
            feat = F.interpolate(feat, size=(self.height, self.width), mode="bilinear", align_corners=False)
        logits = feat.reshape(B, C, -1) / self.temperature.clamp(min=0.1)
        attn = F.softmax(logits, dim=-1)
        exp_x = (attn * self.pos_x).sum(dim=-1)
        exp_y = (attn * self.pos_y).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


def _replace_bn_with_gn(module: nn.Module) -> None:
    """Replace BatchNorm2d with GroupNorm so train/eval stats never shift on episode batches."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = 8 if c % 8 == 0 else (4 if c % 4 == 0 else 1)
            gn = nn.GroupNorm(g, c)
            with torch.no_grad():
                gn.weight.copy_(child.weight)
                gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            _replace_bn_with_gn(child)


class ResNetGNSpatialEncoder(nn.Module):
    """Pretrained ResNet18 (GroupNorm) + Stride-4/8 Feature Pyramid + CoordConv + SpatialSoftmax."""

    def __init__(self, out_dim: int = 256, img_h: int = 120, img_w: int = 160, pretrained: bool = True):
        super().__init__()
        weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
        rn = tvm.resnet18(weights=weights)
        _replace_bn_with_gn(rn)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1)  # 64 @ 30x40
        self.layer2 = rn.layer2  # 128 @ 15x20
        self.fuse_hi = nn.Sequential(
            nn.Conv2d(64 + 128 + 2, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.kp_conv = nn.Conv2d(128, 64, kernel_size=1)
        self.ssm = SpatialSoftmax(img_h // 4, img_w // 4, temperature=0.35)
        self.proj = nn.Sequential(
            nn.Linear(64 * 2 + 128, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, img_h // 4),
            torch.linspace(-1.0, 1.0, img_w // 4),
            indexing="ij",
        )
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if img.dtype == torch.uint8:
            img = img.float().div(255.0)
        x = (img - self.img_mean) / self.img_std
        f1 = self.stem(x)
        f2 = F.interpolate(self.layer2(f1), size=f1.shape[-2:], mode="bilinear", align_corners=False)
        g = self.coord_grid
        if g.shape[-2:] != f1.shape[-2:]:
            g = F.interpolate(g, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        h = self.fuse_hi(torch.cat([f1, f2, g.expand(x.shape[0], -1, -1, -1)], dim=1))
        kp = self.ssm(self.kp_conv(h))
        gap = h.mean(dim=(-2, -1))
        return self.proj(torch.cat([kp, gap], dim=-1))


@dataclass
class ReplicatedLumine2Config:
    view_mode: str = "multi_view"     # "multi_view" or "front_only"
    memory_mode: str = "sash"         # "sash", "instant", or "markov"
    enable_mouse: bool = True
    img_h: int = 120
    img_w: int = 160
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    dropout: float = 0.06
    max_episodic: int = 10            # upper SASH episodic reasoning memory capacity
    max_recent: int = 10              # lower SASH sawtooth / instant recent frame capacity
    aux_dim: int = 16                 # training-only scene keypoint dim (predicted purely from pixels!)
    n_tasks: int = len(TASK_NAMES)
    n_thoughts: int = len(THOUGHT_VOCAB)
    action_vec_dim: int = 3 + NUM_CHUNK * len(ACTIVE_KEYS)
    pretrained_vision: bool = True


class ReplicatedLumine2Policy(nn.Module):
    """Multi-task Pixel-to-30Hz-KBM SASH Transformer replicating Lumine 2."""

    def __init__(self, cfg: ReplicatedLumine2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.front_enc = ResNetGNSpatialEncoder(d, cfg.img_h, cfg.img_w, pretrained=cfg.pretrained_vision)
        if cfg.view_mode == "multi_view":
            self.wrist_enc = ResNetGNSpatialEncoder(d, cfg.img_h, cfg.img_w, pretrained=cfg.pretrained_vision)
            self.view_fuse = nn.Sequential(
                nn.Linear(2 * d, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d)
            )
        else:
            self.wrist_enc = None
            self.view_fuse = nn.Identity()

        # Differentiable pixel-estimated scene keypoint bottleneck (100% from pixels at inference!)
        self.aux_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, cfg.aux_dim))
        self.kp_embed = nn.Sequential(nn.Linear(cfg.aux_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_fuse = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.SiLU())

        self.task_emb = nn.Embedding(cfg.n_tasks, d)
        self.thought_emb = nn.Embedding(cfg.n_thoughts, d)
        self.action_enc = nn.Sequential(nn.Linear(cfg.action_vec_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.seg_emb = nn.Embedding(4, d)
        self.ep_pos_emb = nn.Embedding(cfg.max_episodic + 1, d)
        self.rec_pos_emb = nn.Embedding(cfg.max_recent + 1, d)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=4 * d,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.final_norm = nn.LayerNorm(d)

        self.think_gate_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.thought_cls_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, cfg.n_thoughts))

        self.plan_fuse = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.SiLU())
        self.mouse_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 3))
        self.key_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, NUM_CHUNK * len(ACTIVE_KEYS)))

    def encode_obs_frames(self, front: torch.Tensor, wrist: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode raw RGB frames into (fused_visual_token, pixel_predicted_aux_keypoints)."""
        f_emb = self.front_enc(front)
        if self.cfg.view_mode == "multi_view" and self.wrist_enc is not None:
            assert wrist is not None
            w_emb = self.wrist_enc(wrist)
            v = self.view_fuse(torch.cat([f_emb, w_emb], dim=-1))
        else:
            v = f_emb
        kp_hat = self.aux_head(v)
        tok = self.tok_fuse(torch.cat([v, self.kp_embed(kp_hat)], dim=-1))
        return tok, kp_hat

    def forward_from_embeddings(
        self,
        task_id: torch.Tensor,
        cur_vis: torch.Tensor,
        ep_vis: torch.Tensor,
        ep_thought: torch.Tensor,
        ep_action: torch.Tensor,
        ep_mask: torch.Tensor,
        rec_vis: torch.Tensor,
        rec_action: torch.Tensor,
        rec_mask: torch.Tensor,
        active_thought_id: torch.Tensor | None = None,
        use_thinking: bool = True,
    ) -> dict[str, torch.Tensor]:
        B = task_id.shape[0]
        device = task_id.device
        Ke = ep_vis.shape[1]
        Kr = rec_vis.shape[1]

        tokens = []
        valid_masks = []

        tok_task = self.task_emb(task_id) + self.seg_emb(torch.zeros(B, dtype=torch.long, device=device))
        tokens.append(tok_task.unsqueeze(1))
        valid_masks.append(torch.ones((B, 1), dtype=torch.bool, device=device))

        if self.cfg.memory_mode == "sash" and Ke > 0:
            ep_idx = torch.arange(Ke, device=device).clamp(max=self.cfg.max_episodic)
            tok_ep = (
                ep_vis
                + self.thought_emb(ep_thought.clamp(0, self.cfg.n_thoughts - 1))
                + self.action_enc(ep_action)
                + self.seg_emb(torch.ones((B, Ke), dtype=torch.long, device=device))
                + self.ep_pos_emb(ep_idx).unsqueeze(0)
            )
            tokens.append(tok_ep)
            valid_masks.append(ep_mask)

        if self.cfg.memory_mode in ("sash", "instant") and Kr > 0:
            rec_idx = torch.arange(Kr, device=device).clamp(max=self.cfg.max_recent)
            tok_rec = (
                rec_vis
                + self.action_enc(rec_action)
                + self.seg_emb(torch.full((B, Kr), 2, dtype=torch.long, device=device))
                + self.rec_pos_emb(rec_idx).unsqueeze(0)
            )
            tokens.append(tok_rec)
            valid_masks.append(rec_mask)

        tok_cur = cur_vis + self.seg_emb(torch.full((B,), 3, dtype=torch.long, device=device))
        tokens.append(tok_cur.unsqueeze(1))
        valid_masks.append(torch.ones((B, 1), dtype=torch.bool, device=device))

        seq = torch.cat(tokens, dim=1)
        valid = torch.cat(valid_masks, dim=1)
        L = seq.shape[1]
        causal_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=device), diagonal=1)
        out = self.transformer(seq, mask=causal_mask, src_key_padding_mask=(~valid))
        h_cur = self.final_norm(out[:, -1, :])

        think_logit = self.think_gate_head(h_cur).squeeze(-1)
        thought_logits = self.thought_cls_head(h_cur)

        if self.cfg.memory_mode == "sash" and use_thinking:
            if active_thought_id is not None:
                plan_vec = self.thought_emb(active_thought_id.clamp(0, self.cfg.n_thoughts - 1))
            else:
                probs = F.softmax(thought_logits, dim=-1)
                plan_vec = probs @ self.thought_emb.weight
            h_act = self.plan_fuse(torch.cat([h_cur, plan_vec], dim=-1))
        else:
            h_act = self.plan_fuse(torch.cat([h_cur, torch.zeros_like(h_cur)], dim=-1))

        mouse_pred = self.mouse_head(h_act)
        key_logits = self.key_head(h_act).reshape(B, NUM_CHUNK, len(ACTIVE_KEYS))
        return {
            "mouse_pred": mouse_pred,
            "key_logits": key_logits,
            "think_logit": think_logit,
            "thought_logits": thought_logits,
        }

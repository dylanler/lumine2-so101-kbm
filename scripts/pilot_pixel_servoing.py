"""90-second controlled pilot: Pure Pixels-In (ResNet18 + SpatialSoftmax + Aux Visual Keypoint Bottleneck) -> 30 Hz Lumine 2 KBM-Out on pick_place_red."""

import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from lumine_so101.oracle import SO101KBMOracle
from lumine_so101.replicated_model import (
    ACTIVE_KEYS,
    MOUSE_SCALES,
    NUM_CHUNK,
    THOUGHT_TO_IDX,
    THOUGHT_VOCAB,
    SpatialSoftmax,
    decode_predictions_to_lumine2_string,
    encode_action_to_vector,
)
from lumine_so101.tasks import SO101LumineEnv


def _collect_chunk(args):
    seeds, noise = args
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["LP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    env = SO101LumineEnv("pick_place_red", control_mode="cartesian_ik", enable_mouse=True, render_width=160, render_height=120)
    oracle = SO101KBMOracle(env, include_thoughts=True, action_noise_std=noise)
    eps = []
    for seed in seeds:
        rng = np.random.default_rng(seed * 997 + 7)
        obs, info = env.reset(seed=seed, render=True)
        oracle.reset()
        fronts, wrists, mouses, kvecs, ths, acts, auxs = [], [], [], [], [], [], []
        for _ in range(env.max_obs_steps):
            fronts.append(obs["front"])
            wrists.append(obs["wrist"])
            aux = np.concatenate([
                env.emulator.current_ee_pos(),
                [env.emulator.current_gripper_opening() / 100.0],
                env.body_pos("red_cube"),
                env.body_pos("box")[:2],
            ]).astype(np.float32)  # 9-D
            auxs.append(aux)
            raw, meta = oracle.act(rng=rng)
            m = np.array([meta["dx"], meta["dy"], meta["wheel"]], dtype=np.float32)
            av = encode_action_to_vector(m, meta["key_slices"])
            mouses.append(np.clip(m / MOUSE_SCALES, -1.5, 1.5))
            kvecs.append(av[3:].reshape(NUM_CHUNK, len(ACTIVE_KEYS)))
            acts.append(av)
            ths.append(THOUGHT_TO_IDX.get(meta.get("thought", ""), 0))
            obs, _, term, trunc, info = env.step_lumine2_string(raw, render=True)
            if term or trunc:
                break
        if info["is_success"]:
            cur_a = 0
            act_th = []
            for tid in ths:
                if tid > 0:
                    cur_a = tid
                act_th.append(cur_a)
            eps.append(dict(
                front=np.transpose(np.stack(fronts), (0, 3, 1, 2)),
                wrist=np.transpose(np.stack(wrists), (0, 3, 1, 2)),
                mouse=np.stack(mouses),
                keys=np.stack(kvecs),
                act_vecs=np.stack(acts),
                th_ids=np.array(ths, dtype=np.int64),
                active_th=np.array(act_th, dtype=np.int64),
                aux=np.stack(auxs),
            ))
    env.close()
    return eps


def _replace_bn_with_gn(module: nn.Module) -> None:
    """Replace BatchNorm2d with GroupNorm so train/eval stats never drift on episode batches!"""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            C = child.num_features
            g = 8 if C % 8 == 0 else (4 if C % 4 == 0 else 1)
            gn = nn.GroupNorm(g, C)
            with torch.no_grad():
                gn.weight.copy_(child.weight)
                gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            _replace_bn_with_gn(child)


class ResNetGNSpatialEncoder(nn.Module):
    def __init__(self, out_dim: int = 256, img_h: int = 120, img_w: int = 160):
        super().__init__()
        rn = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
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
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, img_h // 4), torch.linspace(-1, 1, img_w // 4), indexing="ij")
        self.register_buffer("grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div(255.0)
        x = (x - self.mean) / self.std
        f1 = self.stem(x)
        f2 = F.interpolate(self.layer2(f1), size=f1.shape[-2:], mode="bilinear", align_corners=False)
        h = self.fuse_hi(torch.cat([f1, f2, self.grid.expand(x.shape[0], -1, -1, -1)], dim=1))
        kp = self.ssm(self.kp_conv(h))
        gap = h.mean(dim=(-2, -1))
        return self.proj(torch.cat([kp, gap], dim=-1))


class VisualKeypointBottleneckPolicy(nn.Module):
    """100% Pure Pixels-In -> Pixel-Estimated Scene Keypoints + Visual Embedding -> Causal Transformer -> 30 Hz KBM."""
    def __init__(self, d: int = 256, aux_dim: int = 9):
        super().__init__()
        self.f_enc = ResNetGNSpatialEncoder(d)
        self.w_enc = ResNetGNSpatialEncoder(d)
        self.vis_fuse = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d))
        # Visual keypoint head: predicts scene geometry strictly from pixels!
        self.aux_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, aux_dim))
        self.kp_embed = nn.Sequential(nn.Linear(aux_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.tok_fuse = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.SiLU())
        layer = nn.TransformerEncoderLayer(d, 8, 1024, dropout=0.05, activation="gelu", batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, num_layers=3)
        self.th_head = nn.Linear(d, len(THOUGHT_VOCAB))
        self.mouse_head = nn.Linear(d, 3)
        self.key_head = nn.Linear(d, NUM_CHUNK * len(ACTIVE_KEYS))

    def encode(self, f, w):
        v = self.vis_fuse(torch.cat([self.f_enc(f), self.w_enc(w)], dim=-1))
        kp_hat = self.aux_head(v)
        tok = self.tok_fuse(torch.cat([v, self.kp_embed(kp_hat)], dim=-1))
        return tok, kp_hat

    def forward_seq(self, tok_seq):
        L = tok_seq.shape[1]
        mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=tok_seq.device), diagonal=1)
        h = self.tr(tok_seq, mask=mask)
        return self.mouse_head(h), self.key_head(h).reshape(*h.shape[:2], NUM_CHUNK, len(ACTIVE_KEYS)), self.th_head(h)


def eval_pilot(model, device, seeds):
    env = SO101LumineEnv("pick_place_red", control_mode="cartesian_ik", enable_mouse=True, render_width=160, render_height=120)
    model.eval()
    srs, progs, steps, ee_errs, rc_errs = [], [], [], [], []
    with torch.no_grad():
        for seed in seeds:
            obs, info = env.reset(seed=seed, render=True)
            tok_hist = []
            for _ in range(env.max_obs_steps):
                ft = torch.from_numpy(np.transpose(obs["front"], (2, 0, 1))).unsqueeze(0).to(device)
                wt = torch.from_numpy(np.transpose(obs["wrist"], (2, 0, 1))).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    tok, kp_hat = model.encode(ft, wt)
                    tok_hist.append(tok[0])
                    seq = torch.stack(tok_hist[-12:], dim=0).unsqueeze(0)
                    mp, kl, tl = model.forward_seq(seq)
                kp_np = kp_hat[0].float().cpu().numpy()
                ee_errs.append(float(np.linalg.norm(kp_np[:3] - env.emulator.current_ee_pos())))
                rc_errs.append(float(np.linalg.norm(kp_np[4:7] - env.body_pos("red_cube"))))
                raw, _, _ = decode_predictions_to_lumine2_string(
                    mp[0, -1].float().cpu().numpy(),
                    torch.sigmoid(kl[0, -1]).float().cpu().numpy(),
                    0.0, int(tl[0, -1].argmax().item()), enable_mouse=True, allow_thought=False,
                )
                obs, prog, term, trunc, info = env.step_lumine2_string(raw, render=True)
                if term or trunc:
                    break
            srs.append(int(info["is_success"]))
            progs.append(float(info["progress"]))
            steps.append(int(info["obs_step"]))
    env.close()
    return float(np.mean(srs)), float(np.mean(progs)), float(np.mean(steps)), float(np.mean(ee_errs)*1000), float(np.mean(rc_errs)*1000)


def main():
    t0 = time.perf_counter()
    chunks = [(list(range(i, i + 10)), 0.0015) for i in range(0, 80, 10)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        eps = [e for sub in pool.map(_collect_chunk, chunks) for e in sub]
    print(f"Collected {len(eps)} demos in {time.perf_counter()-t0:.1f}s", flush=True)

    device = torch.device("cuda")
    model = VisualKeypointBottleneckPolicy().to(device)
    # Train on random episode batches with GroupNorm (zero train/eval BN shift!)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    n_epochs = 70
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-5)

    t_tr = time.perf_counter()
    for ep_idx in range(1, n_epochs + 1):
        model.train()
        random.shuffle(eps)
        losses, aux_mms = [], []
        for i in range(0, len(eps), 4):  # 20 grad steps/epoch -> 1,400 grad steps total
            batch = eps[i : i + 4]
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for e in batch:
                    f = torch.from_numpy(e["front"]).to(device).float().div(255.0)
                    w = torch.from_numpy(e["wrist"]).to(device).float().div(255.0)
                    tok, kp_hat = model.encode(f, w)
                    mp, kl, tl = model.forward_seq(tok.unsqueeze(0))
                    mt = torch.from_numpy(e["mouse"]).to(device).unsqueeze(0)
                    kt = torch.from_numpy(e["keys"]).to(device).unsqueeze(0)
                    tt = torch.from_numpy(e["active_th"]).to(device)
                    at = torch.from_numpy(e["aux"]).to(device)
                    l_k = F.binary_cross_entropy_with_logits(kl, kt, pos_weight=torch.full((len(ACTIVE_KEYS),), 1.3, device=device))
                    l_m = F.smooth_l1_loss(mp, mt, beta=0.1)
                    l_t = F.cross_entropy(tl.squeeze(0), tt)
                    l_aux = F.smooth_l1_loss(kp_hat, at, beta=0.02)
                    loss_sum = loss_sum + (l_k + 2.5 * l_m + 0.3 * l_t + 25.0 * l_aux) / len(batch)
                    aux_mms.append(float((kp_hat[:, 4:7] - at[:, 4:7]).norm(dim=-1).mean().item() * 1000))
            loss_sum.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            losses.append(float(loss_sum.item()))
        sched.step()
        if ep_idx in (1, 20, 45, 70):
            print(f"  ep {ep_idx:2d} loss={np.mean(losses):.4f} train_rc_err={np.mean(aux_mms):.1f}mm ({time.perf_counter()-t_tr:.1f}s)", flush=True)

    sr, prog, stp, ee_mm, rc_mm = eval_pilot(model, device, list(range(1000, 1015)))
    print(f"PILOT V2 (15 unseen seeds, 100% pure pixels): SR={sr*100:.1f}% prog={prog:.3f} steps={stp:.1f} | unseen_ee_err={ee_mm:.1f}mm unseen_rc_err={rc_mm:.1f}mm", flush=True)


if __name__ == "__main__":
    main()

"""Train and evaluate the Replicated Lumine 2 Pixel-to-30Hz-KBM SASH policy and all 5 ablations.

Matched protocol across all 6 controlled variants:
1. Stage 1 BC (35 epochs): Pretrained GroupNorm ResNet18 + SpatialSoftmax + Visual Keypoint Bottleneck
   (100% predicted from raw pixels at test time) + Causal Transformer.
2. Interactive Train-Seed DAgger (16 disjoint train seeds 200..215 x 4 tasks = 64 recovery rollouts,
   strictly disjoint from val 500+ and held-out test 1000..1024) relabeled by the variant's KBM oracle.
3. Stage 2 SASH Adaptive Thinking / Continued Training (35 epochs) on BC + DAgger episodes.
4. Held-out 8-worker closed-loop MuJoCo evaluation on 25 unseen test seeds (1000..1024) x 4 tasks = 100 episodes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F
import qualia

from lumine_so101.oracle import SO101KBMOracle
from lumine_so101.replicated_model import (
    ACTIVE_KEYS,
    MOUSE_SCALES,
    NUM_CHUNK,
    TASK_NAMES,
    TASK_TO_IDX,
    THOUGHT_TO_IDX,
    ReplicatedLumine2Config,
    ReplicatedLumine2Policy,
    decode_predictions_to_lumine2_string,
    encode_action_to_vector,
)
from lumine_so101.tasks import SO101LumineEnv, TASK_SPECS

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "replicated_lumine2_sash": dict(
        dataset_variant="cartesian_ik_mouse",
        control_mode="cartesian_ik",
        view_mode="multi_view",
        memory_mode="sash",
        enable_mouse=True,
        two_stage=True,
    ),
    "ablation_instant": dict(
        dataset_variant="cartesian_ik_mouse",
        control_mode="cartesian_ik",
        view_mode="multi_view",
        memory_mode="instant",
        enable_mouse=True,
        two_stage=False,
    ),
    "ablation_markov": dict(
        dataset_variant="cartesian_ik_mouse",
        control_mode="cartesian_ik",
        view_mode="multi_view",
        memory_mode="markov",
        enable_mouse=True,
        two_stage=False,
    ),
    "ablation_joint_space": dict(
        dataset_variant="joint_space_mouse",
        control_mode="joint_space",
        view_mode="multi_view",
        memory_mode="sash",
        enable_mouse=True,
        two_stage=True,
    ),
    "ablation_front_only": dict(
        dataset_variant="cartesian_ik_mouse",
        control_mode="cartesian_ik",
        view_mode="front_only",
        memory_mode="sash",
        enable_mouse=True,
        two_stage=True,
    ),
    "ablation_kb_only": dict(
        dataset_variant="cartesian_ik_kb_only",
        control_mode="cartesian_ik",
        view_mode="multi_view",
        memory_mode="sash",
        enable_mouse=False,
        two_stage=True,
    ),
}


def _pack_episode(
    tname: str,
    front: np.ndarray,
    wrist: np.ndarray,
    mouse: np.ndarray,
    ks_list: list[list[list[str]]],
    thoughts_raw: list[str],
    aux_scene: np.ndarray,
) -> dict[str, Any]:
    T = len(front)
    act_vecs = np.zeros((T, 3 + NUM_CHUNK * len(ACTIVE_KEYS)), dtype=np.float32)
    emit_thought = np.zeros((T,), dtype=np.float32)
    thought_ids = np.zeros((T,), dtype=np.int64)
    active_thought_ids = np.zeros((T,), dtype=np.int64)
    cur_active = 0
    for t in range(T):
        act_vecs[t] = encode_action_to_vector(mouse[t], ks_list[t])
        th_str = str(thoughts_raw[t]) if thoughts_raw[t] is not None else ""
        tid = THOUGHT_TO_IDX.get(th_str, 0)
        thought_ids[t] = tid
        if tid > 0:
            emit_thought[t] = 1.0
            cur_active = tid
        active_thought_ids[t] = cur_active

    return {
        "task_name": tname,
        "task_id": TASK_TO_IDX[tname],
        "front": torch.from_numpy(np.transpose(front, (0, 3, 1, 2)).copy()),
        "wrist": torch.from_numpy(np.transpose(wrist, (0, 3, 1, 2)).copy()),
        "aux_scene": torch.from_numpy(aux_scene.astype(np.float32).copy()),
        "act_vecs": torch.from_numpy(act_vecs),
        "mouse_norm": torch.from_numpy(np.clip(mouse.astype(np.float32) / MOUSE_SCALES[None, :], -1.5, 1.5)),
        "key_mat": torch.from_numpy(act_vecs[:, 3:].reshape(T, NUM_CHUNK, len(ACTIVE_KEYS))),
        "emit_thought": torch.from_numpy(emit_thought),
        "thought_ids": torch.from_numpy(thought_ids),
        "active_thought_ids": torch.from_numpy(active_thought_ids),
        "T": T,
    }


def load_episodes(data_root: Path, dataset_variant: str, split: str) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    base = data_root / dataset_variant / split
    for tname in TASK_NAMES:
        tdir = base / tname
        if not tdir.is_dir():
            continue
        for p in sorted(tdir.glob("seed_*.npz")):
            z = np.load(p, allow_pickle=True)
            ks_list = [json.loads(s) for s in z["key_slices_json"]]
            thoughts = [str(x) if x is not None else "" for x in z["thoughts"]]
            episodes.append(
                _pack_episode(
                    tname,
                    z["front"],
                    z["wrist"],
                    z["mouse_headers"],
                    ks_list,
                    thoughts,
                    z["aux_scene"],
                )
            )
    return episodes


def _jitter_episode_frames(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    x = x.float().div(255.0)
    if not enabled:
        return x
    scale = torch.empty((1, 1, 1, 1), device=x.device).uniform_(0.93, 1.07)
    bias = torch.empty((1, 1, 1, 1), device=x.device).uniform_(-0.025, 0.025)
    noise = torch.randn_like(x) * 0.006
    return (x * scale + bias + noise).clamp(0.0, 1.0)


def forward_episode_batch(
    model: ReplicatedLumine2Policy,
    ep_batch: list[dict[str, Any]],
    device: torch.device,
    memory_mode: str,
    augment: bool,
    use_thinking: bool,
    teacher_force_thought_prob: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    multi_view = model.cfg.view_mode == "multi_view"
    d = model.cfg.d_model
    Ke = model.cfg.max_episodic
    Kr = model.cfg.max_recent

    f_cat = torch.cat([_jitter_episode_frames(ep["front"].to(device, non_blocking=True), augment) for ep in ep_batch], dim=0)
    w_cat = (
        torch.cat([_jitter_episode_frames(ep["wrist"].to(device, non_blocking=True), augment) for ep in ep_batch], dim=0)
        if multi_view
        else None
    )
    all_vis, all_kp_hat = model.encode_obs_frames(f_cat, w_cat)
    vis_splits = torch.split(all_vis, [ep["T"] for ep in ep_batch], dim=0)

    N = all_vis.shape[0]
    task_ids = torch.empty((N,), dtype=torch.long, device=device)
    ep_vis = torch.zeros((N, Ke, d), dtype=all_vis.dtype, device=device)
    ep_th = torch.zeros((N, Ke), dtype=torch.long, device=device)
    ep_act = torch.zeros((N, Ke, model.cfg.action_vec_dim), dtype=torch.float32, device=device)
    ep_mask = torch.zeros((N, Ke), dtype=torch.bool, device=device)

    rec_vis = torch.zeros((N, Kr, d), dtype=all_vis.dtype, device=device)
    rec_act = torch.zeros((N, Kr, model.cfg.action_vec_dim), dtype=torch.float32, device=device)
    rec_mask = torch.zeros((N, Kr), dtype=torch.bool, device=device)

    mouse_tgt = torch.cat([ep["mouse_norm"] for ep in ep_batch], dim=0).to(device, non_blocking=True)
    key_tgt = torch.cat([ep["key_mat"] for ep in ep_batch], dim=0).to(device, non_blocking=True)
    emit_tgt = torch.cat([ep["emit_thought"] for ep in ep_batch], dim=0).to(device, non_blocking=True)
    active_th = torch.cat([ep["active_thought_ids"] for ep in ep_batch], dim=0).to(device, non_blocking=True)
    aux_tgt = torch.cat([ep["aux_scene"] for ep in ep_batch], dim=0).to(device, non_blocking=True)

    offset = 0
    for ep, vis in zip(ep_batch, vis_splits):
        T = ep["T"]
        task_ids[offset : offset + T] = ep["task_id"]
        if memory_mode != "markov":
            ep_acts = ep["act_vecs"].to(device, non_blocking=True)
            th_np = ep["thought_ids"].numpy()
            for t in range(T):
                row = offset + t
                if memory_mode == "instant":
                    r_start = max(0, t - Kr)
                    r_len = t - r_start
                    if r_len > 0:
                        rec_vis[row, :r_len] = vis[r_start:t]
                        rec_act[row, :r_len] = ep_acts[r_start:t]
                        rec_mask[row, :r_len] = True
                else:
                    th_steps = [j for j in range(t) if th_np[j] > 0]
                    e_idx = th_steps[-Ke:]
                    if e_idx:
                        idx_t = torch.tensor(e_idx, dtype=torch.long, device=device)
                        e_len = len(e_idx)
                        ep_vis[row, :e_len] = vis[idx_t]
                        ep_th[row, :e_len] = ep["thought_ids"][e_idx].to(device, non_blocking=True)
                        ep_act[row, :e_len] = ep_acts[idx_t]
                        ep_mask[row, :e_len] = True
                    last_th = th_steps[-1] if th_steps else -1
                    r_start = max(last_th + 1, t - Kr)
                    r_len = t - r_start
                    if r_len > 0:
                        rec_vis[row, :r_len] = vis[r_start:t]
                        rec_act[row, :r_len] = ep_acts[r_start:t]
                        rec_mask[row, :r_len] = True
        offset += T

    if augment:
        if ep_mask.any():
            ep_act = ep_act * (1.0 - (torch.rand((N, Ke, 1), device=device) < 0.30).float())
        if rec_mask.any():
            rec_act = rec_act * (1.0 - (torch.rand((N, Kr, 1), device=device) < 0.30).float())

    th_arg = active_th if (teacher_force_thought_prob > 0.0 and random.random() < teacher_force_thought_prob) else None
    out = model.forward_from_embeddings(
        task_id=task_ids,
        cur_vis=all_vis,
        ep_vis=ep_vis,
        ep_thought=ep_th,
        ep_action=ep_act,
        ep_mask=ep_mask,
        rec_vis=rec_vis,
        rec_action=rec_act,
        rec_mask=rec_mask,
        active_thought_id=th_arg,
        use_thinking=use_thinking,
    )
    out["kp_hat"] = all_kp_hat
    return out, {
        "mouse_target": mouse_tgt,
        "key_target": key_tgt,
        "emit_target": emit_tgt,
        "active_thought": active_th,
        "aux_target": aux_tgt,
    }


def compute_losses(
    out: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    device: torch.device,
    enable_mouse: bool,
    train_thinking: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    mouse_tgt = targets["mouse_target"]
    key_tgt = targets["key_target"]
    emit_tgt = targets["emit_target"]
    th_tgt = targets["active_thought"]
    aux_tgt = targets["aux_target"]

    pos_w = torch.full((len(ACTIVE_KEYS),), 1.35, device=device)
    loss_key = F.binary_cross_entropy_with_logits(out["key_logits"], key_tgt, pos_weight=pos_w)
    loss_mouse = F.smooth_l1_loss(out["mouse_pred"], mouse_tgt, beta=0.10) if enable_mouse else torch.tensor(0.0, device=device)
    loss_aux = F.smooth_l1_loss(out["kp_hat"], aux_tgt, beta=0.02)

    if train_thinking:
        loss_emit = F.binary_cross_entropy_with_logits(out["think_logit"], emit_tgt)
        loss_th = F.cross_entropy(out["thought_logits"], th_tgt)
    else:
        loss_emit = torch.tensor(0.0, device=device)
        loss_th = torch.tensor(0.0, device=device)

    total = (
        loss_key
        + (2.5 * loss_mouse if enable_mouse else 0.0)
        + 22.0 * loss_aux
        + (0.30 * loss_emit + 0.55 * loss_th if train_thinking else 0.0)
    )

    with torch.no_grad():
        pred_k = (torch.sigmoid(out["key_logits"]) >= 0.5).float()
        tp = (pred_k * key_tgt).sum().item()
        fp = (pred_k * (1.0 - key_tgt)).sum().item()
        fn = ((1.0 - pred_k) * key_tgt).sum().item()
        f1 = (2 * tp) / max(1e-6, 2 * tp + fp + fn)
        m_mae = (out["mouse_pred"] - mouse_tgt).abs().mean().item() if enable_mouse else 0.0
        th_acc = (out["thought_logits"].argmax(dim=-1) == th_tgt).float().mean().item() if train_thinking else 0.0
        ee_mm = float((out["kp_hat"][:, :3] - aux_tgt[:, :3]).norm(dim=-1).mean().item() * 1000.0)

    return total, {
        "loss": float(total.item()),
        "key_f1": float(f1),
        "mouse_mae": float(m_mae),
        "thought_acc": float(th_acc),
        "ee_mm": ee_mm,
    }


def _dagger_collect_worker(args_tuple) -> list[dict[str, Any]]:
    """Collect interactive Train-Seed DAgger episodes (policy rollouts labeled by KBM oracle)."""
    ckpt_path_str, variant_name, task_name, seeds, beta = args_tuple
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["LP_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path_str, map_location=device, weights_only=False)
    cfg = ReplicatedLumine2Config(**ckpt["cfg"])
    cfg.pretrained_vision = False
    spec = VARIANT_SPECS[variant_name]
    model = ReplicatedLumine2Policy(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    env = SO101LumineEnv(
        task_name=task_name,
        control_mode=spec["control_mode"],
        enable_mouse=spec["enable_mouse"],
        view_mode=spec["view_mode"],
        render_width=cfg.img_w,
        render_height=cfg.img_h,
        hud_overlay=False,
    )
    oracle = SO101KBMOracle(env, include_thoughts=True)
    task_id_t = torch.tensor([TASK_TO_IDX[task_name]], dtype=torch.long, device=device)
    packed_eps = []

    with torch.no_grad():
        for seed in seeds:
            rng = np.random.default_rng(seed * 31337 + 5)
            obs, info = env.reset(seed=seed, render=True)
            oracle.reset()

            fronts, wrists, auxs, mouses, ks_list, thoughts = [], [], [], [], [], []
            ep_vis_l, ep_th_l, ep_act_l, rec_vis_l, rec_act_l = [], [], [], [], []
            last_emitted_th = -1

            for step in range(env.max_obs_steps):
                fronts.append(obs["front"])
                wrists.append(obs["wrist"] if obs["wrist"] is not None else np.zeros_like(obs["front"]))
                ee = env.emulator.current_ee_pos()
                auxs.append(
                    np.concatenate(
                        [
                            ee,
                            [env.emulator.current_gripper_opening() / 100.0],
                            env.body_pos("red_cube"),
                            env.body_pos("blue_cube"),
                            env.body_pos("yellow_cube"),
                            env.body_pos("box"),
                        ]
                    ).astype(np.float32)
                )

                # Always query expert KBM label at current visited state!
                or_raw, meta = oracle.act()
                mouses.append([int(meta["dx"]), int(meta["dy"]), int(meta["wheel"])])
                ks_list.append(meta["key_slices"])
                thoughts.append(meta.get("thought", ""))

                # Roll out student policy with prob (1 - beta), oracle with prob beta
                f_t = torch.from_numpy(np.transpose(obs["front"], (2, 0, 1))).unsqueeze(0).to(device)
                w_t = (
                    torch.from_numpy(np.transpose(obs["wrist"], (2, 0, 1))).unsqueeze(0).to(device)
                    if cfg.view_mode == "multi_view"
                    else None
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    cur_vis, _ = model.encode_obs_frames(f_t, w_t)
                    d, Ke, Kr = cfg.d_model, cfg.max_episodic, cfg.max_recent
                    ep_vis = torch.zeros((1, Ke, d), device=device, dtype=cur_vis.dtype)
                    ep_th = torch.zeros((1, Ke), dtype=torch.long, device=device)
                    ep_act = torch.zeros((1, Ke, cfg.action_vec_dim), device=device)
                    ep_mask = torch.zeros((1, Ke), dtype=torch.bool, device=device)
                    for k, (ev, eth, ea) in enumerate(zip(ep_vis_l[-Ke:], ep_th_l[-Ke:], ep_act_l[-Ke:])):
                        ep_vis[0, k] = ev; ep_th[0, k] = eth; ep_act[0, k] = torch.from_numpy(ea).to(device); ep_mask[0, k] = True
                    rec_vis = torch.zeros((1, Kr, d), device=device, dtype=cur_vis.dtype)
                    rec_act = torch.zeros((1, Kr, cfg.action_vec_dim), device=device)
                    rec_mask = torch.zeros((1, Kr), dtype=torch.bool, device=device)
                    for k, (rv, ra) in enumerate(zip(rec_vis_l[-Kr:], rec_act_l[-Kr:])):
                        rec_vis[0, k] = rv; rec_act[0, k] = torch.from_numpy(ra).to(device); rec_mask[0, k] = True
                    out = model.forward_from_embeddings(
                        task_id_t, cur_vis, ep_vis, ep_th, ep_act, ep_mask, rec_vis, rec_act, rec_mask,
                        active_thought_id=None, use_thinking=False,
                    )

                pol_raw, _, pol_vec = decode_predictions_to_lumine2_string(
                    out["mouse_pred"][0].float().cpu().numpy(),
                    torch.sigmoid(out["key_logits"][0]).float().cpu().numpy(),
                    0.0, 0, enable_mouse=cfg.enable_mouse, allow_thought=False,
                )
                use_oracle = rng.random() < beta
                exec_raw = or_raw if use_oracle else pol_raw
                exec_vec = encode_action_to_vector([meta["dx"], meta["dy"], meta["wheel"]], meta["key_slices"]) if use_oracle else pol_vec

                obs, _, term, trunc, info = env.step_lumine2_string(exec_raw, render=True)
                rec_vis_l.append(cur_vis[0].detach())
                rec_act_l.append(exec_vec)
                if term or trunc:
                    break

            # Keep informative DAgger trajectories (all steps where recovery occurred)
            packed_eps.append(
                dict(
                    tname=task_name,
                    front=np.stack(fronts).astype(np.uint8),
                    wrist=np.stack(wrists).astype(np.uint8),
                    mouse=np.asarray(mouses, dtype=np.int16),
                    ks_list=ks_list,
                    thoughts=thoughts,
                    aux_scene=np.stack(auxs).astype(np.float32),
                )
            )
    env.close()
    return packed_eps


def collect_dagger_episodes(ckpt_path: Path, variant_name: str, dagger_seeds: list[int], beta: float = 0.35) -> list[dict[str, Any]]:
    ctx = mp.get_context("spawn")
    jobs = []
    for tname in TASK_NAMES:
        splits = [list(c) for c in np.array_split(dagger_seeds, 2) if len(c) > 0]
        for sub in splits:
            jobs.append((str(ckpt_path), variant_name, tname, [int(s) for s in sub], beta))
    raw_eps = []
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
        for res in pool.map(_dagger_collect_worker, jobs):
            raw_eps.extend(res)
    return [
        _pack_episode(r["tname"], r["front"], r["wrist"], r["mouse"], r["ks_list"], r["thoughts"], r["aux_scene"])
        for r in raw_eps
    ]


def classify_failure_mode(task_name: str, info: dict[str, Any], max_cube_z: float) -> str:
    if info["is_success"]:
        return "SUCCESS"
    if task_name in ("multi_pick_place", "arrange_line"):
        done_count = info.get("cubes_in_box", info.get("pads_matched", 0))
        if done_count >= 1:
            return "PARTIAL_MULTI_STAGE"
    if max_cube_z < 0.030:
        return "MISSED_GRASP"
    if task_name == "pick_place_red" and info.get("red_to_box_m", 1.0) < 0.065:
        return "IMPRECISE_PLACEMENT"
    if task_name == "stack_blocks" and info.get("stack_xy_err_m", 1.0) < 0.045:
        return "IMPRECISE_PLACEMENT"
    return "DROPPED_IN_TRANSIT"


def _eval_single_task_worker(args_tuple: tuple[str, str, str, list[int]]) -> list[dict[str, Any]]:
    ckpt_path_str, variant_name, task_name, seeds = args_tuple
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["LP_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path_str, map_location=device, weights_only=False)
    cfg = ReplicatedLumine2Config(**ckpt["cfg"])
    cfg.pretrained_vision = False
    spec = VARIANT_SPECS[variant_name]
    model = ReplicatedLumine2Policy(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    env = SO101LumineEnv(
        task_name=task_name,
        control_mode=spec["control_mode"],
        enable_mouse=spec["enable_mouse"],
        view_mode=spec["view_mode"],
        render_width=cfg.img_w,
        render_height=cfg.img_h,
        hud_overlay=False,
    )
    task_id_t = torch.tensor([TASK_TO_IDX[task_name]], dtype=torch.long, device=device)
    episode_logs: list[dict[str, Any]] = []

    with torch.no_grad():
        for seed in seeds:
            obs, info = env.reset(seed=seed, render=True)
            ep_vis_list: list[torch.Tensor] = []
            ep_th_list: list[int] = []
            ep_act_list: list[np.ndarray] = []
            rec_vis_list: list[torch.Tensor] = []
            rec_act_list: list[np.ndarray] = []

            n_thoughts = 0
            sawtooth_resets = 0
            last_emitted_th = -1
            latencies_ms = []
            ee_errs_mm = []
            max_cube_z = 0.0

            for step in range(env.max_obs_steps):
                t0 = time.perf_counter()
                f_t = torch.from_numpy(np.transpose(obs["front"], (2, 0, 1))).unsqueeze(0).to(device)
                w_t = (
                    torch.from_numpy(np.transpose(obs["wrist"], (2, 0, 1))).unsqueeze(0).to(device)
                    if cfg.view_mode == "multi_view"
                    else None
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    cur_vis, kp_hat = model.encode_obs_frames(f_t, w_t)
                    d, Ke, Kr = cfg.d_model, cfg.max_episodic, cfg.max_recent
                    ep_vis = torch.zeros((1, Ke, d), device=device, dtype=cur_vis.dtype)
                    ep_th = torch.zeros((1, Ke), dtype=torch.long, device=device)
                    ep_act = torch.zeros((1, Ke, cfg.action_vec_dim), dtype=torch.float32, device=device)
                    ep_mask = torch.zeros((1, Ke), dtype=torch.bool, device=device)
                    for k, (ev, eth, ea) in enumerate(zip(ep_vis_list[-Ke:], ep_th_list[-Ke:], ep_act_list[-Ke:])):
                        ep_vis[0, k] = ev; ep_th[0, k] = eth; ep_act[0, k] = torch.from_numpy(ea).to(device); ep_mask[0, k] = True

                    rec_vis = torch.zeros((1, Kr, d), device=device, dtype=cur_vis.dtype)
                    rec_act = torch.zeros((1, Kr, cfg.action_vec_dim), dtype=torch.float32, device=device)
                    rec_mask = torch.zeros((1, Kr), dtype=torch.bool, device=device)
                    for k, (rv, ra) in enumerate(zip(rec_vis_list[-Kr:], rec_act_list[-Kr:])):
                        rec_vis[0, k] = rv; rec_act[0, k] = torch.from_numpy(ra).to(device); rec_mask[0, k] = True

                    out = model.forward_from_embeddings(
                        task_id=task_id_t,
                        cur_vis=cur_vis,
                        ep_vis=ep_vis,
                        ep_thought=ep_th,
                        ep_action=ep_act,
                        ep_mask=ep_mask,
                        rec_vis=rec_vis,
                        rec_action=rec_act,
                        rec_mask=rec_mask,
                        active_thought_id=None,
                        use_thinking=(cfg.memory_mode == "sash"),
                    )

                kp_np = kp_hat[0].float().cpu().numpy()
                ee_errs_mm.append(float(np.linalg.norm(kp_np[:3] - env.emulator.current_ee_pos()) * 1000.0))
                mouse_np = out["mouse_pred"][0].float().cpu().numpy()
                key_probs = torch.sigmoid(out["key_logits"][0]).float().cpu().numpy()
                emit_prob = float(torch.sigmoid(out["think_logit"][0]).item())
                th_id = int(out["thought_logits"][0].argmax().item())

                fire_thought = (cfg.memory_mode == "sash") and (
                    th_id > 0 and th_id != last_emitted_th and (emit_prob >= 0.35 or step == 0)
                )
                raw_str, thought_str, act_vec = decode_predictions_to_lumine2_string(
                    mouse_np,
                    key_probs,
                    emit_thought_prob=1.0 if fire_thought else 0.0,
                    thought_id=th_id,
                    enable_mouse=cfg.enable_mouse,
                    allow_thought=(cfg.memory_mode == "sash"),
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                obs, prog, terminated, truncated, info = env.step_lumine2_string(raw_str, render=True)
                for cname in env.spec.cube_order:
                    max_cube_z = max(max_cube_z, float(env.body_pos(cname)[2]))

                if cfg.memory_mode == "sash":
                    if thought_str:
                        n_thoughts += 1
                        sawtooth_resets += 1
                        last_emitted_th = th_id
                        ep_vis_list.append(cur_vis[0].detach())
                        ep_th_list.append(th_id)
                        ep_act_list.append(act_vec)
                        rec_vis_list.clear()
                        rec_act_list.clear()
                    else:
                        rec_vis_list.append(cur_vis[0].detach())
                        rec_act_list.append(act_vec)
                elif cfg.memory_mode == "instant":
                    rec_vis_list.append(cur_vis[0].detach())
                    rec_act_list.append(act_vec)

                if terminated or truncated:
                    break

            fmode = classify_failure_mode(task_name, info, max_cube_z)
            episode_logs.append(
                {
                    "variant": variant_name,
                    "task": task_name,
                    "seed": int(seed),
                    "is_success": int(info["is_success"]),
                    "progress": float(info["progress"]),
                    "obs_steps": int(info["obs_step"]),
                    "n_thoughts": int(n_thoughts),
                    "sawtooth_resets": int(sawtooth_resets),
                    "parse_errors": int(env.parse_errors),
                    "parse_valid_rate": float(1.0 - env.parse_errors / max(1, int(info["obs_step"]))),
                    "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
                    "unseen_ee_loc_mm": float(np.mean(ee_errs_mm)) if ee_errs_mm else 0.0,
                    "failure_mode": fmode,
                }
            )
    env.close()
    return episode_logs


def evaluate_replicated_policy(ckpt_path: Path, variant_name: str, seeds: list[int]) -> list[dict[str, Any]]:
    ctx = mp.get_context("spawn")
    chunk_counts = {"pick_place_red": 1, "stack_blocks": 1, "multi_pick_place": 2, "arrange_line": 4}
    tasks_args = []
    for tname in TASK_NAMES:
        splits = [list(c) for c in np.array_split(seeds, chunk_counts[tname]) if len(c) > 0]
        for sub in splits:
            tasks_args.append((str(ckpt_path), variant_name, tname, [int(s) for s in sub]))
    episode_logs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
        for res in pool.map(_eval_single_task_worker, tasks_args):
            episode_logs.extend(res)
    episode_logs.sort(key=lambda r: (TASK_NAMES.index(r["task"]), r["seed"]))
    return episode_logs


async def train_variant(
    variant_name: str,
    data_root: Path,
    ckpt_dir: Path,
    epochs_stage1: int,
    epochs_stage2: int,
    ep_batch_size: int,
    lr: float,
    dagger_seeds_per_task: int,
    seed: int,
    history_table,
) -> Path:
    spec = VARIANT_SPECS[variant_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    train_eps = load_episodes(data_root, spec["dataset_variant"], "train")
    val_eps = load_episodes(data_root, spec["dataset_variant"], "val")
    print(
        f"\n=== Training {variant_name} | train_eps={len(train_eps)} val_eps={len(val_eps)} "
        f"mode={spec['memory_mode']} view={spec['view_mode']} mouse={spec['enable_mouse']} ===",
        flush=True,
    )

    cfg = ReplicatedLumine2Config(
        view_mode=spec["view_mode"],
        memory_mode=spec["memory_mode"],
        enable_mouse=spec["enable_mouse"],
    )
    model = ReplicatedLumine2Policy(cfg).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage1_path = ckpt_dir / f"{variant_name}_stage1.pt"
    best_path = ckpt_dir / f"{variant_name}_best.pt"
    global_epoch = 0

    async def run_stage(stage_name: str, n_epochs: int, stage_mem_mode: str, train_thinking: bool, stage_lr: float, eps_pool: list, save_path: Path):
        nonlocal global_epoch
        model.cfg.memory_mode = stage_mem_mode
        optimizer = torch.optim.AdamW(model.parameters(), lr=stage_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs), eta_min=stage_lr * 0.05)
        best_val = float("inf")

        for ep in range(1, n_epochs + 1):
            global_epoch += 1
            model.train()
            order = list(range(len(eps_pool)))
            random.shuffle(order)
            tr_stats = []
            tf_prob = max(0.0, 0.45 * (1.0 - ep / max(1, n_epochs))) if train_thinking else 0.0

            for start in range(0, len(order), ep_batch_size):
                batch_eps = [eps_pool[i] for i in order[start : start + ep_batch_size]]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out, tgts = forward_episode_batch(
                        model, batch_eps, device, stage_mem_mode, augment=True, use_thinking=train_thinking, teacher_force_thought_prob=tf_prob
                    )
                    loss, m = compute_losses(out, tgts, device, cfg.enable_mouse, train_thinking)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()
                tr_stats.append(m)
            scheduler.step()

            model.eval()
            va_stats = []
            with torch.no_grad():
                for start in range(0, len(val_eps), ep_batch_size):
                    batch_eps = val_eps[start : start + ep_batch_size]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out, tgts = forward_episode_batch(
                            model, batch_eps, device, stage_mem_mode, augment=False, use_thinking=train_thinking, teacher_force_thought_prob=0.0
                        )
                        _, m = compute_losses(out, tgts, device, cfg.enable_mouse, train_thinking)
                    va_stats.append(m)

            tr_loss = float(np.mean([s["loss"] for s in tr_stats]))
            va_loss = float(np.mean([s["loss"] for s in va_stats]))
            va_f1 = float(np.mean([s["key_f1"] for s in va_stats]))
            va_mae = float(np.mean([s["mouse_mae"] for s in va_stats]))
            va_th = float(np.mean([s["thought_acc"] for s in va_stats]))
            va_ee = float(np.mean([s["ee_mm"] for s in va_stats]))

            if va_loss < best_val:
                best_val = va_loss
                save_cfg = dict(cfg.__dict__)
                save_cfg["memory_mode"] = spec["memory_mode"]
                torch.save({"cfg": save_cfg, "state_dict": model.state_dict(), "val_loss": va_loss, "epoch": global_epoch}, save_path)

            await history_table.write(
                [
                    {
                        "variant": variant_name,
                        "stage": stage_name,
                        "epoch": int(global_epoch),
                        "train_loss": tr_loss,
                        "val_loss": va_loss,
                        "val_key_f1": va_f1,
                        "val_mouse_mae": va_mae,
                        "val_thought_acc": va_th,
                    }
                ]
            )
            if ep == 1 or ep % 10 == 0 or ep == n_epochs:
                print(
                    f"  [{variant_name:23s} | {stage_name:18s} | ep {global_epoch:2d}] "
                    f"tr={tr_loss:.3f} va={va_loss:.3f} f1={va_f1:.3f} m_mae={va_mae:.4f} th={va_th:.3f} ee={va_ee:.1f}mm",
                    flush=True,
                )

    # Stage 1: Instant / Base BC pretraining
    s1_mode = "instant" if spec["two_stage"] else spec["memory_mode"]
    await run_stage("stage1_bc", epochs_stage1, s1_mode, False, lr, train_eps, stage1_path)

    # Interactive Train-Seed DAgger round (strictly disjoint train seeds 200.., NEVER touches val 500+ or test 1000+)
    if dagger_seeds_per_task > 0:
        t_dg = time.perf_counter()
        dagger_seeds = list(range(200, 200 + dagger_seeds_per_task))
        dagger_eps = collect_dagger_episodes(stage1_path, variant_name, dagger_seeds, beta=0.35)
        print(f"  [DAgger] Collected {len(dagger_eps)} recovery rollouts on train seeds 200..{200+dagger_seeds_per_task-1} in {time.perf_counter()-t_dg:.1f}s", flush=True)
        combined_eps = train_eps + dagger_eps
    else:
        combined_eps = train_eps

    # Stage 2: SASH Adaptive Thinking (or matched Stage 2 continuation for Instant/Markov)
    s2_name = "stage2_sash_think" if spec["two_stage"] else "stage2_dagger_ft"
    await run_stage(s2_name, epochs_stage2, spec["memory_mode"], spec["two_stage"], lr * 0.55, combined_eps, best_path)
    await history_table.flush()
    return best_path


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=list(VARIANT_SPECS.keys()))
    parser.add_argument("--data-root", type=str, default="data/so101_kbm_demos_v2")
    parser.add_argument("--ckpt-dir", type=str, default="artifacts/checkpoints_v2")
    parser.add_argument("--eval-dir", type=str, default="artifacts/evals")
    parser.add_argument("--epochs-stage1", type=int, default=35)
    parser.add_argument("--epochs-stage2", type=int, default=35)
    parser.add_argument("--ep-batch-size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--dagger-seeds", type=int, default=16)
    parser.add_argument("--n-eval-seeds", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    history_table = qualia.table(
        "replicated-lumine2-training",
        title="Training and validation curves for replicated Lumine 2 SO-101 models",
        replace_own=(not args.resume),
    )

    test_seeds = list(range(1000, 1000 + args.n_eval_seeds))
    for v in args.variants:
        ckpt_path = ckpt_dir / f"{v}_best.pt"
        out_file = eval_dir / f"{v}_episodes.json"
        if not (args.resume and ckpt_path.is_file()):
            t0 = time.perf_counter()
            ckpt_path = await train_variant(
                v, data_root, ckpt_dir, args.epochs_stage1, args.epochs_stage2,
                args.ep_batch_size, args.lr, args.dagger_seeds, 42, history_table,
            )
            print(f"Finished training {v} in {time.perf_counter() - t0:.1f}s -> {ckpt_path}", flush=True)

        if args.resume and out_file.is_file():
            print(f"Reusing existing eval {out_file}", flush=True)
            continue

        print(f"\n>>> Closed-loop evaluation of {v} on {len(test_seeds)} held-out seeds x 4 tasks...", flush=True)
        t_ev = time.perf_counter()
        ep_logs = evaluate_replicated_policy(ckpt_path, v, test_seeds)
        out_file.write_text(json.dumps(ep_logs, indent=2), encoding="utf-8")

        for tname in TASK_NAMES:
            sub = [r for r in ep_logs if r["task"] == tname]
            sr = np.mean([r["is_success"] for r in sub]) * 100
            prog = np.mean([r["progress"] for r in sub])
            steps = np.mean([r["obs_steps"] for r in sub])
            ths = np.mean([r["n_thoughts"] for r in sub])
            ee_mm = np.mean([r["unseen_ee_loc_mm"] for r in sub])
            print(f"  [{v:23s} | {tname:16s}] SR={sr:5.1f}% prog={prog:.3f} steps={steps:5.1f} th={ths:4.1f} ee_err={ee_mm:4.1f}mm", flush=True)
        overall_sr = np.mean([r["is_success"] for r in ep_logs]) * 100
        print(f"  --> {v} OVERALL SR={overall_sr:.1f}% ({time.perf_counter() - t_ev:.1f}s)", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

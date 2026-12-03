"""Render a publication-grade closed-loop rollout filmstrip of Replicated Lumine 2 SASH on unseen held-out seeds.

Shows dual-view raw pixel inputs (front + wrist) alongside the model's emitted Adaptive Thinking
subtask thoughts and 30 Hz Lumine 2 KBM strings across key manipulation stages (approach, descend,
grasp, lift, transport, place). Runs on CPU so it never contends with GPU jobs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "osmesa"
os.environ["LP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import qualia

from lumine_so101.replicated_model import (
    TASK_TO_IDX,
    ReplicatedLumine2Config,
    ReplicatedLumine2Policy,
    decode_predictions_to_lumine2_string,
)
from lumine_so101.tasks import SO101LumineEnv


def capture_successful_rollout(ckpt_path: str, task_name: str, candidate_seeds: list[int]) -> list[dict]:
    device = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ReplicatedLumine2Config(**ckpt["cfg"])
    cfg.pretrained_vision = False
    model = ReplicatedLumine2Policy(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    env = SO101LumineEnv(
        task_name=task_name,
        control_mode="cartesian_ik",
        enable_mouse=True,
        view_mode="multi_view",
        render_width=160,
        render_height=120,
        hud_overlay=False,
    )
    task_id_t = torch.tensor([TASK_TO_IDX[task_name]], dtype=torch.long)

    with torch.no_grad():
        for seed in candidate_seeds:
            obs, info = env.reset(seed=seed, render=True)
            ep_vis_l, ep_th_l, ep_act_l, rec_vis_l, rec_act_l = [], [], [], [], []
            last_th = -1
            trace = []
            for step in range(env.max_obs_steps):
                f_t = torch.from_numpy(np.transpose(obs["front"], (2, 0, 1))).unsqueeze(0)
                w_t = torch.from_numpy(np.transpose(obs["wrist"], (2, 0, 1))).unsqueeze(0)
                cur_vis, _ = model.encode_obs_frames(f_t, w_t)
                d, Ke, Kr = cfg.d_model, cfg.max_episodic, cfg.max_recent
                ep_vis = torch.zeros((1, Ke, d))
                ep_th = torch.zeros((1, Ke), dtype=torch.long)
                ep_act = torch.zeros((1, Ke, cfg.action_vec_dim))
                ep_mask = torch.zeros((1, Ke), dtype=torch.bool)
                for k, (ev, eth, ea) in enumerate(zip(ep_vis_l[-Ke:], ep_th_l[-Ke:], ep_act_l[-Ke:])):
                    ep_vis[0, k] = ev; ep_th[0, k] = eth; ep_act[0, k] = torch.from_numpy(ea); ep_mask[0, k] = True
                rec_vis = torch.zeros((1, Kr, d))
                rec_act = torch.zeros((1, Kr, cfg.action_vec_dim))
                rec_mask = torch.zeros((1, Kr), dtype=torch.bool)
                for k, (rv, ra) in enumerate(zip(rec_vis_l[-Kr:], rec_act_l[-Kr:])):
                    rec_vis[0, k] = rv; rec_act[0, k] = torch.from_numpy(ra); rec_mask[0, k] = True
                out = model.forward_from_embeddings(
                    task_id_t, cur_vis, ep_vis, ep_th, ep_act, ep_mask, rec_vis, rec_act, rec_mask,
                    active_thought_id=None, use_thinking=True,
                )
                m_np = out["mouse_pred"][0].numpy()
                kp = torch.sigmoid(out["key_logits"][0]).numpy()
                ep_p = float(torch.sigmoid(out["think_logit"][0]).item())
                th_id = int(out["thought_logits"][0].argmax().item())
                fire = th_id > 0 and th_id != last_th and (ep_p >= 0.35 or step == 0)
                raw, th, avec = decode_predictions_to_lumine2_string(
                    m_np, kp, 1.0 if fire else 0.0, th_id, enable_mouse=True, allow_thought=True,
                )
                # Extract compact action tag for display
                act_part = raw.split("<|action_start|>")[-1].replace("<|action_end|>", "")
                parts = act_part.split("<|action_sep|>")
                m_hdr = parts[0].strip()
                k0 = parts[1].strip() if len(parts) > 1 else ""
                trace.append(
                    {
                        "seed": seed,
                        "step": step,
                        "front": obs["front"].copy(),
                        "wrist": obs["wrist"].copy(),
                        "thought": th,
                        "mouse": m_hdr,
                        "keys": k0 if k0 else "idle",
                        "progress": float(info["progress"]),
                    }
                )
                obs, prog, term, trunc, info = env.step_lumine2_string(raw, render=True)
                if th:
                    last_th = th_id
                    ep_vis_l.append(cur_vis[0]); ep_th_l.append(th_id); ep_act_l.append(avec)
                    rec_vis_l.clear(); rec_act_l.clear()
                else:
                    rec_vis_l.append(cur_vis[0]); rec_act_l.append(avec)
                if term or trunc:
                    # Append terminal frame
                    trace.append(
                        {
                            "seed": seed,
                            "step": step + 1,
                            "front": obs["front"].copy(),
                            "wrist": obs["wrist"].copy(),
                            "thought": "SUCCESS — Task complete!",
                            "mouse": "0 0 0",
                            "keys": "DONE",
                            "progress": float(info["progress"]),
                        }
                    )
                    break
            if info["is_success"]:
                env.close()
                return trace
    env.close()
    return []


def main() -> None:
    import json
    eps = json.loads(Path("artifacts/evals/replicated_lumine2_sash_episodes.json").read_text())
    p_wins = sorted([r for r in eps if r["task"] == "pick_place_red" and r["is_success"]], key=lambda r: r["obs_steps"])
    s_wins = sorted([r for r in eps if r["task"] == "stack_blocks" and r["is_success"]], key=lambda r: r["obs_steps"])
    ckpt = "artifacts/checkpoints_v2/replicated_lumine2_sash_best.pt"
    p_trace = capture_successful_rollout(ckpt, "pick_place_red", [r["seed"] for r in p_wins[:3]])
    s_trace = capture_successful_rollout(ckpt, "stack_blocks", [r["seed"] for r in s_wins[:3]])
    assert p_trace and s_trace, "Expected at least one successful unseen seed per task"

    def pick_keyframes(tr: list[dict], n: int = 6) -> list[dict]:
        idxs = np.linspace(0, len(tr) - 1, n).round().astype(int)
        return [tr[i] for i in idxs]

    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 6, figsize=(13.5, 5.2), constrained_layout=True)
    rows_data = [
        (f"Pick & Place Red (Unseen Test Seed {p_trace[0]['seed']}, {len(p_trace)-1} steps)", pick_keyframes(p_trace, 6)),
        (f"Block Stacking (Unseen Test Seed {s_trace[0]['seed']}, {len(s_trace)-1} steps)", pick_keyframes(s_trace, 6)),
    ]

    for r_idx, (row_title, kfs) in enumerate(rows_data):
        for c_idx, kf in enumerate(kfs):
            ax = axes[r_idx, c_idx]
            # Stack front (top) and wrist (bottom) cleanly with a 2px dark divider
            div = np.full((3, kf["front"].shape[1], 3), 30, dtype=np.uint8)
            panel = np.concatenate([kf["front"], div, kf["wrist"]], axis=0)
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#475569")
                sp.set_linewidth(0.8)
            step_lbl = f"t={kf['step']} ({kf['progress']*100:.0f}%)"
            ax.set_title(step_lbl, fontsize=8.8, fontweight="bold", pad=3)
            th_short = (kf["thought"][:34] + "...") if len(kf["thought"]) > 36 else kf["thought"]
            k_txt = f"M:[{kf['mouse']}] K:{kf['keys']}"
            lbl_bottom = f"{k_txt}\n{th_short}" if th_short else k_txt
            ax.set_xlabel(lbl_bottom, fontsize=7.0, labelpad=3)
            if c_idx == 0:
                ax.set_ylabel(f"{row_title.split(' (')[0]}\nFront / Wrist", fontsize=8.4, fontweight="bold")

    fig.suptitle(
        "Closed-Loop Pure-Pixel Rollouts: Replicated Lumine 2 (SASH) Emitting Thoughts & 30 Hz KBM Actions on Unseen Test Seeds",
        fontsize=10.6,
        fontweight="bold",
    )
    qualia.save_figure(fig, fig_dir / "fig5_closed_loop_rollout_filmstrip.svg")
    fig.savefig(fig_dir / "fig5_closed_loop_rollout_filmstrip.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved rollout filmstrip (pick_place seed={p_trace[0]['seed']}, stack_blocks seed={s_trace[0]['seed']})", flush=True)


if __name__ == "__main__":
    main()

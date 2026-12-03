"""Fast chunked SO-101 MuJoCo KBM demonstration collector (10 parallel workers, ~3 min total).

Saves compact uint8 compressed episodes with:
- Dual-view RGB frames (front + wrist, 120x160 uint8)
- Exact Lumine 2 30 Hz wire-format strings + mouse headers + 6x12 key slices + sparse subtask thoughts
- Training-only auxiliary 16-D scene geometry (`aux_scene`: ee_pos, gripper, red/blue/yellow cubes, box)
  used solely to supervise visual encoder spatial grounding during training (never given at test time).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["MUJOCO_GL"] = "osmesa"
os.environ["LP_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from tqdm import tqdm
import qualia


def _collect_chunk(args_tuple) -> dict:
    variant_dir, control_mode, enable_mouse, task_name, seeds, render_w, render_h, out_dir, noise_std = args_tuple
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["LP_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    from lumine_so101.oracle import SO101KBMOracle
    from lumine_so101.tasks import SO101LumineEnv

    env = SO101LumineEnv(
        task_name=task_name,
        control_mode=control_mode,
        enable_mouse=enable_mouse,
        view_mode="multi_view",
        render_width=render_w,
        render_height=render_h,
        hud_overlay=False,
    )
    oracle = SO101KBMOracle(env, include_thoughts=True, action_noise_std=noise_std)
    task_out = Path(out_dir) / variant_dir / task_name
    task_out.mkdir(parents=True, exist_ok=True)

    n_attempted, n_saved, total_steps, total_thoughts = 0, 0, 0, 0
    for seed in seeds:
        n_attempted += 1
        ep_rng = np.random.default_rng(seed * 7919 + 13)
        obs, info = env.reset(seed=seed, render=True)
        oracle.reset()

        fronts, wrists, joints, ee_positions, aux_scenes = [], [], [], [], []
        raw_actions, thoughts, phases, goal_indices, mouse_headers, key_slices_list = [], [], [], [], [], []

        for _ in range(env.max_obs_steps):
            fronts.append(obs["front"])
            wrists.append(obs["wrist"])
            joints.append(obs["joint_state"])
            ee = env.emulator.current_ee_pos()
            ee_positions.append(ee.astype(np.float32))
            aux = np.concatenate(
                [
                    ee,
                    [env.emulator.current_gripper_opening() / 100.0],
                    env.body_pos("red_cube"),
                    env.body_pos("blue_cube"),
                    env.body_pos("yellow_cube"),
                    env.body_pos("box"),
                ]
            ).astype(np.float32)  # 16-D
            aux_scenes.append(aux)

            raw, meta = oracle.act(rng=ep_rng)
            raw_actions.append(raw)
            thoughts.append(meta.get("thought", ""))
            phases.append(meta.get("phase", "DONE"))
            goal_indices.append(int(meta.get("goal_idx", 0)))
            mouse_headers.append([int(meta["dx"]), int(meta["dy"]), int(meta["wheel"])])
            key_slices_list.append(meta["key_slices"])

            obs, _, terminated, truncated, info = env.step_lumine2_string(raw, render=True)
            if terminated or truncated:
                break

        if info["is_success"]:
            ep_path = task_out / f"seed_{seed:04d}.npz"
            np.savez_compressed(
                ep_path,
                front=np.stack(fronts, axis=0).astype(np.uint8),
                wrist=np.stack(wrists, axis=0).astype(np.uint8),
                joint_state=np.stack(joints, axis=0).astype(np.float32),
                ee_pos=np.stack(ee_positions, axis=0).astype(np.float32),
                aux_scene=np.stack(aux_scenes, axis=0).astype(np.float32),
                mouse_headers=np.asarray(mouse_headers, dtype=np.int16),
                goal_indices=np.asarray(goal_indices, dtype=np.int8),
                raw_actions=np.asarray(raw_actions, dtype=object),
                thoughts=np.asarray(thoughts, dtype=object),
                phases=np.asarray(phases, dtype=object),
                key_slices_json=np.asarray([json.dumps(ks) for ks in key_slices_list], dtype=object),
            )
            n_saved += 1
            total_steps += len(raw_actions)
            total_thoughts += sum(1 for t in thoughts if t)

    env.close()
    base_var, split = variant_dir.split("/")
    return {
        "base_variant": base_var,
        "split": split,
        "task": task_name,
        "attempted": n_attempted,
        "saved": n_saved,
        "total_steps": total_steps,
        "total_thoughts": total_thoughts,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/so101_kbm_demos_v2")
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--n-val", type=int, default=14)
    parser.add_argument("--render-w", type=int, default=160)
    parser.add_argument("--render-h", type=int, default=120)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    from lumine_so101.tasks import TASK_SPECS

    variants = [
        ("cartesian_ik_mouse", "cartesian_ik", True, 0.0012),
        ("cartesian_ik_kb_only", "cartesian_ik", False, 0.0010),
        ("joint_space_mouse", "joint_space", True, 0.0),
    ]

    chunk_jobs = []
    for var_name, ctrl_mode, en_mouse, noise_std in variants:
        for task_name in TASK_SPECS:
            n_cand = int(args.n_train * 1.25)
            if task_name == "arrange_line" and ctrl_mode == "joint_space":
                n_cand = int(args.n_train * 1.65)
            train_seeds = list(range(0, n_cand))
            val_seeds = list(range(500, 500 + int(args.n_val * 1.3)))
            # Split into small 10-seed chunks so all 10 CPU cores stay 100% load-balanced!
            for s0 in range(0, len(train_seeds), 10):
                chunk_jobs.append((f"{var_name}/train", ctrl_mode, en_mouse, task_name, train_seeds[s0 : s0 + 10], args.render_w, args.render_h, args.out_dir, noise_std))
            chunk_jobs.append((f"{var_name}/val", ctrl_mode, en_mouse, task_name, val_seeds, args.render_w, args.render_h, args.out_dir, 0.0))

    t0 = time.perf_counter()
    agg: dict[tuple[str, str, str], dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in tqdm(pool.map(_collect_chunk, chunk_jobs), total=len(chunk_jobs), desc="Collecting KBM chunks"):
            key = (res["base_variant"], res["split"], res["task"])
            if key not in agg:
                agg[key] = dict(res)
            else:
                for col in ("attempted", "saved", "total_steps", "total_thoughts"):
                    agg[key][col] += res[col]

    table_rows, row_ids = [], []
    total_ep = 0
    for (v, sp, t), r in sorted(agg.items()):
        total_ep += r["saved"]
        sr = r["saved"] / max(1, r["attempted"])
        print(f"  [{v:20s} | {sp:5s} | {t:16s}] saved={r['saved']:3d}/{r['attempted']:3d} steps={r['total_steps']:5d} thoughts={r['total_thoughts']:4d}", flush=True)
        table_rows.append(
            {
                "variant": v,
                "split": sp,
                "task": t,
                "attempted_episodes": int(r["attempted"]),
                "saved_episodes": int(r["saved"]),
                "oracle_yield": float(sr),
                "total_5hz_steps": int(r["total_steps"]),
                "total_30hz_slices": int(r["total_steps"] * 6),
                "total_thoughts": int(r["total_thoughts"]),
                "thought_rate": float(r["total_thoughts"] / max(1, r["total_steps"])),
            }
        )
        row_ids.append(f"{v}:{sp}:{t}")

    table = qualia.table(
        "so101-kbm-demo-dataset",
        title="SO-101 Lumine 2 KBM demonstration dataset summary",
        replace_own=True,
    )
    receipt = await table.write(table_rows, row_ids=row_ids)
    await table.flush()
    print(f"\nCompleted {total_ep} smooth KBM episodes in {time.perf_counter()-t0:.1f}s!", flush=True)
    print("DATASET_TABLE_RECEIPT:", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    asyncio.run(main())

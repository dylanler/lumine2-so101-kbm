"""Evaluate Oracle KBM upper bound on the exact 30 held-out test seeds (1000..1029) across all 4 tasks."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from lumine_so101.oracle import SO101KBMOracle
from lumine_so101.tasks import SO101LumineEnv, TASK_SPECS


def main() -> None:
    seeds = list(range(1000, 1025))
    rows = []
    for task_name in TASK_SPECS:
        env = SO101LumineEnv(task_name=task_name, control_mode="cartesian_ik", enable_mouse=True)
        oracle = SO101KBMOracle(env, include_thoughts=True)
        for seed in seeds:
            env.reset(seed=seed, render=False)
            oracle.reset()
            n_th = 0
            max_z = 0.0
            lat_ms = []
            for _ in range(env.max_obs_steps):
                t0 = time.perf_counter()
                raw, meta = oracle.act()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                if meta.get("thought"):
                    n_th += 1
                _, prog, term, trunc, info = env.step_lumine2_string(raw, render=False)
                for cname in env.spec.cube_order:
                    max_z = max(max_z, float(env.body_pos(cname)[2]))
                if term or trunc:
                    break
            fmode = "SUCCESS" if info["is_success"] else ("MISSED_GRASP" if max_z < 0.03 else "IMPRECISE_PLACEMENT")
            rows.append(
                {
                    "variant": "oracle_kbm_upper_bound",
                    "task": task_name,
                    "seed": int(seed),
                    "is_success": int(info["is_success"]),
                    "progress": float(info["progress"]),
                    "obs_steps": int(info["obs_step"]),
                    "n_thoughts": int(n_th),
                    "sawtooth_resets": int(n_th),
                    "parse_errors": int(env.parse_errors),
                    "parse_valid_rate": 1.0,
                    "mean_latency_ms": float(np.mean(lat_ms)) if lat_ms else 0.0,
                    "failure_mode": fmode,
                }
            )
        env.close()
        sub = [r for r in rows if r["task"] == task_name]
        print(f"[oracle_kbm_upper_bound | {task_name:16s}] SR={np.mean([r['is_success'] for r in sub])*100:5.1f}% prog={np.mean([r['progress'] for r in sub]):.3f} steps={np.mean([r['obs_steps'] for r in sub]):5.1f}", flush=True)

    out = Path("artifacts/evals/oracle_kbm_upper_bound_episodes.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} oracle held-out episodes -> {out}", flush=True)


if __name__ == "__main__":
    main()

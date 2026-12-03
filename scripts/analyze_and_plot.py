"""Statistical hypothesis testing, canonical Qualia tables, and publication figures for Lumine 2 SO-101."""

from __future__ import annotations

import asyncio
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
import qualia
from qualia import colors

from lumine_so101.tasks import TASK_SPECS

TASK_ORDER = ["pick_place_red", "stack_blocks", "multi_pick_place", "arrange_line"]
TASK_LABELS = {
    "pick_place_red": "Pick & Place\n(1 cube)",
    "stack_blocks": "Block Stacking\n(precision)",
    "multi_pick_place": "Multi-Cube Clear\n(2 cubes)",
    "arrange_line": "Arrange Line\n(3 cubes)",
}

MODEL_META = {
    "oracle_kbm_upper_bound": ("Oracle KBM (Upper Bound)", colors.theme_gray),
    "replicated_lumine2_sash": ("Replicated Lumine 2 (SASH)", colors.theme_blue),
    "lumine2_en_lora_sash": ("Lumine2-EN 10B LoRA (30-step cap)", colors.theme_purple),
    "ablation_instant": ("Instant Mode (No Thoughts)", colors.theme_orange),
    "ablation_markov": ("Markov 1-Frame (No Memory)", colors.theme_red),
    "ablation_joint_space": ("Joint-Space KBM (No IK)", colors.theme_brown),
    "ablation_front_only": ("Front Camera Only", colors.theme_cyan),
    "ablation_kb_only": ("Keyboard-Only (No Mouse)", colors.theme_green),
    "lumine2_en_zeroshot": ("Lumine2-EN 10B Zero-Shot (30-step cap)", colors.theme_pink),
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    mean_diff = float(np.mean(diff))
    if len(diff) <= 1:
        return mean_diff, mean_diff, mean_diff
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def exact_mcnemar_p(a_bin: np.ndarray, b_bin: np.ndarray) -> float:
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue)


def paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(wilcoxon(diff, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def load_all_evals(eval_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(eval_dir.glob("*_episodes.json")):
        if "smoke" in p.name:
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data:
            rows.append(r)
    return pd.DataFrame(rows)


async def main() -> None:
    eval_dir = Path("artifacts/evals")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_all_evals(eval_dir)
    if df.empty:
        raise RuntimeError(f"No episode evaluation JSON files found in {eval_dir}")
    print(f"Loaded {len(df)} total closed-loop evaluation episodes across {df['variant'].nunique()} variants.", flush=True)

    # Ensure parse_valid_rate exists for every variant
    if "parse_valid_rate" not in df.columns:
        df["parse_valid_rate"] = 1.0
    else:
        df["parse_valid_rate"] = df["parse_valid_rate"].fillna(
            1.0 - df["parse_errors"] / df["obs_steps"].clip(lower=1)
        )

    present_variants = [v for v in MODEL_META if v in set(df["variant"])]

    # 1. Build canonical per-(variant, task) AND overall macro summary table
    comp_rows = []
    comp_ids = []
    for v in present_variants:
        sub_v = df[df["variant"] == v]
        for t in TASK_ORDER:
            sub = sub_v[sub_v["task"] == t]
            if sub.empty:
                continue
            n = int(len(sub))
            k = int(sub["is_success"].sum())
            sr = k / n
            lo, hi = wilson_ci(k, n)
            comp_rows.append(
                {
                    "variant": v,
                    "label": MODEL_META[v][0],
                    "task": t,
                    "n_episodes": n,
                    "successes": k,
                    "success_rate": float(sr),
                    "sr_ci_lo": float(lo),
                    "sr_ci_hi": float(hi),
                    "mean_progress": float(sub["progress"].mean()),
                    "mean_obs_steps": float(sub["obs_steps"].mean()),
                    "mean_thoughts": float(sub["n_thoughts"].mean()),
                    "parse_valid_rate": float(sub["parse_valid_rate"].mean()),
                    "mean_latency_ms": float(sub["mean_latency_ms"].mean()),
                }
            )
            comp_ids.append(f"{v}:{t}")

        # Macro row across all 4 tasks
        n = int(len(sub_v))
        k = int(sub_v["is_success"].sum())
        sr = float(sub_v.groupby("task")["is_success"].mean().mean())
        lo, hi = wilson_ci(k, n)
        comp_rows.append(
            {
                "variant": v,
                "label": MODEL_META[v][0],
                "task": "macro_all_4",
                "n_episodes": n,
                "successes": k,
                "success_rate": float(sr),
                "sr_ci_lo": float(lo),
                "sr_ci_hi": float(hi),
                "mean_progress": float(sub_v.groupby("task")["progress"].mean().mean()),
                "mean_obs_steps": float(sub_v["obs_steps"].mean()),
                "mean_thoughts": float(sub_v["n_thoughts"].mean()),
                "parse_valid_rate": float(sub_v["parse_valid_rate"].mean()),
                "mean_latency_ms": float(sub_v["mean_latency_ms"].mean()),
            }
        )
        comp_ids.append(f"{v}:macro_all_4")

    comp_table = qualia.table(
        "so101-model-comparison",
        title="SO-101 Lumine 2 model and ablation comparison across four manipulation tasks",
        replace_own=True,
    )
    comp_receipt = await comp_table.write(comp_rows, row_ids=comp_ids)
    await comp_table.flush()
    print("COMPARISON_TABLE_RECEIPT:", json.dumps(comp_receipt), flush=True)

    # 2. Paired statistical hypothesis tests across exact shared (task, seed) keys
    hyp_specs = [
        ("H1", "Replicated SASH vs Lumine2-EN Zero-Shot", "replicated_lumine2_sash", "lumine2_en_zeroshot", "all"),
        ("H2a", "Lumine2-EN LoRA vs Lumine2-EN Zero-Shot", "lumine2_en_lora_sash", "lumine2_en_zeroshot", "all"),
        ("H2b", "Replicated SASH vs Lumine2-EN LoRA", "replicated_lumine2_sash", "lumine2_en_lora_sash", "all"),
        ("H3", "Cartesian IK vs Joint-Space KBM", "replicated_lumine2_sash", "ablation_joint_space", "all"),
        ("H4a_all", "SASH Thinking vs Instant Window (All)", "replicated_lumine2_sash", "ablation_instant", "all"),
        ("H4a_long", "SASH Thinking vs Instant Window (Long-Horizon)", "replicated_lumine2_sash", "ablation_instant", "long"),
        ("H4b_all", "SASH Two-Timescale vs Markov 1-Frame (All)", "replicated_lumine2_sash", "ablation_markov", "all"),
        ("H4b_long", "SASH Two-Timescale vs Markov 1-Frame (Long-Horizon)", "replicated_lumine2_sash", "ablation_markov", "long"),
        ("H4c_long", "Instant Window vs Markov 1-Frame (Long-Horizon)", "ablation_instant", "ablation_markov", "long"),
        ("H5a", "Multi-View (Front+Wrist) vs Front-Only (All)", "replicated_lumine2_sash", "ablation_front_only", "all"),
        ("H5a_long", "Multi-View vs Front-Only (Long-Horizon)", "replicated_lumine2_sash", "ablation_front_only", "long"),
        ("H5b_all", "Hybrid Mouse+KB vs Keyboard-Only (All)", "replicated_lumine2_sash", "ablation_kb_only", "all"),
        ("H5b_prec", "Hybrid Mouse+KB vs Keyboard-Only (Precision Tasks)", "replicated_lumine2_sash", "ablation_kb_only", "precision"),
    ]

    hyp_rows = []
    hyp_ids = []
    for hid, desc, va, vb, scope in hyp_specs:
        if va not in present_variants or vb not in present_variants:
            continue
        dfa = df[df["variant"] == va]
        dfb = df[df["variant"] == vb]
        if scope == "long":
            dfa = dfa[dfa["task"].isin(["multi_pick_place", "arrange_line"])]
            dfb = dfb[dfb["task"].isin(["multi_pick_place", "arrange_line"])]
        elif scope == "precision":
            dfa = dfa[dfa["task"].isin(["stack_blocks", "arrange_line"])]
            dfb = dfb[dfb["task"].isin(["stack_blocks", "arrange_line"])]

        merged = pd.merge(dfa, dfb, on=["task", "seed"], suffixes=("_a", "_b"))
        if merged.empty:
            continue
        a_sr = merged["is_success_a"].to_numpy(dtype=np.float64)
        b_sr = merged["is_success_b"].to_numpy(dtype=np.float64)
        a_pr = merged["progress_a"].to_numpy(dtype=np.float64)
        b_pr = merged["progress_b"].to_numpy(dtype=np.float64)

        d_sr, ci_lo, ci_hi = paired_bootstrap_ci(a_sr, b_sr)
        p_mc = exact_mcnemar_p(a_sr, b_sr)
        d_pr, _, _ = paired_bootstrap_ci(a_pr, b_pr)
        p_wx = paired_wilcoxon_p(a_pr, b_pr)

        verdict = (
            "Supported (p<0.05)" if (d_sr > 0 and p_mc < 0.05) or (d_pr > 0.03 and p_wx < 0.05)
            else ("Inverse (p<0.05)" if (d_sr < 0 and p_mc < 0.05) else "Not significant")
        )
        hyp_rows.append(
            {
                "hypothesis": hid,
                "comparison": desc,
                "model_a": va,
                "model_b": vb,
                "scope": scope,
                "n_paired": int(len(merged)),
                "sr_a": float(a_sr.mean()),
                "sr_b": float(b_sr.mean()),
                "delta_sr_pp": float(d_sr * 100.0),
                "delta_sr_ci_lo_pp": float(ci_lo * 100.0),
                "delta_sr_ci_hi_pp": float(ci_hi * 100.0),
                "mcnemar_p": float(p_mc),
                "progress_a": float(a_pr.mean()),
                "progress_b": float(b_pr.mean()),
                "delta_progress": float(d_pr),
                "wilcoxon_p": float(p_wx),
                "verdict": verdict,
            }
        )
        hyp_ids.append(hid)

    # Apply Holm-Bonferroni family-wise error correction across all tested hypotheses
    if hyp_rows:
        m_tests = len(hyp_rows)
        order = sorted(range(m_tests), key=lambda i: hyp_rows[i]["mcnemar_p"])
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, hyp_rows[idx]["mcnemar_p"] * (m_tests - rank))
            running_max = max(running_max, adj)
            hyp_rows[idx]["holm_mcnemar_p"] = float(running_max)
            d_sr = hyp_rows[idx]["delta_sr_pp"] / 100.0
            d_pr = hyp_rows[idx]["delta_progress"]
            p_wx = hyp_rows[idx]["wilcoxon_p"]
            hyp_rows[idx]["verdict"] = (
                "Supported (Holm p<0.05)" if (d_sr > 0 and running_max < 0.05)
                else ("Supported (unadj p<0.05)" if (d_sr > 0 and hyp_rows[idx]["mcnemar_p"] < 0.05)
                else ("Progress gain (Wilcoxon p<0.05)" if (d_pr > 0.03 and p_wx < 0.05)
                else ("Inverse (p<0.05)" if (d_sr < 0 and hyp_rows[idx]["mcnemar_p"] < 0.05) else "Not significant")))
            )
            r = hyp_rows[idx]
            print(
                f"  [{r['hypothesis']:8s}] {r['comparison']:46s} | n={r['n_paired']:3d} | "
                f"SR: {r['sr_a']*100:5.1f}% vs {r['sr_b']*100:5.1f}% (Δ={r['delta_sr_pp']:+5.1f} pp, "
                f"95% CI [{r['delta_sr_ci_lo_pp']:+.1f}, {r['delta_sr_ci_hi_pp']:+.1f}], "
                f"p={r['mcnemar_p']:.3g}, Holm={r['holm_mcnemar_p']:.3g}) | {r['verdict']}",
                flush=True,
            )

    hyp_table = qualia.table(
        "so101-hypothesis-tests",
        title="Paired statistical hypothesis tests (McNemar & Wilcoxon) across SO-101 models",
        replace_own=True,
    )
    hyp_receipt = await hyp_table.write(hyp_rows, row_ids=hyp_ids)
    await hyp_table.flush()
    print("HYPOTHESIS_TABLE_RECEIPT:", json.dumps(hyp_receipt), flush=True)

    # 3. Failure taxonomy table
    fmodes = ["SUCCESS", "PARTIAL_MULTI_STAGE", "IMPRECISE_PLACEMENT", "DROPPED_IN_TRANSIT", "MISSED_GRASP"]
    fail_rows = []
    fail_ids = []
    for v in present_variants:
        sub = df[df["variant"] == v]
        n = len(sub)
        counts = Counter(sub["failure_mode"])
        row = {"variant": v, "label": MODEL_META[v][0], "n_episodes": int(n)}
        for fm in fmodes:
            row[fm.lower() + "_pct"] = float(counts.get(fm, 0) / max(1, n) * 100.0)
        fail_rows.append(row)
        fail_ids.append(v)

    fail_table = qualia.table(
        "so101-failure-taxonomy",
        title="Failure mode breakdown across SO-101 Lumine 2 models and ablations",
        replace_own=True,
    )
    fail_receipt = await fail_table.write(fail_rows, row_ids=fail_ids)
    await fail_table.flush()
    print("FAILURE_TABLE_RECEIPT:", json.dumps(fail_receipt), flush=True)

    # Persist structured analysis artifact
    Path("artifacts/evals/summary_analysis.json").write_text(
        json.dumps(
            {
                "comparison_receipt": comp_receipt,
                "hypothesis_receipt": hyp_receipt,
                "failure_receipt": fail_receipt,
                "comparison": comp_rows,
                "hypotheses": hyp_rows,
                "failures": fail_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ====================== FIGURES ======================
    comp_df = pd.DataFrame(comp_rows)
    hyp_df = pd.DataFrame(hyp_rows)
    fail_df = pd.DataFrame(fail_rows)

    # FIGURE 1: Multi-task Success Rate grouped bar chart (excluding oracle from bar cluster, shown as dashed ceiling)
    eval_variants = [v for v in present_variants if v != "oracle_kbm_upper_bound"]
    x_tasks = TASK_ORDER + ["macro_all_4"]
    x_labels = [TASK_LABELS[t] for t in TASK_ORDER] + ["Macro Mean\n(All 4 Tasks)"]

    fig, ax = plt.subplots(figsize=(11.5, 4.8), constrained_layout=True)
    n_v = len(eval_variants)
    group_w = 0.82
    bar_w = group_w / max(1, n_v)
    x_base = np.arange(len(x_tasks))

    for i, v in enumerate(eval_variants):
        lbl, col = MODEL_META[v]
        srs, err_lo, err_hi = [], [], []
        for t in x_tasks:
            m = comp_df[(comp_df["variant"] == v) & (comp_df["task"] == t)]
            if m.empty:
                srs.append(0.0); err_lo.append(0.0); err_hi.append(0.0)
            else:
                sr = float(m["success_rate"].iloc[0]) * 100.0
                lo = float(m["sr_ci_lo"].iloc[0]) * 100.0
                hi = float(m["sr_ci_hi"].iloc[0]) * 100.0
                srs.append(sr); err_lo.append(max(0.0, sr - lo)); err_hi.append(max(0.0, hi - sr))
        offsets = x_base - group_w / 2 + (i + 0.5) * bar_w
        ax.bar(
            offsets, srs, width=bar_w * 0.88, color=col, label=lbl,
            yerr=[err_lo, err_hi], capsize=2.0, error_kw={"elinewidth": 0.9, "alpha": 0.75},
        )

    # Plot Oracle upper bound as horizontal segment above each task group
    if "oracle_kbm_upper_bound" in present_variants:
        for ti, t in enumerate(x_tasks):
            m = comp_df[(comp_df["variant"] == "oracle_kbm_upper_bound") & (comp_df["task"] == t)]
            if not m.empty:
                y_or = float(m["success_rate"].iloc[0]) * 100.0
                ax.hlines(
                    y_or, ti - 0.43, ti + 0.43, colors=colors.theme_gray,
                    linestyles="--", linewidth=1.6, label="Oracle KBM Upper Bound" if ti == 0 else None,
                )

    ax.set_xticks(x_base)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_ylabel("Closed-Loop Task Success Rate (%)", fontsize=10)
    ax.set_ylim(0, 108)
    ax.yaxis.grid(True, linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_title("Closed-Loop SO-101 Task Success Rate Across Lumine 2 Models and Controlled Ablations (95% Wilson CI)", fontsize=11, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.8)
    qualia.style(fig)
    qualia.save_figure(fig, fig_dir / "fig1_main_model_comparison.svg")
    fig.savefig(fig_dir / "fig1_main_model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # FIGURE 2: Paired Hypothesis Effect-Size Forest Plot (Delta SR in pp with 95% Bootstrap CI + p-value)
    if not hyp_df.empty:
        fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.46 * len(hyp_df) + 1.1)), constrained_layout=True)
        y_pos = np.arange(len(hyp_df))[::-1]
        for idx, row in hyp_df.iterrows():
            y = y_pos[idx]
            d = row["delta_sr_pp"]
            lo = row["delta_sr_ci_lo_pp"]
            hi = row["delta_sr_ci_hi_pp"]
            sig = row["mcnemar_p"] < 0.05
            col = colors.theme_blue if (sig and d > 0) else (colors.theme_red if (sig and d < 0) else colors.theme_gray)
            ax.errorbar(d, y, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]], fmt="o", color=col, capsize=3.5, markersize=6.5, linewidth=1.8)
            p_txt = f"p={row['mcnemar_p']:.3g}" if row["mcnemar_p"] >= 1e-4 else "p<1e-4"
            ax.text(hi + 1.5, y, f"{d:+.1f} pp ({p_txt}, n={int(row['n_paired'])})", va="center", fontsize=8.3)

        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['hypothesis']}: {r['comparison']}" for _, r in hyp_df.iterrows()], fontsize=8.8)
        xmin = min(-28.0, float(hyp_df["delta_sr_ci_lo_pp"].min()) - 6.0)
        xmax = max(60.0, float(hyp_df["delta_sr_ci_hi_pp"].max()) + 48.0)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("Paired Success Rate Difference ΔSR (percentage points, Model A − Model B, 95% Bootstrap CI)", fontsize=9.5)
        ax.set_title("Controlled Hypothesis Tests: Paired Causal Effects on SO-101 Manipulation Success", fontsize=10.8, pad=8)
        ax.xaxis.grid(True, linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        qualia.style(fig)
        qualia.save_figure(fig, fig_dir / "fig2_ablation_forest_plot.svg")
        fig.savefig(fig_dir / "fig2_ablation_forest_plot.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # FIGURE 3: Short-Horizon vs Long-Horizon Memory Scaling (SASH vs Instant vs Markov) + Step Efficiency
    mem_variants = [v for v in ["replicated_lumine2_sash", "ablation_instant", "ablation_markov"] if v in present_variants]
    if len(mem_variants) >= 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
        horizons = [
            ("Short-Horizon\n(Pick & Place, Stack)", ["pick_place_red", "stack_blocks"]),
            ("Long-Horizon Multi-Stage\n(Multi-Cube, Arrange Line)", ["multi_pick_place", "arrange_line"]),
        ]
        hx = np.arange(len(horizons))
        for v in mem_variants:
            lbl, col = MODEL_META[v]
            ys, el, eh = [], [], []
            for _, tlist in horizons:
                sub = df[(df["variant"] == v) & (df["task"].isin(tlist))]
                k, n = int(sub["is_success"].sum()), len(sub)
                sr = k / max(1, n) * 100.0
                lo, hi = wilson_ci(k, n)
                ys.append(sr); el.append(max(0.0, sr - lo * 100)); eh.append(max(0.0, hi * 100 - sr))
            ax1.errorbar(hx, ys, yerr=[el, eh], marker="o", linewidth=2.2, markersize=7, capsize=3.5, color=col, label=lbl)
        ax1.set_xticks(hx)
        ax1.set_xticklabels([h[0] for h in horizons], fontsize=9.2)
        ax1.set_ylabel("Task Success Rate (%)", fontsize=9.8)
        ax1.set_ylim(0, 105)
        ax1.set_title("A. Horizon Scaling: SASH vs Instant vs Markov", fontsize=10.2)
        ax1.yaxis.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(frameon=False, fontsize=8.5, loc="lower left")

        # Right panel: Control Interface & Channel Efficiency (Mean Dense Progress vs Steps to Completion)
        eff_variants = [v for v in ["replicated_lumine2_sash", "lumine2_en_lora_sash", "ablation_instant", "ablation_markov", "ablation_front_only", "ablation_kb_only", "ablation_joint_space", "lumine2_en_zeroshot"] if v in present_variants]
        y_idx = np.arange(len(eff_variants))[::-1]
        progs = [float(comp_df[(comp_df["variant"] == v) & (comp_df["task"] == "macro_all_4")]["mean_progress"].iloc[0]) * 100.0 for v in eff_variants]
        cols_b = [MODEL_META[v][1] for v in eff_variants]
        ax2.barh(y_idx, progs, height=0.62, color=cols_b)
        for yi, pr, v in zip(y_idx, progs, eff_variants):
            steps_v = float(comp_df[(comp_df["variant"] == v) & (comp_df["task"] == "macro_all_4")]["mean_obs_steps"].iloc[0])
            ax2.text(pr + 1.2, yi, f"{pr:.1f}% ({steps_v:.1f} steps)", va="center", fontsize=8.3)
        ax2.set_yticks(y_idx)
        ax2.set_yticklabels([MODEL_META[v][0] for v in eff_variants], fontsize=8.6)
        ax2.set_xlim(0, 118)
        ax2.set_xlabel("Macro Dense Task Progress (%)", fontsize=9.8)
        ax2.set_title("B. Dense Progress & Mean 5 Hz Horizon Across Models", fontsize=10.2)
        ax2.xaxis.grid(True, linestyle=":", alpha=0.5)
        ax2.set_axisbelow(True)

        qualia.style(fig)
        qualia.save_figure(fig, fig_dir / "fig3_horizon_memory_scaling.svg")
        fig.savefig(fig_dir / "fig3_horizon_memory_scaling.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # FIGURE 4: Failure Mode Forensics Breakdown (Stacked Horizontal Bars)
    plot_fail_variants = [v for v in present_variants if v != "oracle_kbm_upper_bound"]
    if plot_fail_variants:
        fig, ax = plt.subplots(figsize=(10.5, max(4.0, 0.50 * len(plot_fail_variants) + 1.2)), constrained_layout=True)
        y_pos = np.arange(len(plot_fail_variants))[::-1]
        fm_specs = [
            ("success_pct", "Success", colors.theme_blue),
            ("partial_multi_stage_pct", "Partial Multi-Stage", colors.theme_cyan),
            ("imprecise_placement_pct", "Imprecise Placement", colors.theme_orange),
            ("dropped_in_transit_pct", "Dropped in Transit", colors.theme_purple),
            ("missed_grasp_pct", "Missed Grasp / Stall", colors.theme_red),
        ]
        left = np.zeros(len(plot_fail_variants), dtype=np.float64)
        for col_name, lbl, col in fm_specs:
            vals = np.array([float(fail_df[fail_df["variant"] == v][col_name].iloc[0]) for v in plot_fail_variants])
            ax.barh(y_pos, vals, left=left, height=0.62, color=col, label=lbl)
            for yi, l0, val in zip(y_pos, left, vals):
                if val >= 7.5:
                    ax.text(l0 + val / 2.0, yi, f"{val:.0f}%", va="center", ha="center", color="white", fontsize=8.2, fontweight="bold")
            left += vals

        ax.set_yticks(y_pos)
        ax.set_yticklabels([MODEL_META[v][0] for v in plot_fail_variants], fontsize=9.0)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Held-Out Evaluation Episodes (%)", fontsize=9.8)
        ax.set_title("Episode Outcome & Failure Mode Forensics Across Models and Ablations", fontsize=10.8, pad=8)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False, fontsize=8.8)
        qualia.style(fig)
        qualia.save_figure(fig, fig_dir / "fig4_failure_forensics.svg")
        fig.savefig(fig_dir / "fig4_failure_forensics.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    print("All tables written and figures generated cleanly!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

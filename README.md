# Lumine 2 Keyboard-and-Mouse Control of an SO-101 Arm in MuJoCo

Evaluating whether a video-to-keyboard/mouse generalist policy architecture (**Lumine 2**) can control a 6-DOF **SO-101** robotic arm through a joystick-like virtual keyboard-and-mouse (KBM) emulator across four randomized MuJoCo tabletop manipulation tasks.

**Deployable Research Blog:** Open `index.html` locally or deploy this repository directly to **Vercel** (zero-config static root with `vercel.json` + all publication SVG figures).

## Headline Results (100 Held-Out Test Episodes per Model, Seeds `1000..1024`)

| Model / Variant | Pick & Place | Stack Blocks | Multi-Pick (2 Cubes) | Arrange Line (3 Cubes) | Overall Macro SR | Mean Progress | Latency / Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simulator-State Oracle (KBM Upper Bound) | 96.0% | 80.0% | 96.0% | 100.0% | **93.0%** | 97.6% | ~0.19 ms |
| **Replicated Lumine 2 — Instant (10-Frame)** | 68.0% | 52.0% | 52.0% | 16.0% | **47.0%** | 74.0% | ~73.6 ms |
| **Replicated Lumine 2 — SASH (Full Hybrid)** | **84.0%** | 28.0% | 48.0% | 16.0% | **44.0%** | 71.9% | ~73.6 ms |
| Ablation: Joint-Space KBM | 68.0% | 32.0% | 48.0% | 24.0% | 43.0% | 75.5% | ~73.6 ms |
| Ablation: Keyboard-Only (No Mouse) | 60.0% | 44.0% | 52.0% | 12.0% | 42.0% | 72.1% | ~73.6 ms |
| Ablation: Markov (1-Frame, No Memory) | 64.0% | **60.0%** | 28.0% | 4.0% | 39.0% | 67.3% | ~73.6 ms |
| Ablation: Front-Only Camera (No Wrist) | 60.0% | 56.0% | 20.0% | 12.0% | 37.0% | 63.0% | ~41.0 ms |
| Pretrained 9.44B `Lumine2-EN` Zero-Shot (n=32, 30-step cap) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 5.6% | 1,406 ms |
| Pretrained 9.44B `Lumine2-EN` Language-Only LoRA (n=32, 30-step cap) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 8.2% | 2,134 ms |

## Key Hypotheses & Statistical Findings

1. **Pure-Pixel SASH vs. Frozen-Vision 9.44B `Lumine2-EN`:** On 32 paired unseen episodes, the 6.15M ResNet-18 SpatialSoftmax SASH policy reaches 34.4% closed-loop success vs. 0.0% for both zero-shot and language-only LoRA-adapted `Lumine2-EN` (exact McNemar `p = 0.000977`, Holm-Bonferroni `p = 0.0127`), even though LoRA reduces validation cross-entropy loss by 88.4% (`2.7227 -> 0.3153`) and restores 100% syntax validity and multi-stage thoughts.
2. **Temporal Memory Doubles Long-Horizon Multi-Stage Success:** On `multi_pick_place` + `arrange_line` (`n=50`), SASH (32.0%, `p = 0.0215`) and Instant 10-frame history (34.0%, `p = 0.0352`) double success over memoryless Markov 1-frame control (16.0%), while Markov leads single-object stacking (60.0% vs. 28.0%) due to action-history causal confusion.
3. **Wrist Camera Prevents Missed-Grasp Stalls:** Removing the wrist camera halves long-horizon multi-stage success (32.0% -> 16.0%, `p = 0.0386`), lowers overall dense progress (71.9% -> 63.0%, Wilcoxon `p = 0.044`), and more than doubles missed-grasp stalls (16% -> 36%).
4. **Slow KBM Gains Eliminate Compounding Drift:** Halving per-slice KBM step size (7.5 mm -> 3.0 mm) lifted closed-loop success from ~0% to 44–47% across unseen seeds.

## Repository Layout

- `index.html`, `vercel.json`, `figures/` — Static Vercel research blog with interactive tables and publication SVGs.
- `report/lumine2-so101-evaluation.md` — Full technical report with methodology, hypothesis tests, and limitations.
- `src/lumine_so101/` — Lumine 2 action protocol, Cartesian & Joint KBM emulators, 4 MuJoCo tasks, oracle, and 6.15M `ReplicatedLumine2Policy`.
- `scripts/` — Demo collection, 2-stage + DAgger training, 9.44B `Lumine2-EN` zero-shot & LoRA fine-tuning, evaluation, and plotting.
- `results/summary_analysis.json` — Verified metrics, Wilson confidence intervals, McNemar/Wilcoxon p-values, and failure forensics.

## Companion Repository (Experiment 2)

See **`so101-game-autoresearch`** for the follow-up `game-autoresearch` autonomous hillclimbing campaign on the hardest SO-101 manipulation bottlenecks (`Tower Stack Hard` and `Three-Pad Blitz`), reaching **96.0% / 75.0%** on locked unseen seeds with an interactive HTML5 Canvas Replay Verifier.

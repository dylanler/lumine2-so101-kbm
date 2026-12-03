# Controlling an SO-101 Tabletop Manipulator via the Lumine 2 Pixels-to-Keyboard/Mouse Protocol

## Abstract

We evaluate whether Lumine 2's pixels-in, 30 Hz keyboard-and-mouse-out (KBM) control paradigm can drive a 6-degree-of-freedom SO-101 robotic arm in MuJoCo physics across four tabletop manipulation tasks: single-cube pick-and-place, precision block stacking, two-cube sequential clearing, and three-cube color-matched line arrangement. We build two virtual KBM joystick emulators (a 4-DOF damped least-squares Cartesian inverse-kinematics emulator and a direct joint-space emulator) that consume exact Lumine 2 wire-format action strings at 5 Hz observation frequency and 30 Hz sub-step actuation. Across 764 closed-loop held-out episodes spanning nine comparators, a 6.15M-parameter pure-pixel replication of Lumine 2's SASH (Segmented Adaptive Sliding History) architecture—equipped with GroupNorm ResNet-18, SpatialSoftmax, a training-only auxiliary scene-keypoint bottleneck, and one round of disjoint train-seed DAgger—achieves 44.0% macro success rate (84.0% on single-cube pick-and-place, 48.0% on multi-cube clearing, 28.0% on block stacking, and 16.0% on three-cube line arrangement) at 73.6 ms mean inference latency, compared against a 93.0% privileged simulator-state oracle ceiling. By contrast, the real 9.44B pretrained `LumineResearch/Lumine2-EN` model scores 0.0% both zero-shot and after language-backbone LoRA adaptation with a frozen vision encoder (paired 32-episode McNemar $$p = 0.000977$$, Holm-adjusted $$p = 0.0127$$ versus the replicated SASH model), even though LoRA lowers validation cross-entropy loss by 88.4% and unlocks 100% syntax validity and multi-stage thoughts. Controlled ablations establish two core architectural effects: temporal memory doubles long-horizon multi-stage completion over memoryless Markov 1-frame control (32.0% for SASH, $$p = 0.0215$$, and 34.0% for a 10-frame unbroken Instant window, $$p = 0.0352$$, versus 16.0% for Markov) while exposing action-history causal confusion on short-horizon stacking; and removing the wrist camera halves long-horizon success (16.0% versus 32.0%, $$p = 0.0386$$) and more than doubles missed-grasp stalls from 16% to 36%.

## 1. Research Question and Experimental Setup

Generalist game-playing vision-language-action models such as Lumine 2 (Qwen3.5-9B, arXiv:2612.02332) map a raw 5 Hz RGB video stream into structured 30 Hz keyboard-and-mouse action chunks—three continuous mouse deltas `(dx, dy, wheel)` followed by six 33 ms held-key slices—interleaved with sparse natural-language subtask thoughts wrapped in `<|thought_start|>...<|thought_end|>`. Because mouse deltas and directional WASD keys form a human-intuitive 3D joystick interface, a natural question arises: can this exact video-to-KBM wire protocol control a physical robotic manipulator with real contact dynamics, and which components of the Lumine 2 architecture govern closed-loop robotic success?

To answer this question without modifying the Lumine 2 output grammar, we attach the MuJoCo Menagerie `robotstudio_so101` 6-DOF arm (shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, and parallel gripper) to the LeRobot `so101-tabletop-mujoco` tabletop scene and construct four contact-rich manipulation tasks of increasing horizon and spatial tolerance:

1. **Pick & Place Red (`pick_place_red`, 60-step cap):** Grasp a randomized 3 cm red wooden cube and release it inside a green target box.
2. **Block Stacking (`stack_blocks`, 65-step cap):** Grasp the red cube and stack it squarely on top of a randomized 3 cm blue cube (`±2.4 cm` lateral alignment without toppling the base).
3. **Multi-Cube Clear (`multi_pick_place`, 115-step cap):** Sequentially pick and deposit both the red and blue cubes into the green box.
4. **Arrange Line (`arrange_line`, 155-step cap):** Sequentially transport red, blue, and yellow cubes onto three ordered color-matched pads in a horizontal row.

At every 5 Hz observation step (200 ms simulated time, executed as six 33.3 ms MuJoCo sub-steps), each learned policy receives only raw RGB images (`160×120` front overview camera plus `160×120` wrist-mounted camera in the primary multi-view configuration; zero ground-truth joint angles or object coordinates at test time) and emits a valid Lumine 2 wire-format string:

```text
[<|thought_start|>Subtask plan<|thought_end|>]<|action_start|>dx dy wheel<|action_sep|>K1<|action_sep|>K2<|action_sep|>K3<|action_sep|>K4<|action_sep|>K5<|action_sep|>K6<|action_end|>
```

Two virtual joystick emulators translate these strings into 6-DOF SO-101 actuator targets:

- **Cartesian IK KBM (primary):** Keys `W/S` translate the end-effector along depth ($$-X/+X$$), `A/D` laterally ($$-Y/+Y$$), `Space/Ctrl` vertically ($$+Z/-Z$$), `Q/E` roll the wrist, `LB/RB` close/open the parallel jaws, and mouse `(dx, dy, wheel)` apply proportional fine sub-centimeter offsets, solved at every 33 ms slice via 16-iteration damped least-squares (DLS) inverse kinematics with direction-preserving step scaling (`kb_xy_step = 3.0 mm/slice`, `kb_z_step = 3.5 mm/slice`).
- **Joint-Space KBM (H3 ablation):** Maps the same WASD, vertical, roll, mouse, and gripper channels directly to incremental joint-angle targets without inverse kinematics.

Using a privileged simulator-state KBM oracle (`SO101KBMOracle`) that outputs valid Lumine 2 strings with subtask-transition thought labels, we first verified the emulator ceiling on 25 strictly held-out test seeds (`1000..1024`, 100 episodes total): the Cartesian IK KBM oracle achieves 93.0% macro success (96.0% on `pick_place_red`, 80.0% on `stack_blocks`, 96.0% on `multi_pick_place`, and 100.0% on `arrange_line`). We then collected 1,079 success-filtered training and validation episodes across the three emulator configurations (`cartesian_ik_mouse`, `cartesian_ik_kb_only`, and `joint_space_mouse`) on disjoint seeds (`train: 0..104`, `val: 500..517`).

## 2. Models and Controlled Experimental Design

We evaluate nine distinct systems on locked held-out test seeds (`1000..1024` for the 6.15M replicated policies and oracle; `1000..1007` with a 30-step cap for the 9.44B pretrained model evaluations due to ~2 s/step unquantized BF16 inference latency):

1. **Real 9.44B `LumineResearch/Lumine2-EN` Zero-Shot (H1):** The official pretrained Qwen3.5-9B weights loaded in BF16 on A100 with `flash-linear-attention`, prompted with the SO-101 KBM control schema and SASH multimodal chat history.
2. **Real 9.44B `LumineResearch/Lumine2-EN` + LoRA SASH (H2a/H2b):** Mirroring Lumine 2 Section 3.3's reasoning post-training recipe, we freeze the pretrained vision encoder and apply rank-16 LoRA (`32.24M` trainable parameters, `0.34%` of the 9.44B backbone) across all full-attention, Gated DeltaNet, and MLP projections, trained on 1,200 stratified SASH turns from `cartesian_ik_mouse`. Validation cross-entropy loss falls from 2.7227 pre-LoRA to a global minimum of 0.3153 at optimizer step 160 (epoch 1.07, early-stopped upon mild overfitting past step 180).
3. **Replicated Lumine 2 SASH (`6.15M`, primary learned baseline):** A pure-pixel architecture implementing Lumine 2's two-timescale SASH causal transformer (upper episodic reasoning memory storing up to 10 past thought-action keyframes plus a lower sawtooth window of up to 10 recent frames that clears upon each emitted thought). Each camera stream passes through an ImageNet-pretrained ResNet-18 converted from BatchNorm to GroupNorm (eliminating episode-batch statistics drift), fused across stride-4 and stride-8 feature maps with CoordConv and SpatialSoftmax. During training only, a 16-D auxiliary visual-keypoint head predicts normalized end-effector and object positions strictly from pixels to provide dense spatial gradients; at evaluation time, the policy receives raw RGB frames only. Every 6.15M variant follows an identical training schedule: 35 epochs Stage 1 behavioral cloning, one interactive DAgger round of 64 recovery rollouts on strictly disjoint training seeds (`200..215`, never touching validation or test seeds), and 35 epochs Stage 2 SASH adaptive-thinking (or matched continuation) training.
4. **Five Single-Factor Controlled Ablations (matched 70-epoch + 64-rollout DAgger budget):**
   - `ablation_instant` (H4a): 10-frame unbroken sliding window without subtask thoughts or sawtooth resets.
   - `ablation_markov` (H4b): 1-frame memoryless policy receiving only the current dual-view observation.
   - `ablation_joint_space` (H3): Direct joint-space KBM emulator with SASH memory.
   - `ablation_front_only` (H5a): Front overview camera only (`4.90M` parameters, no wrist camera).
   - `ablation_kb_only` (H5b): Discrete keyboard-only KBM channel (`enable_mouse = False`, zero mouse deltas).

Every statistical comparison pairs models on exact shared `(task, seed)` episodes using two-sided exact McNemar tests on binary task success, 10,000-resample paired bootstrap 95% confidence intervals, two-sided Wilcoxon signed-rank tests on dense task progress, and Holm-Bonferroni family-wise error correction across all 13 pre-specified tests.

## 3. Main Closed-Loop Results

Table 1 reports closed-loop success rates, dense task progress, mean 5 Hz completion horizon, emitted thoughts, syntax validity, and measured per-step inference latency across all nine systems on locked held-out test seeds.

| System | Pick & Place (1 cube) | Block Stacking (precision) | Multi-Cube Clear (2 cubes) | Arrange Line (3 cubes) | Macro SR (%) | Macro Progress (%) | Mean Steps | Mean Thoughts | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle KBM (Upper Bound, n=100) | 96.0% | 80.0% | 96.0% | 100.0% | 93.0% | 96.9% | 32.2 | 13.4 | 0.19 |
| Instant Mode — No Thoughts (n=100) | 68.0% | 52.0% | 52.0% | 16.0% | 47.0% | 74.1% | 69.9 | 0.0 | 26.2 |
| Replicated Lumine 2 SASH (n=100) | 84.0% | 28.0% | 48.0% | 16.0% | 44.0% | 71.9% | 75.9 | 15.7 | 73.6 |
| Joint-Space KBM — No IK (n=100) | 84.0% | 40.0% | 44.0% | 4.0% | 43.0% | 70.5% | 72.9 | 10.9 | 31.4 |
| Keyboard-Only — No Mouse (n=100) | 72.0% | 52.0% | 32.0% | 12.0% | 42.0% | 72.6% | 82.9 | 12.4 | 30.4 |
| Markov 1-Frame — No Memory (n=100) | 64.0% | 60.0% | 28.0% | 4.0% | 39.0% | 68.3% | 79.4 | 0.0 | 19.2 |
| Front Camera Only (n=100) | 68.0% | 48.0% | 24.0% | 8.0% | 37.0% | 63.0% | 78.2 | 18.6 | 27.3 |
| Lumine2-EN 10B LoRA (30-step cap, n=32) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 29.4% | 30.0 | 7.7 | 2134.0 |
| Lumine2-EN 10B Zero-Shot (30-step cap, n=32) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 31.7% | 30.0 | 0.0 | 1406.0 |

Table: Closed-loop SO-101 manipulation performance on locked held-out test seeds across all nine evaluated systems.

Figure: Closed-loop SO-101 task success rates with 95% Wilson confidence intervals across all four manipulation tasks and macro mean, shown relative to the privileged simulator-state Oracle KBM upper bound (dashed segments).

Visual rollout inspection confirms that the 6.15M pure-pixel Replicated Lumine 2 SASH model executes complete multi-stage trajectories on unseen test seeds while emitting grounded subtask thoughts and 30 Hz KBM commands. On unseen `pick_place_red` seed 1001, the model completes approach, alignment, jaw closure (`LB`), lift, horizontal transport (`D` + positive `dx`), and release into the green box in 13 steps; on unseen `stack_blocks` seed 1021, it grasps the red cube and balances it cleanly atop the blue cube in 12 steps.

Figure: Dual-view (front and wrist) closed-loop pure-pixel rollouts of Replicated Lumine 2 (SASH) on unseen test seeds for Pick & Place Red (seed 1001, 13 steps) and Block Stacking (seed 1021, 12 steps), showing emitted subtask thoughts and 30 Hz mouse/keyboard actions.

## 4. Hypothesis Testing and Mechanistic Findings

Figure 2 summarizes all 13 paired hypothesis tests across the 764 evaluated episodes.

Figure: Paired success-rate differences (Model A minus Model B, percentage points) with 95% bootstrap confidence intervals and two-sided exact McNemar p-values across all 13 pre-specified comparisons.

### H1 & H2: Real 9.44B `Lumine2-EN` Zero-Shot and Frozen-Vision LoRA Versus Trained Spatial SASH

Zero-shot `LumineResearch/Lumine2-EN` fails completely on robotic tabletop control (0/32 successes, 0 keyboard presses across all 960 5 Hz turns, and 0 spontaneous thoughts), confirming that 3D RPG pretraining does not transfer zero-shot to robotic KBM manipulation. Applying language-backbone LoRA (0.34% parameters, frozen vision encoder) produces a decisive structural transition in output behavior: validation cross-entropy loss drops 88.4% from 2.7227 to 0.3153, syntax validity stays at 100.0%, active movement and gripper keys (`W/S/A/D`, `Space/Ctrl`, `LMB`) turn on, and spontaneous subtask thoughts rise from 0.0 to 7.66 per 30-step episode (matching the oracle's 7-stage reasoning cadence).

Figure: Training and held-out validation cross-entropy loss trajectory during rank-16 language-backbone LoRA post-training of the 9.44B `LumineResearch/Lumine2-EN` model on SO-101 SASH demonstrations.

Despite mastering syntax and reasoning cadence, the frozen-vision 10B LoRA model still achieves 0/32 closed-loop successes, trailing the 6.15M Replicated Lumine 2 SASH model by 34.4 percentage points on the exact paired 32-episode subset (34.4% vs 0.0%, 95% CI [+18.8, +53.1] pp, exact McNemar $$p = 0.000977$$, Holm-adjusted $$p = 0.0127$$; Wilcoxon progress $$p = 7.9 \times 10^{-8}$$) while running ~29× slower per step (2134 ms versus 73.6 ms). The bottleneck is spatial vision rather than language grammar: keeping the 3D-RPG vision tower frozen on `120×320` dual-view inputs prevents the model from resolving the `±1.3 cm` lateral alignment corridor needed to close the parallel jaws around a 3 cm cube. In contrast, training end-to-end spatial visual representations (GroupNorm ResNet-18 + SpatialSoftmax + training-only keypoint grounding) achieves 6–16 mm unseen end-effector localization accuracy from raw pixels alone.

### H4: Horizon-Dependent Crossover Between Temporal Memory and Action-History Causal Confusion

Comparing `Replicated Lumine 2 SASH` (44.0% macro SR), `Instant Mode` (47.0% macro SR), and `Markov 1-Frame` (39.0% macro SR) uncovers a sharp task-horizon interaction rather than a uniform ranking:

- **Long-horizon multi-stage tasks (`multi_pick_place` and `arrange_line`, $$n = 50$$ paired episodes):** Temporal memory doubles completion rate. SASH achieves 32.0% versus 16.0% for Markov (+16.0 pp, 95% CI [+4.0, +28.0] pp, exact McNemar $$p = 0.0215$$), and the unbroken 10-frame Instant window achieves 34.0% versus 16.0% (+18.0 pp, 95% CI [+4.0, +32.0] pp, $$p = 0.0352$$). Without temporal context, a single frame cannot disambiguate which sequential pickup or transport phase is underway, causing Markov to stall at 4.0% on 3-cube `arrange_line`.
- **Short-horizon continuous precision (`stack_blocks`, $$n = 25$$):** The ordering reverses: Markov achieves 60.0%, Instant reaches 52.0%, and SASH drops to 28.0%. Two mechanisms explain this crossover. First, conditioning on recent executed actions induces mild action-history causal confusion during delicate single-object alignment (repeating the previous step's keystroke instead of reacting solely to millimeter pixel error). Second, SASH's sawtooth context reset discards the most recent 1–3 visual-servoing frames precisely at the `TRANSPORT -> LOWER -> RELEASE` thought transition above the blue cube, whereas Instant retains a continuous 10-frame motion trace.

Figure: (A) Horizon-scaling crossover between short-horizon reactive tasks and long-horizon multi-stage tasks for SASH, Instant, and Markov memory modes; (B) macro dense task progress and mean 5 Hz steps across all eight evaluated models.

### H5a: Wrist Camera Depth Grounding Halves Missed Grasps and Doubles Long-Horizon Success

Removing the wrist camera (`ablation_front_only`) degrades performance more strongly than any other single architectural ablation among the 6.15M models. Macro success drops from 44.0% to 37.0%, dense task progress drops significantly from 71.9% to 63.0% (Wilcoxon $$p < 0.05$$), long-horizon multi-stage success is cut in half from 32.0% to 16.0% ($$n = 50$$, exact McNemar $$p = 0.0386$$), and episode failure forensics reveal that missed-grasp stalls more than double from 16% to 36%. Because the front camera views the tabletop obliquely, depth uncertainty along its optical axis routinely causes jaw closures 1.5–2.5 cm short of or past the cube whenever the wrist close-up stream is absent.

Figure: Outcome and failure-mode forensics across all eight learned and pretrained models, showing that removing the wrist camera more than doubles missed-grasp stalls (36% vs 16% for SASH) and both frozen-vision 10B models remain bottlenecked at 100% missed grasp.

### H3 & H5b: Cartesian IK Versus Joint-Space KBM and Hybrid Mouse Versus Keyboard-Only

Contrary to a naive expectation that joint-space KBM or keyboard-only control would fail catastrophically once spatial visual grounding and DAgger are present, both ablations match primary SASH within sampling uncertainty on overall macro success rate: 44.0% versus 43.0% for Cartesian IK versus Joint-Space ($$p = 1.0$$) and 44.0% versus 42.0% for Mouse+KB versus Keyboard-Only ($$p = 0.864$$). Meaningful task-specific advantages still emerge beneath the macro average: Cartesian IK achieves four times higher completion than Joint-Space on the longest 3-cube task (`arrange_line`: 16.0% versus 4.0%), while continuous mouse offsets allow Hybrid Mouse+KB to complete episodes ~9% faster than discrete Keyboard-Only control (75.9 versus 82.9 mean 5 Hz steps) and reduce transit drops (10% versus 16%).

## 5. Limitations and Design Implications

Three concrete limitations delimit these findings. First, the 9.44B `Lumine2-EN` LoRA experiment kept the pretrained vision encoder frozen (following Lumine 2 Section 3.3) and was capped at 30 steps per episode due to 2.1 s/step unquantized HuggingFace BF16 inference latency; unfreezing the vision encoder or fine-tuning with spatial keypoint supervision and quantized FP8/SGLang serving remains an untested path to closing the 10B pixel-grounding gap. Second, while training-only auxiliary scene-keypoint supervision reduced pixel localization error without exposing any ground-truth state at inference time, pure imitation plus one round of DAgger still leaves a 46–49 percentage-point gap below the 93.0% oracle ceiling—concentrated in precision stacking (imprecise placement) and 3-cube line arrangement (partial multi-stage compounding error). Third, `ablation_instant` outperformed `replicated_lumine2_sash` on continuous stacking by avoiding sawtooth frame clears during delicate placement transitions, indicating that robotic SASH policies should preserve a short sliding overlap (e.g., 2–3 recent frames) across thought boundaries rather than clearing the entire recent buffer.

These remaining bottlenecks—millimeter precision stacking and fast multi-cube clearing under strict physics—directly motivate Experiment 2, where we apply reinforcement learning hillclimbing (`game-autoresearch`) to push closed-loop SO-101 manipulation past the scripted teacher ceiling.

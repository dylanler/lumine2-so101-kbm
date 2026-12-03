"""Closed-loop scripted Lumine 2 KBM Oracle Demonstrator for SO-101 MuJoCo tasks.

Produces authentic Lumine 2 wire-format action strings:
  [<|thought_start|>subtask reasoning<|thought_end|>]<|action_start|>dx dy wheel<|action_sep|>K1...K6<|action_end|>

Supports:
- Cartesian IK KBM emulator (both hybrid Mouse+Keyboard and Keyboard-only modes)
- Joint-space KBM emulator (for H3 control abstraction comparison)
- Adaptive Thinking sparse thoughts emitted only at subtask transitions (matching Lumine 2 SASH)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .emulator import SO101CartesianKBMEmulator, SO101JointKBMEmulator
from .protocol import NUM_CHUNK, format_lumine2_action
from .tasks import ARRANGE_TARGETS, SO101LumineEnv


def _encode_cartesian_delta_to_kbm(
    delta_xyz: np.ndarray,
    grip_cmd: str | None,  # "close", "open", or None
    cfg,
    enable_mouse: bool = True,
) -> tuple[int, int, int, list[list[str]]]:
    """Convert a desired 200 ms Cartesian displacement (m) + gripper intent into a
    Lumine 2 KBM batch (dx, dy, wheel, 6 key slices).

    Uses discrete keys (WASD + Space/Ctrl) across 0..6 slices for coarse motion and
    continuous mouse (dx, dy, wheel) for sub-step proportional residual alignment!
    """
    dx_w, dy_w, dz_w = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])

    def split_axis(val: float, step: float, pos_key: str, neg_key: str) -> tuple[list[str | None], float]:
        # Choose number of 33ms slices (0..6) to hold coarse key
        if abs(val) < (0.65 * step if enable_mouse else 0.45 * step):
            n_slices = 0
        else:
            n_slices = int(min(NUM_CHUNK, np.floor(abs(val) / step + (0.0 if enable_mouse else 0.5))))
        key = pos_key if val > 0 else neg_key
        seq: list[str | None] = [key if i < n_slices else None for i in range(NUM_CHUNK)]
        covered = (1.0 if val >= 0 else -1.0) * n_slices * step
        residual = val - covered
        return seq, residual

    # Remember screen-aligned mapping:
    # W -> -X (deeper), S -> +X (closer)
    # A -> -Y (left),   D -> +Y (right)
    # Space -> +Z (up), Ctrl -> -Z (down)
    seq_x, res_x = split_axis(dx_w, cfg.kb_xy_step, "S", "W")
    seq_y, res_y = split_axis(dy_w, cfg.kb_xy_step, "D", "A")
    seq_z, res_z = split_axis(dz_w, cfg.kb_z_step, "Space", "Ctrl")

    key_slices: list[list[str]] = []
    for i in range(NUM_CHUNK):
        ks: list[str] = []
        if seq_x[i]:
            ks.append(seq_x[i])  # type: ignore[arg-type]
        if seq_y[i]:
            ks.append(seq_y[i])  # type: ignore[arg-type]
        if seq_z[i]:
            ks.append(seq_z[i])  # type: ignore[arg-type]
        if grip_cmd == "close" and i < 4:
            ks.append("LB")
        elif grip_cmd == "open" and i < 4:
            ks.append("RB")
        key_slices.append(ks)

    if enable_mouse:
        # Residual -> continuous proportional mouse dx (+Y), dy (-Z), wheel (-X)
        m_dx = int(np.clip(round(res_y / cfg.mouse_dx_scale), -260, 260))
        m_dy = int(np.clip(round(-res_z / cfg.mouse_dy_scale), -260, 260))
        m_wh = int(np.clip(round(-res_x / cfg.wheel_x_scale), -45, 45))
    else:
        m_dx, m_dy, m_wh = 0, 0, 0

    return m_dx, m_dy, m_wh, key_slices


def _encode_joint_delta_to_kbm(
    delta_deg: np.ndarray,
    grip_cmd: str | None,
    cfg,
    enable_mouse: bool = True,
) -> tuple[int, int, int, list[list[str]]]:
    """Encode desired 200 ms joint deltas (deg for 5 joints) into Joint-Space KBM batch."""
    step = cfg.kb_joint_step_deg
    # Mapping: j0 A(-)/D(+), j1 W(-)/S(+), j2 Space(-)/Ctrl(+), j3 R(-)/F(+), j4 Q(-)/E(+)
    axes = [
        (0, "D", "A", enable_mouse),
        (1, "S", "W", enable_mouse),
        (2, "Ctrl", "Space", enable_mouse),
        (3, "F", "R", False),
        (4, "E", "Q", False),
    ]
    seqs: list[list[str | None]] = []
    residuals = np.zeros(5, dtype=np.float64)
    for idx, pos_k, neg_k, has_mouse in axes:
        val = float(delta_deg[idx])
        if abs(val) < (0.65 * step if has_mouse else 0.45 * step):
            n_s = 0
        else:
            n_s = int(min(NUM_CHUNK, np.floor(abs(val) / step + (0.0 if has_mouse else 0.5))))
        key = pos_k if val > 0 else neg_k
        seqs.append([key if i < n_s else None for i in range(NUM_CHUNK)])
        covered = (1.0 if val >= 0 else -1.0) * n_s * step
        residuals[idx] = val - covered

    key_slices: list[list[str]] = []
    for i in range(NUM_CHUNK):
        ks = [seqs[a][i] for a in range(5) if seqs[a][i] is not None]
        if grip_cmd == "close" and i < 4:
            ks.append("LB")
        elif grip_cmd == "open" and i < 4:
            ks.append("RB")
        key_slices.append(ks)  # type: ignore[arg-type]

    if enable_mouse:
        m_dx = int(np.clip(round(residuals[0] / cfg.mouse_deg_scale), -260, 260))
        m_dy = int(np.clip(round(residuals[1] / cfg.mouse_deg_scale), -260, 260))
        m_wh = int(np.clip(round(residuals[2] / cfg.wheel_deg_scale), -45, 45))
    else:
        m_dx, m_dy, m_wh = 0, 0, 0
    return m_dx, m_dy, m_wh, key_slices


@dataclass
class SubtaskGoal:
    cube_name: str
    target_xy: np.ndarray
    place_z: float
    label: str
    place_label: str


class SO101KBMOracle:
    """Finite-state closed-loop demonstrator emitting Lumine 2 thoughts + 30 Hz KBM strings."""

    PHASES = ("PRE_GRASP", "DESCEND", "GRASP", "LIFT", "MOVE_PLACE", "LOWER_PLACE", "RELEASE", "RETRACT")

    def __init__(self, env: SO101LumineEnv, include_thoughts: bool = True, action_noise_std: float = 0.0):
        self.env = env
        self.include_thoughts = include_thoughts
        self.action_noise_std = action_noise_std
        # Auxiliary Cartesian IK helper for computing target joints in joint_space control mode
        self._aux_ik = SO101CartesianKBMEmulator(env.world)
        self.goals: list[SubtaskGoal] = []
        self.goal_idx = 0
        self.phase = "PRE_GRASP"
        self.phase_steps = 0
        self._last_thought_key = ""

    def reset(self) -> None:
        self.goal_idx = 0
        self.phase = "PRE_GRASP"
        self.phase_steps = 0
        self._last_thought_key = ""
        self._aux_ik.sync_from_world()
        self.goals = self._build_goals()

    def _build_goals(self) -> list[SubtaskGoal]:
        tname = self.env.task_name
        box_xy = self.env.body_pos("box")[:2]
        if tname == "pick_place_red":
            return [SubtaskGoal("red_cube", box_xy, 0.068, "red cube", "green box")]
        if tname == "multi_pick_place":
            # Place red slightly toward -Y inside box and blue slightly toward +Y inside box so they don't collide
            return [
                SubtaskGoal("red_cube", box_xy + np.array([-0.014, -0.014]), 0.068, "red cube", "green box"),
                SubtaskGoal("blue_cube", box_xy + np.array([0.014, 0.014]), 0.068, "blue cube", "green box"),
            ]
        if tname == "arrange_line":
            return [
                SubtaskGoal("red_cube", ARRANGE_TARGETS["red_cube"][:2].copy(), 0.032, "red cube", "red target pad"),
                SubtaskGoal("blue_cube", ARRANGE_TARGETS["blue_cube"][:2].copy(), 0.032, "blue cube", "blue target pad"),
                SubtaskGoal("yellow_cube", ARRANGE_TARGETS["yellow_cube"][:2].copy(), 0.032, "yellow cube", "yellow target pad"),
            ]
        if tname == "stack_blocks":
            return [
                SubtaskGoal("red_cube", self.env.body_pos("blue_cube")[:2].copy(), 0.056, "red cube", "top of blue cube")
            ]
        raise ValueError(f"Unsupported task {tname}")

    def _current_target_xy(self, goal: SubtaskGoal) -> np.ndarray:
        if self.env.task_name == "stack_blocks":
            return self.env.body_pos("blue_cube")[:2].copy()
        return goal.target_xy

    def _phase_thought(self, goal: SubtaskGoal, phase: str) -> str:
        c, p = goal.label, goal.place_label
        templates = {
            "PRE_GRASP": f"Move above the {c} with gripper open to align for pickup.",
            "DESCEND": f"Aligned over the {c}; descend vertically onto it.",
            "GRASP": f"Jaws surround the {c}; close gripper with LB to grasp securely.",
            "LIFT": f"Grasped the {c}; lift straight up to clear obstacles.",
            "MOVE_PLACE": f"Transport the {c} horizontally over the {p}.",
            "LOWER_PLACE": f"Positioned above the {p}; lower the {c} into place.",
            "RELEASE": f"Open gripper with RB to release the {c} at the {p}.",
            "RETRACT": f"Lift gripper clear of the {c} and prepare for next stage.",
        }
        return templates[phase]

    def act(self, rng: np.random.Generator | None = None) -> tuple[str, dict]:
        if self.goal_idx >= len(self.goals):
            empty_ks = [[] for _ in range(NUM_CHUNK)]
            return format_lumine2_action(0, 0, 0, empty_ks), {
                "phase": "DONE", "goal_idx": self.goal_idx, "dx": 0, "dy": 0, "wheel": 0, "key_slices": empty_ks, "thought": ""
            }

        goal = self.goals[self.goal_idx]
        cpos = self.env.body_pos(goal.cube_name)
        ee = self.env.emulator.current_ee_pos()
        grp = self.env.emulator.current_gripper_opening()
        place_xy = self._current_target_xy(goal)

        # Grasp geometry for SO-101 gripperframe (3 cm cube center is at z=0.015)
        grasp_z = max(0.016, float(cpos[2]) + 0.002)
        hover_z = 0.115
        lift_z = 0.125 if self.env.task_name in ("pick_place_red", "multi_pick_place") else 0.105

        # Advance state machine based on physical state
        self.phase_steps += 1
        xy_to_cube = float(np.linalg.norm(ee[:2] - cpos[:2]))
        xy_to_place = float(np.linalg.norm(ee[:2] - place_xy))

        if self.phase == "PRE_GRASP":
            if xy_to_cube < 0.011 and abs(ee[2] - hover_z) < 0.018 and grp > 40.0:
                self.phase = "DESCEND"
                self.phase_steps = 0
        elif self.phase == "DESCEND":
            if xy_to_cube < 0.013 and ee[2] <= grasp_z + 0.011:
                self.phase = "GRASP"
                self.phase_steps = 0
            elif self.phase_steps > 12:
                self.phase = "GRASP"
                self.phase_steps = 0
        elif self.phase == "GRASP":
            if self.phase_steps >= 3 and grp < 26.0:
                self.phase = "LIFT"
                self.phase_steps = 0
        elif self.phase == "LIFT":
            if ee[2] >= lift_z - 0.016 or self.phase_steps >= 8:
                # Verify we actually lifted the cube; if dropped, re-attempt grasp!
                if cpos[2] < 0.028 and self.phase_steps >= 4:
                    self.phase = "PRE_GRASP"
                    self.phase_steps = 0
                else:
                    self.phase = "MOVE_PLACE"
                    self.phase_steps = 0
        elif self.phase == "MOVE_PLACE":
            if cpos[2] < 0.025 and xy_to_place > 0.045:
                # Dropped mid-transit -> re-grasp
                self.phase = "PRE_GRASP"
                self.phase_steps = 0
            elif xy_to_place < (0.009 if self.env.task_name == "stack_blocks" else 0.014):
                self.phase = "LOWER_PLACE"
                self.phase_steps = 0
        elif self.phase == "LOWER_PLACE":
            if abs(ee[2] - goal.place_z) < 0.012 or self.phase_steps >= 8:
                self.phase = "RELEASE"
                self.phase_steps = 0
        elif self.phase == "RELEASE":
            if self.phase_steps >= 3 and grp > 42.0:
                self.phase = "RETRACT"
                self.phase_steps = 0
        elif self.phase == "RETRACT":
            if ee[2] >= hover_z - 0.018 or self.phase_steps >= 6:
                self.goal_idx += 1
                self.phase = "PRE_GRASP"
                self.phase_steps = 0
                if self.goal_idx >= len(self.goals):
                    empty_ks = [[] for _ in range(NUM_CHUNK)]
                    return format_lumine2_action(0, 0, 0, empty_ks), {
                        "phase": "DONE", "goal_idx": self.goal_idx, "dx": 0, "dy": 0, "wheel": 0, "key_slices": empty_ks, "thought": ""
                    }
                goal = self.goals[self.goal_idx]
                cpos = self.env.body_pos(goal.cube_name)
                place_xy = self._current_target_xy(goal)

        # Compute desired target pose and gripper command for current phase
        grip_cmd: str | None = None
        if self.phase == "PRE_GRASP":
            tgt = np.array([cpos[0], cpos[1], hover_z])
            grip_cmd = "open" if grp < 48.0 else None
        elif self.phase == "DESCEND":
            tgt = np.array([cpos[0], cpos[1], grasp_z])
            grip_cmd = "open" if grp < 48.0 else None
        elif self.phase == "GRASP":
            tgt = np.array([cpos[0], cpos[1], grasp_z])
            grip_cmd = "close"
        elif self.phase == "LIFT":
            tgt = np.array([ee[0], ee[1], lift_z])
            grip_cmd = "close"
        elif self.phase == "MOVE_PLACE":
            tgt = np.array([place_xy[0], place_xy[1], lift_z])
            grip_cmd = "close"
        elif self.phase == "LOWER_PLACE":
            tgt = np.array([place_xy[0], place_xy[1], goal.place_z])
            grip_cmd = "close"
        elif self.phase == "RELEASE":
            tgt = np.array([place_xy[0], place_xy[1], goal.place_z + 0.004])
            grip_cmd = "open"
        else:  # RETRACT
            tgt = np.array([ee[0], ee[1], hover_z])
            grip_cmd = "open" if grp < 48.0 else None

        # Emit thought only on phase/goal transitions (sparse Adaptive Thinking)
        thought_key = f"{self.goal_idx}:{self.phase}"
        thought = ""
        if self.include_thoughts and thought_key != self._last_thought_key:
            thought = self._phase_thought(goal, self.phase)
            self._last_thought_key = thought_key

        # Convert target pose to KBM string according to active emulator (closed-loop on physical ee!)
        if isinstance(self.env.emulator, SO101CartesianKBMEmulator):
            # Compensate gravity sag & servo lag by closing the loop on physical ee position
            pos_err = tgt - ee
            # Blend slight damping with target_pos to avoid overshooting when servo is still moving
            delta = pos_err - 0.25 * (self.env.emulator.target_pos - ee)
            if self.action_noise_std > 0.0 and rng is not None:
                delta = delta + rng.normal(0.0, self.action_noise_std, size=3)
            dx, dy, wh, ks = _encode_cartesian_delta_to_kbm(
                delta, grip_cmd, self.env.emulator.cfg, enable_mouse=self.env.enable_mouse
            )
        elif isinstance(self.env.emulator, SO101JointKBMEmulator):
            # Solve desired IK pose and express as joint-space delta in degrees
            cur_j = self.env.emulator.target_joints
            desired_j = self._aux_ik.solve_ik_for_pose(
                tgt, target_roll_deg=0.0, target_gripper=cur_j[5], seed_q_rad=np.deg2rad(cur_j[:4])
            )
            delta_j = desired_j[:5] - cur_j[:5]
            dx, dy, wh, ks = _encode_joint_delta_to_kbm(
                delta_j, grip_cmd, self.env.emulator.cfg, enable_mouse=self.env.enable_mouse
            )
        else:
            raise TypeError(f"Unknown emulator {type(self.env.emulator)}")

        raw = format_lumine2_action(dx, dy, wh, ks, thought=thought if thought else None)
        meta = {
            "phase": self.phase,
            "goal_idx": self.goal_idx,
            "cube": goal.cube_name,
            "thought": thought,
            "dx": dx,
            "dy": dy,
            "wheel": wh,
            "key_slices": ks,
        }
        return raw, meta

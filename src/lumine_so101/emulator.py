"""Virtual Keyboard & Mouse ('Joystick') Emulators for controlling SO-101 in MuJoCo.

Translates Lumine 2's 30 Hz mouse/keyboard slices `((dx, dy, wheel), keys)` into
6-DOF SO-101 joint position targets (degrees for joints 0..4, 0..100 for gripper).

Implements two control emulators for controlled H3 evaluation:
1. `SO101CartesianKBMEmulator`: Game-style screen-aligned 3D Cartesian joystick using
   analytic MuJoCo Jacobian damped least-squares IK on `gripperframe` with top-down
   vertical pitch maintenance.
2. `SO101JointKBMEmulator`: Direct 6-DOF joint-velocity keyboard/mouse mapping (no IK).
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import numpy as np


@dataclass
class CartesianKBMConfig:
    # Per-33ms-slice keyboard speeds (at 30 Hz: 0.0030 m/slice = 0.09 m/s, 1.8 cm per 200ms step)
    kb_xy_step: float = 0.0030
    kb_z_step: float = 0.0035
    kb_roll_step_deg: float = 4.0
    # Continuous mouse sensitivity (meters per raw mouse count)
    mouse_dx_scale: float = 0.00012   # dx > 0 -> +Y (right on front screen)
    mouse_dy_scale: float = 0.00012   # dy > 0 -> -Z (down on front screen)
    wheel_x_scale: float = 0.00040    # wheel > 0 -> -X (deeper onto table)
    max_mouse_step_m: float = 0.006
    # Gripper open/close bounds (0..100 LeRobot scale)
    gripper_closed: float = 4.0
    gripper_open: float = 55.0
    gripper_step: float = 22.0
    # Workspace limits (meters in world frame)
    x_bounds: tuple[float, float] = (0.125, 0.335)
    y_bounds: tuple[float, float] = (-0.215, 0.215)
    z_bounds: tuple[float, float] = (0.010, 0.215)
    roll_bounds_deg: tuple[float, float] = (-150.0, 150.0)
    # Damped least squares IK parameters (position-first, gentle downward pitch alignment)
    ik_iters: int = 16
    ik_damping: float = 0.020
    ik_pitch_weight: float = 0.015
    ik_max_dq_rad: float = 0.20
    # Ablation flag: disable continuous mouse channel (keyboard-only H5 ablation)
    enable_mouse: bool = True


class SO101CartesianKBMEmulator:
    """Screen-aligned 3D Cartesian IK Joystick Emulator driven by Lumine 2 KBM slices."""

    def __init__(self, world, cfg: CartesianKBMConfig | None = None):
        self.world = world
        self.cfg = cfg or CartesianKBMConfig()
        self.model = world.model
        self.data = world.data
        self.site_id = self.model.site("gripperframe").id
        # DOF indices for the 4 positioning joints (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex)
        self.ik_joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
        self.ik_qadr = np.array([self.model.joint(n).qposadr[0] for n in self.ik_joints], dtype=int)
        self.ik_dofadr = np.array([self.model.joint(n).dofadr[0] for n in self.ik_joints], dtype=int)
        self.ik_lo = self.model.jnt_range[[self.model.joint(n).id for n in self.ik_joints], 0].copy()
        self.ik_hi = self.model.jnt_range[[self.model.joint(n).id for n in self.ik_joints], 1].copy()

        # Scratch MjData for clean kinematic IK solving without perturbing live physics state
        self._ik_data = mujoco.MjData(self.model)

        self.target_pos = np.zeros(3, dtype=np.float64)
        self.target_roll_deg = 0.0
        self.target_gripper = 55.0
        self._last_cmd_deg = np.zeros(6, dtype=np.float64)
        self.sync_from_world()

    def sync_from_world(self) -> None:
        """Align virtual joystick target with the arm's current physical gripperframe pose."""
        mujoco.mj_forward(self.model, self.data)
        self.target_pos = self.data.site_xpos[self.site_id].copy()
        self._clamp_target()
        state = self.world.joint_state()
        self.target_roll_deg = float(state[4])
        self.target_gripper = float(state[5])
        self._last_cmd_deg = state.astype(np.float64).copy()

    def _clamp_target(self) -> None:
        self.target_pos[0] = np.clip(self.target_pos[0], *self.cfg.x_bounds)
        self.target_pos[1] = np.clip(self.target_pos[1], *self.cfg.y_bounds)
        self.target_pos[2] = np.clip(self.target_pos[2], *self.cfg.z_bounds)
        self.target_roll_deg = float(np.clip(self.target_roll_deg, *self.cfg.roll_bounds_deg))
        self.target_gripper = float(np.clip(self.target_gripper, self.cfg.gripper_closed, self.cfg.gripper_open))

    def solve_ik_for_pose(
        self,
        target_pos: np.ndarray,
        target_roll_deg: float,
        target_gripper: float,
        seed_q_rad: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve 4D (xyz + vertical downward gripper axis) damped least-squares IK.

        Returns 6-element joint target in LeRobot units (deg x 5, gripper 0..100).
        """
        d = self._ik_data
        d.qpos[:] = self.data.qpos
        if seed_q_rad is not None:
            d.qpos[self.ik_qadr] = seed_q_rad

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        desired_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)  # gripperframe +X points straight down
        # Elbow-up nominal posture bias in radians (keeps elbow cleanly above table)
        q_nom = np.array([0.0, -0.55, 0.70, 1.35], dtype=np.float64)
        lam2 = self.cfg.ik_damping ** 2

        for _ in range(self.cfg.ik_iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            pos = d.site_xpos[self.site_id]
            mat = d.site_xmat[self.site_id].reshape(3, 3)
            cur_axis = mat[:, 0]  # gripper pointing vector

            err_pos = target_pos - pos
            # Orientation error: align cur_axis -> desired_axis ([0,0,-1])
            err_rot = np.cross(cur_axis, desired_axis)

            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.site_id)
            Jp = jacp[:, self.ik_dofadr]
            Jr = jacr[:, self.ik_dofadr]

            # Project rotation Jacobian to pitch error perpendicular to current axis
            w = self.cfg.ik_pitch_weight
            J = np.vstack([Jp, w * Jr])
            e = np.concatenate([err_pos, w * err_rot])

            # Damped least squares + gentle nullspace posture term
            JTJ = J.T @ J + lam2 * np.eye(4)
            q_cur = d.qpos[self.ik_qadr]
            posture_grad = 0.0004 * (q_nom - q_cur)
            dq = np.linalg.solve(JTJ, J.T @ e + posture_grad)
            # Uniformly scale step to preserve the exact Gauss-Newton descent direction
            max_abs = float(np.max(np.abs(dq)))
            if max_abs > self.cfg.ik_max_dq_rad:
                dq = dq * (self.cfg.ik_max_dq_rad / max_abs)

            q_next = np.clip(q_cur + dq, self.ik_lo, self.ik_hi)
            d.qpos[self.ik_qadr] = q_next
            if np.linalg.norm(err_pos) < 5e-4 and np.linalg.norm(err_rot) < 1e-2:
                break

        cmd = np.zeros(6, dtype=np.float64)
        cmd[:4] = np.rad2deg(d.qpos[self.ik_qadr])
        cmd[4] = target_roll_deg
        cmd[5] = target_gripper
        return cmd

    def apply_kbm_slice(
        self,
        mouse_slice: tuple[int, int, int],
        keys: list[str],
    ) -> np.ndarray:
        """Apply one 33 ms keyboard/mouse slice and return 6-DOF SO-101 joint target."""
        dx_m, dy_m, wheel_m = mouse_slice
        key_set = set(keys)

        # Coarse keyboard Cartesian velocity (screen-aligned to front camera)
        dpos = np.zeros(3, dtype=np.float64)
        if "w" in key_set:
            dpos[0] -= self.cfg.kb_xy_step  # deeper onto table (-X)
        if "s" in key_set:
            dpos[0] += self.cfg.kb_xy_step  # closer to front camera (+X)
        if "a" in key_set:
            dpos[1] -= self.cfg.kb_xy_step  # left on screen (-Y)
        if "d" in key_set:
            dpos[1] += self.cfg.kb_xy_step  # right on screen (+Y)
        if "space" in key_set or "r" in key_set:
            dpos[2] += self.cfg.kb_z_step   # up (+Z)
        if "ctrl" in key_set or "f" in key_set or "shift" in key_set:
            dpos[2] -= self.cfg.kb_z_step   # down (-Z)

        # Fine continuous proportional mouse micro-control
        if self.cfg.enable_mouse:
            m_dy_world = np.clip(dx_m * self.cfg.mouse_dx_scale, -self.cfg.max_mouse_step_m, self.cfg.max_mouse_step_m)
            m_dz_world = np.clip(-dy_m * self.cfg.mouse_dy_scale, -self.cfg.max_mouse_step_m, self.cfg.max_mouse_step_m)
            m_dx_world = np.clip(-wheel_m * self.cfg.wheel_x_scale, -self.cfg.max_mouse_step_m, self.cfg.max_mouse_step_m)
            dpos[0] += m_dx_world
            dpos[1] += m_dy_world
            dpos[2] += m_dz_world

        self.target_pos += dpos

        # Wrist roll
        if "q" in key_set:
            self.target_roll_deg -= self.cfg.kb_roll_step_deg
        if "e" in key_set:
            self.target_roll_deg += self.cfg.kb_roll_step_deg

        # Gripper open / close
        if "LMB" in key_set:
            self.target_gripper -= self.cfg.gripper_step
        elif "RMB" in key_set:
            self.target_gripper += self.cfg.gripper_step

        self._clamp_target()

        seed_q = np.deg2rad(self._last_cmd_deg[:4])
        cmd = self.solve_ik_for_pose(self.target_pos, self.target_roll_deg, self.target_gripper, seed_q_rad=seed_q)
        self._last_cmd_deg = cmd.copy()
        return cmd.astype(np.float32)

    def current_ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def current_gripper_opening(self) -> float:
        return float(self.world.joint_state()[5])


@dataclass
class JointKBMConfig:
    kb_joint_step_deg: float = 1.6
    mouse_deg_scale: float = 0.04
    wheel_deg_scale: float = 0.14
    max_mouse_deg: float = 2.5
    gripper_closed: float = 4.0
    gripper_open: float = 55.0
    gripper_step: float = 22.0
    enable_mouse: bool = True


class SO101JointKBMEmulator:
    """Direct Joint-Space KBM Emulator (no IK) for H3 control-abstraction ablation."""

    def __init__(self, world, cfg: JointKBMConfig | None = None):
        self.world = world
        self.cfg = cfg or JointKBMConfig()
        self.model = world.model
        self.data = world.data
        self.site_id = self.model.site("gripperframe").id
        self.lo_deg = np.rad2deg(world.lo).copy()
        self.hi_deg = np.rad2deg(world.hi).copy()
        self.lo_deg[5] = self.cfg.gripper_closed
        self.hi_deg[5] = self.cfg.gripper_open
        self.target_joints = np.zeros(6, dtype=np.float64)
        self.sync_from_world()

    def sync_from_world(self) -> None:
        mujoco.mj_forward(self.model, self.data)
        self.target_joints = self.world.joint_state().astype(np.float64).copy()
        self.target_joints = np.clip(self.target_joints, self.lo_deg, self.hi_deg)

    def apply_kbm_slice(
        self,
        mouse_slice: tuple[int, int, int],
        keys: list[str],
    ) -> np.ndarray:
        dx_m, dy_m, wheel_m = mouse_slice
        key_set = set(keys)
        dq = np.zeros(6, dtype=np.float64)
        s = self.cfg.kb_joint_step_deg

        # A/D -> shoulder_pan (-/+)
        if "a" in key_set:
            dq[0] -= s
        if "d" in key_set:
            dq[0] += s
        # W/S -> shoulder_lift (-/+)
        if "w" in key_set:
            dq[1] -= s
        if "s" in key_set:
            dq[1] += s
        # Space/Ctrl -> elbow_flex (-/+)
        if "space" in key_set:
            dq[2] -= s
        if "ctrl" in key_set:
            dq[2] += s
        # R/F -> wrist_flex (-/+)
        if "r" in key_set:
            dq[3] -= s
        if "f" in key_set:
            dq[3] += s
        # Q/E -> wrist_roll (-/+)
        if "q" in key_set:
            dq[4] -= s
        if "e" in key_set:
            dq[4] += s

        if self.cfg.enable_mouse:
            dq[0] += np.clip(dx_m * self.cfg.mouse_deg_scale, -self.cfg.max_mouse_deg, self.cfg.max_mouse_deg)
            dq[1] += np.clip(dy_m * self.cfg.mouse_deg_scale, -self.cfg.max_mouse_deg, self.cfg.max_mouse_deg)
            dq[2] += np.clip(wheel_m * self.cfg.wheel_deg_scale, -self.cfg.max_mouse_deg, self.cfg.max_mouse_deg)

        if "LMB" in key_set:
            dq[5] -= self.cfg.gripper_step
        elif "RMB" in key_set:
            dq[5] += self.cfg.gripper_step

        self.target_joints = np.clip(self.target_joints + dq, self.lo_deg, self.hi_deg)
        return self.target_joints.astype(np.float32)

    def current_ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def current_gripper_opening(self) -> float:
        return float(self.world.joint_state()[5])

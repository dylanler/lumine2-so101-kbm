"""Multi-task SO-101 MuJoCo benchmark speaking Lumine 2's 5 Hz obs / 30 Hz KBM protocol.

Tasks:
1. `pick_place_red`    : Pick up the red cube and place it inside the green box.
2. `multi_pick_place`  : Sequentially place both the red cube and blue cube into the green box.
3. `arrange_line`      : Arrange red, blue, and yellow cubes into a marked left-to-right row.
4. `stack_blocks`      : Pick up the red cube and stack it cleanly on top of the blue cube.

Uses the official Hugging Face / MuJoCo Menagerie `robotstudio_so101` model from
`external/so101-tabletop-mujoco`.
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import mujoco
import numpy as np

from .emulator import (
    CartesianKBMConfig,
    JointKBMConfig,
    SO101CartesianKBMEmulator,
    SO101JointKBMEmulator,
)
from .protocol import NUM_CHUNK, OBS_FPS, ACTION_FPS, empty_action_batch, parse_lumine2_output

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SO101_REPO = WORKSPACE_ROOT / "external" / "so101-tabletop-mujoco"
if str(SO101_REPO) not in sys.path:
    sys.path.insert(0, str(SO101_REPO))

import env as _so101_base  # noqa: E402

# Comfortable ready pose pointing vertically downward above the tabletop workspace
READY_HOME_DEG = (0.0, -32.0, 22.0, 82.0, 0.0, 55.0)

# Arrange-line visual target slot coordinates (x, y) in MuJoCo world frame
# Looking at front camera: -Y is left, +Y is right; green box sits at y ~ +0.135
ARRANGE_TARGETS = {
    "red_cube": np.array([0.230, -0.105, 0.015], dtype=np.float64),
    "blue_cube": np.array([0.230, -0.025, 0.015], dtype=np.float64),
    "yellow_cube": np.array([0.230, 0.055, 0.015], dtype=np.float64),
}

# Custom scene XML with optional subtle visual target pads for `arrange_line`
GENERATED_SCENES_DIR = WORKSPACE_ROOT / "artifacts" / "scenes"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    instruction: str
    max_obs_steps: int  # at 5 Hz (200 ms each)
    cube_order: tuple[str, ...]
    description: str


TASK_SPECS: dict[str, TaskSpec] = {
    "pick_place_red": TaskSpec(
        name="pick_place_red",
        instruction="Pick up the red cube and place it inside the green box.",
        max_obs_steps=60,  # 12.0 s = 360 30 Hz steps
        cube_order=("red_cube",),
        description="Single-cube pick and place into the green box.",
    ),
    "multi_pick_place": TaskSpec(
        name="multi_pick_place",
        instruction="Put the red cube and the blue cube into the green box.",
        max_obs_steps=115,  # 23.0 s = 690 30 Hz steps
        cube_order=("red_cube", "blue_cube"),
        description="Long-horizon sequential 2-cube clearing into the green box.",
    ),
    "arrange_line": TaskSpec(
        name="arrange_line",
        instruction="Arrange the red, blue, and yellow cubes onto their matching colored target pads in a horizontal row.",
        max_obs_steps=155,  # 31.0 s = 930 30 Hz steps
        cube_order=("red_cube", "blue_cube", "yellow_cube"),
        description="Place red, blue, and yellow cubes onto ordered target pads (left, center, right).",
    ),
    "stack_blocks": TaskSpec(
        name="stack_blocks",
        instruction="Pick up the red cube and stack it on top of the blue cube.",
        max_obs_steps=65,  # 13.0 s = 390 30 Hz steps
        cube_order=("red_cube", "blue_cube"),
        description="Precision pick-and-stack of the red cube onto the blue cube.",
    ),
}


def _ensure_arrange_scene_xml() -> Path:
    """Create a sibling MJCF scene inside external/so101-tabletop-mujoco with flat visual target pads."""
    out_path = SO101_REPO / "so101_tabletop_arrange.xml"
    if out_path.is_file():
        return out_path
    src = (SO101_REPO / "so101_tabletop.xml").read_text(encoding="utf-8")
    # Insert 3 thin non-colliding visual target pads on the table surface (z=0.0005)
    pad_xml = """
    <!-- Visual target pads for arrange_line task (non-colliding flat markers) -->
    <geom name="pad_red" type="box" size="0.022 0.022 0.0005" pos="0.230 -0.105 0.0005"
          rgba="0.95 0.25 0.22 0.45" contype="0" conaffinity="0"/>
    <geom name="pad_blue" type="box" size="0.022 0.022 0.0005" pos="0.230 -0.025 0.0005"
          rgba="0.20 0.42 0.95 0.45" contype="0" conaffinity="0"/>
    <geom name="pad_yellow" type="box" size="0.022 0.022 0.0005" pos="0.230 0.055 0.0005"
          rgba="0.95 0.80 0.15 0.45" contype="0" conaffinity="0"/>
"""
    patched = src.replace('<site name="so101_mount" pos="0 0 0"/>', '<site name="so101_mount" pos="0 0 0"/>' + pad_xml)
    out_path.write_text(patched, encoding="utf-8")
    return out_path


class SO101LumineEnv:
    """5 Hz Vision-In / 30 Hz Lumine-2 KBM-Out SO-101 Multi-Task MuJoCo Environment."""

    def __init__(
        self,
        task_name: str = "pick_place_red",
        control_mode: str = "cartesian_ik",  # "cartesian_ik" or "joint_space"
        enable_mouse: bool = True,
        view_mode: str = "multi_view",       # "multi_view" (front+wrist) or "front_only"
        render_width: int = 320,
        render_height: int = 240,
        hud_overlay: bool = False,
        max_obs_steps: int | None = None,
    ):
        if task_name not in TASK_SPECS:
            raise ValueError(f"Unknown task {task_name!r}; expected one of {list(TASK_SPECS)}")
        self.spec = TASK_SPECS[task_name]
        self.task_name = task_name
        self.control_mode = control_mode
        self.enable_mouse = enable_mouse
        self.view_mode = view_mode
        self.render_width = render_width
        self.render_height = render_height
        self.hud_overlay = hud_overlay
        self.max_obs_steps = max_obs_steps or self.spec.max_obs_steps

        scene_path = _ensure_arrange_scene_xml() if task_name == "arrange_line" else (SO101_REPO / "so101_tabletop.xml")

        # Keep joint & camera randomization in _World; _custom_task_layout handles all body poses cleanly
        randomize = {
            "joints": 1.5,
            "cameras": {"front": {"pos": [0.005, 0.005, 0.005]}},
        }
        self._base_env = _so101_base.SO101Env(
            scene=scene_path,
            fps=ACTION_FPS,
            episode_length=self.max_obs_steps * NUM_CHUNK + 60,
            observation_height=render_height,
            observation_width=render_width,
            cameras={"front": "front", "wrist": "wrist_cam"},
            instruction=self.spec.instruction,
            initial_joints=READY_HOME_DEG,
            randomize=randomize,
        )
        self.world = self._base_env._ensure_world()
        # Optimize software OSMesa rendering (8x faster, crisp shadow-free visuals)
        if os.environ.get("MUJOCO_GL", "osmesa") == "osmesa":
            m = self.world.model
            m.vis.quality.shadowsize = 0
            m.vis.quality.offsamples = 0
            m.light_castshadow[:] = 0
            m.mat_reflectance[:] = 0
            self.world.renderer.close()
            self.world.renderer = mujoco.Renderer(m, render_height, render_width)
        if control_mode == "cartesian_ik":
            self.emulator: Any = SO101CartesianKBMEmulator(
                self.world, CartesianKBMConfig(enable_mouse=enable_mouse)
            )
        elif control_mode == "joint_space":
            self.emulator = SO101JointKBMEmulator(
                self.world, JointKBMConfig(enable_mouse=enable_mouse)
            )
        else:
            raise ValueError(f"Unknown control_mode {control_mode!r}")

        self.obs_step = 0
        self.total_sim_steps = 0
        self.parse_errors = 0
        self.last_raw_action = ""

    def _custom_task_layout(self, rng: np.random.Generator) -> None:
        """Apply task-specific reachable, non-overlapping initial cube poses."""
        m, d = self.world.model, self.world.data
        box_id = m.body("box").id

        def set_free_body(name: str, xy: tuple[float, float], z: float = 0.015, yaw: float = 0.0) -> None:
            bid = m.body(name).id
            qadr = m.jnt_qposadr[m.body_jntadr[bid]]
            d.qpos[qadr : qadr + 3] = [xy[0], xy[1], z]
            d.qpos[qadr + 3 : qadr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        # Place box on the right (+Y), or move it out of the way for arrange_line / stack_blocks
        if self.task_name in ("pick_place_red", "multi_pick_place"):
            bx = 0.225 + rng.uniform(-0.015, 0.015)
            by = 0.130 + rng.uniform(-0.010, 0.010)
            m.body_pos[box_id] = [bx, by, 0.0]
            # Sample non-overlapping cubes in the left/center reachable zone
            cube_zones = {
                "red_cube": ((0.185, 0.265), (-0.115, 0.015)),
                "blue_cube": ((0.185, 0.265), (-0.125, 0.025)),
                "yellow_cube": ((0.175, 0.275), (-0.140, 0.035)),
                "green_cube": ((0.175, 0.275), (-0.140, 0.035)),
            }
            placed = [np.array([bx, by])]
            min_dists = [0.095]  # keep clear of box walls
            for cname in ("red_cube", "blue_cube", "yellow_cube", "green_cube"):
                xr, yr = cube_zones[cname]
                for _ in range(200):
                    xy = np.array([rng.uniform(*xr), rng.uniform(*yr)])
                    if all(np.linalg.norm(xy - p) > md for p, md in zip(placed, min_dists)):
                        break
                set_free_body(cname, (float(xy[0]), float(xy[1])), 0.015, float(rng.uniform(-0.35, 0.35)))
                placed.append(xy)
                min_dists.append(0.056)
        elif self.task_name == "arrange_line":
            # Move green box far back-right so table front is clear for the 3-pad row
            m.body_pos[box_id] = [0.35, 0.25, 0.0]
            # Start red, blue, yellow scrambled in the back-upper zone away from target pads (x=0.23)
            # Keep green_cube tucked out of the way
            set_free_body("green_cube", (0.34, -0.22), 0.015, 0.0)
            placed: list[np.ndarray] = []
            # Ensure cubes start displaced from ALL target pads (>= 5 cm away) and from each other
            all_pads = [ARRANGE_TARGETS[k][:2] for k in ("red_cube", "blue_cube", "yellow_cube")]
            for cname in ("red_cube", "blue_cube", "yellow_cube"):
                for _ in range(400):
                    xy = np.array([rng.uniform(0.165, 0.285), rng.uniform(-0.130, 0.095)])
                    if any(np.linalg.norm(xy - pad) < 0.052 for pad in all_pads):
                        continue
                    if all(np.linalg.norm(xy - p) > 0.054 for p in placed):
                        break
                set_free_body(cname, (float(xy[0]), float(xy[1])), 0.015, float(rng.uniform(-0.3, 0.3)))
                placed.append(xy)
        elif self.task_name == "stack_blocks":
            m.body_pos[box_id] = [0.35, 0.25, 0.0]
            set_free_body("green_cube", (0.34, -0.22), 0.015, 0.0)
            set_free_body("yellow_cube", (0.34, -0.15), 0.015, 0.0)
            # Blue base cube in central comfortable reach, red cube 7-12 cm away
            blue_xy = np.array([rng.uniform(0.205, 0.255), rng.uniform(-0.035, 0.045)])
            for _ in range(200):
                red_xy = np.array([rng.uniform(0.185, 0.265), rng.uniform(-0.115, 0.065)])
                dist = np.linalg.norm(red_xy - blue_xy)
                if 0.070 <= dist <= 0.130:
                    break
            set_free_body("blue_cube", (float(blue_xy[0]), float(blue_xy[1])), 0.015, float(rng.uniform(-0.25, 0.25)))
            set_free_body("red_cube", (float(red_xy[0]), float(red_xy[1])), 0.015, float(rng.uniform(-0.25, 0.25)))

        mujoco.mj_forward(m, d)
        # Settle physics briefly (5 steps) with arm holding READY_HOME_DEG
        ctrl = self.world.to_ctrl(np.array(READY_HOME_DEG, dtype=np.float64))
        d.qpos[self.world.qadr] = ctrl
        d.ctrl[self.world.actuators] = ctrl
        d.qvel[:] = 0.0
        mujoco.mj_step(m, d, nstep=5)

    def reset(self, seed: int | None = None, render: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        rng = np.random.default_rng(seed)
        self.world.reset(rng, self._base_env.initial_joints)
        self._custom_task_layout(rng)
        self.emulator.sync_from_world()
        self.obs_step = 0
        self.total_sim_steps = 0
        self.parse_errors = 0
        self.last_raw_action = ""
        obs = self.get_obs(render=render)
        info = self.evaluate_state()
        return obs, info

    def body_pos(self, name: str) -> np.ndarray:
        return self.world.data.xpos[self.world.model.body(name).id].copy()

    def _is_cube_in_box(self, cube_name: str) -> bool:
        d = self.world.data
        box_pos = d.xpos[self.world.box_body]
        box_rot = d.xmat[self.world.box_body].reshape(3, 3)
        cpos = self.body_pos(cube_name)
        local = (cpos - box_pos) @ box_rot
        return bool(np.all(np.abs(local[:2]) < 0.046) and local[2] < 0.060)

    def _is_cube_on_pad(self, cube_name: str, tol: float = 0.032) -> bool:
        cpos = self.body_pos(cube_name)
        target = ARRANGE_TARGETS[cube_name]
        return bool(np.linalg.norm(cpos[:2] - target[:2]) <= tol and cpos[2] < 0.030)

    def _is_red_stacked_on_blue(self) -> bool:
        rpos = self.body_pos("red_cube")
        bpos = self.body_pos("blue_cube")
        xy_err = float(np.linalg.norm(rpos[:2] - bpos[:2]))
        dz = float(rpos[2] - bpos[2])
        ee = self.emulator.current_ee_pos()
        # Require gripper released or lifted away from red cube so holding in air doesn't count
        released = self.emulator.current_gripper_opening() > 28.0 or np.linalg.norm(ee - rpos) > 0.035
        return bool(xy_err <= 0.022 and 0.022 <= dz <= 0.038 and bpos[2] < 0.025 and released)

    def evaluate_state(self) -> dict[str, Any]:
        """Compute task success, dense progress [0, 1], and diagnostic state metrics."""
        ee = self.emulator.current_ee_pos()
        grp = self.emulator.current_gripper_opening()
        red = self.body_pos("red_cube")
        blue = self.body_pos("blue_cube")
        yellow = self.body_pos("yellow_cube")
        box = self.body_pos("box")

        if self.task_name == "pick_place_red":
            in_box = self._is_cube_in_box("red_cube")
            # Dense progress: 0.35 reach, 0.30 lift/transport, 0.35 in box
            d_ee_red = float(np.linalg.norm(ee - red))
            d_red_box = float(np.linalg.norm(red[:2] - box[:2]))
            reach = max(0.0, 1.0 - d_ee_red / 0.25)
            trans = max(0.0, 1.0 - d_red_box / 0.28)
            progress = 1.0 if in_box else float(0.30 * reach + 0.55 * trans)
            success = in_box and (grp > 25.0 or ee[2] > 0.075)
            extra = {"red_in_box": in_box, "red_to_box_m": d_red_box}
        elif self.task_name == "multi_pick_place":
            r_in = self._is_cube_in_box("red_cube")
            b_in = self._is_cube_in_box("blue_cube")
            n_in = int(r_in) + int(b_in)
            d_r = 0.0 if r_in else float(np.linalg.norm(red[:2] - box[:2]))
            d_b = 0.0 if b_in else float(np.linalg.norm(blue[:2] - box[:2]))
            progress = (
                0.5 * (1.0 if r_in else 0.8 * max(0.0, 1.0 - d_r / 0.28))
                + 0.5 * (1.0 if b_in else 0.8 * max(0.0, 1.0 - d_b / 0.28))
            )
            success = r_in and b_in and (grp > 25.0 or ee[2] > 0.075)
            extra = {"cubes_in_box": n_in, "red_in_box": r_in, "blue_in_box": b_in}
        elif self.task_name == "arrange_line":
            flags = {c: self._is_cube_on_pad(c) for c in ("red_cube", "blue_cube", "yellow_cube")}
            dists = {c: float(np.linalg.norm(self.body_pos(c)[:2] - ARRANGE_TARGETS[c][:2])) for c in flags}
            n_ok = sum(flags.values())
            progress = float(
                np.mean([1.0 if flags[c] else 0.8 * max(0.0, 1.0 - dists[c] / 0.22) for c in flags])
            )
            success = all(flags.values()) and (grp > 25.0 or ee[2] > 0.070)
            extra = {"pads_matched": n_ok, "mean_pad_err_m": float(np.mean(list(dists.values())))}
        elif self.task_name == "stack_blocks":
            stacked = self._is_red_stacked_on_blue()
            xy_err = float(np.linalg.norm(red[:2] - blue[:2]))
            dz = float(red[2] - blue[2])
            if stacked:
                progress = 1.0
            else:
                align = max(0.0, 1.0 - xy_err / 0.16)
                lift = np.clip((red[2] - 0.015) / 0.035, 0.0, 1.0)
                progress = float(0.65 * align + 0.25 * lift)
            success = stacked
            extra = {"stacked": stacked, "stack_xy_err_m": xy_err, "stack_dz_m": dz}
        else:
            success, progress, extra = False, 0.0, {}

        return {
            "is_success": bool(success),
            "progress": float(np.clip(progress, 0.0, 1.0)),
            "obs_step": self.obs_step,
            "ee_pos": ee.tolist(),
            "gripper": float(grp),
            **extra,
        }

    def _compose_frame(self, front: np.ndarray, wrist: np.ndarray | None) -> np.ndarray:
        """Compose RGB frame matching view_mode without re-rendering cameras."""
        if self.view_mode == "front_only" or wrist is None:
            frame = front
        else:
            frame = np.concatenate([front, wrist], axis=1)

        if self.hud_overlay:
            frame = frame.copy()
            h, w = frame.shape[:2]
            bar_h = max(24, h // 10)
            overlay = np.zeros((bar_h, w, 3), dtype=np.uint8)
            overlay[:] = (22, 26, 32)
            grp_txt = "CLOSED" if self.emulator.current_gripper_opening() < 25.0 else "OPEN"
            txt = f"TASK: {self.spec.instruction[:68]} | GRIP: {grp_txt} | WASD+Space/Ctrl+Mouse+LB/RB"
            cv2.putText(overlay, txt, (8, int(bar_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
            frame = np.concatenate([overlay, frame], axis=0)
        return frame

    def render_composite(self) -> np.ndarray:
        front = self.world.render("front")
        wrist = None if self.view_mode == "front_only" else self.world.render("wrist_cam")
        return self._compose_frame(front, wrist)

    def get_obs(self, render: bool = True) -> dict[str, Any]:
        if render:
            front = self.world.render("front")
            wrist = None if self.view_mode == "front_only" else self.world.render("wrist_cam")
            composite = self._compose_frame(front, wrist)
        else:
            front, wrist, composite = None, None, None
        return {
            "frame": composite,
            "front": front,
            "wrist": wrist,
            "joint_state": self.world.joint_state(),
            "ee_pos": self.emulator.current_ee_pos().astype(np.float32),
            "instruction": self.spec.instruction,
            "obs_step": self.obs_step,
        }

    def step_lumine2_string(
        self,
        raw_action_str: str,
        render: bool = True,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Execute one 200 ms Lumine 2 action string (6 x 33 ms slices at 30 Hz)."""
        self.last_raw_action = raw_action_str
        parse_ok = True
        thought = ""
        mouse_header = (0, 0, 0)
        try:
            thought, slices, mouse_header = parse_lumine2_output(raw_action_str)
        except ValueError:
            parse_ok = False
            self.parse_errors += 1
            slices = empty_action_batch()

        for mouse_slice, keys in slices:
            joint_cmd = self.emulator.apply_kbm_slice(mouse_slice, keys)
            self.world.data.ctrl[self.world.actuators] = self.world.to_ctrl(joint_cmd)
            mujoco.mj_step(self.world.model, self.world.data, nstep=self.world.substeps)
            self.total_sim_steps += 1

        self.obs_step += 1
        obs = self.get_obs(render=render)
        info = self.evaluate_state()
        info["parse_ok"] = parse_ok
        info["thought"] = thought
        info["mouse_header"] = mouse_header
        terminated = bool(info["is_success"])
        truncated = bool(self.obs_step >= self.max_obs_steps and not terminated)
        return obs, float(info["progress"]), terminated, truncated, info

    def close(self) -> None:
        self._base_env.close()

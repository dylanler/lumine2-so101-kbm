"""Lumine 2 wire protocol, action parser/formatter, system prompts, and SASH memory.

Faithfully mirrors LumineResearch/Lumine2:
- 5 Hz visual observation stream (200 ms per turn)
- 30 Hz keyboard & mouse output stream (6 slices x 33 ms per turn)
- Wire format:
    [<|thought_start|>...<|thought_end|>]<|action_start|>dx dy wheel<|action_sep|>K1<|action_sep|>K2<|action_sep|>K3<|action_sep|>K4<|action_sep|>K5<|action_sep|>K6<|action_end|>
- Sliding-And-Sawtooth Hybrid (SASH) two-timescale episodic + recent memory.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

OBS_FPS = 5
ACTION_FPS = 30
NUM_CHUNK = ACTION_FPS // OBS_FPS  # 6 slices per 200 ms step

ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
ACTION_SEP = "<|action_sep|>"
THOUGHT_START = "<|thought_start|>"
THOUGHT_END = "<|thought_end|>"

MAX_MOUSE_DELTA = 10_000
MAX_WHEEL_DELTA = 120

ALLOWED_KEYS = (
    "LB", "RB", "MB",
    "Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
    "Caps", "Esc", "Alt", "Ctrl", "Shift", "RAlt", "RCtrl", "RShift",
    "Space", "Tab", "Backspace", "Enter",
    "PrintScreen", "Insert", "Delete",
    "Home", "End", "PageUp", "PageDown", "Left", "Up", "Right", "Down",
    ";", "=", ",", "-", ".", "/", "`", "[", "\\", "]", "'",
)

# Canonical lowercase input mapping matching Lumine2 client/lumine2_client/model/action_protocol.py
FORMAT_MAPPING = {
    "LB": "LMB", "RB": "RMB", "MB": "MMB",
    "Zero": "0", "One": "1", "Two": "2", "Three": "3", "Four": "4",
    "Five": "5", "Six": "6", "Seven": "7", "Eight": "8", "Nine": "9",
    **{c: c.lower() for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    **{f"F{i}": f"f{i}" for i in range(1, 13)},
    "Caps": "capslock", "Esc": "esc", "Escape": "esc",
    "Alt": "alt", "Ctrl": "ctrl", "Shift": "shift",
    "LALT": "alt", "LCTRL": "ctrl", "LSHIFT": "shift",
    "RAlt": "altright", "RCtrl": "ctrlright", "RShift": "shiftright",
    "Space": "space", "Tab": "tab", "Backspace": "backspace", "Enter": "enter",
    "PrintScreen": "printscreen", "Insert": "insert", "Delete": "delete",
    "PageUp": "pageup", "PageDown": "pagedown", "End": "end", "Home": "home",
    "Left": "left", "Up": "up", "Right": "right", "Down": "down",
    ";": ";", "=": "=", ",": ",", "-": "-", ".": ".", "/": "/", "`": "`",
    "[": "[", "\\": "\\", "]": "]", "'": "'",
}

_KEY_TO_CANONICAL = {k.casefold(): v for k, v in FORMAT_MAPPING.items()}
_KEY_TO_CANONICAL.update({v.casefold(): v for v in FORMAT_MAPPING.values()})
_CANONICAL_TO_PROTOCOL = {v: k for k, v in FORMAT_MAPPING.items() if k in ALLOWED_KEYS}
_INTEGER_RE = re.compile(r"[+-]?[0-9]+\Z")
_THOUGHT_RE = re.compile(r"<\|thought_start\|>(.*?)<\|thought_end\|>", re.DOTALL)


def empty_action_batch() -> list[tuple[tuple[int, int, int], list[str]]]:
    return [((0, 0, 0), []) for _ in range(NUM_CHUNK)]


def split_evenly(total: int, chunk_count: int = NUM_CHUNK) -> list[int]:
    base, remainder = divmod(abs(int(total)), chunk_count)
    sign = 1 if total >= 0 else -1
    return [sign * (base + (i < remainder)) for i in range(chunk_count)]


def _strip_qwen_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        text = text.rsplit("<think>", 1)[0]
    return text.replace("</think>", "")


def parse_lumine2_output(
    raw_string: str,
) -> tuple[str, list[tuple[tuple[int, int, int], list[str]]], tuple[int, int, int]]:
    """Parse a Lumine 2 wire-format string into (thought, 6 action slices, (dx, dy, wheel)).

    Raises ValueError on malformed outputs, matching Lumine 2's strict protocol.
    """
    if not isinstance(raw_string, str):
        raise ValueError("Model output must be a string")
    raw_string = raw_string.removesuffix("<|im_end|>").strip()
    if raw_string.count(ACTION_START) != 1 or raw_string.count(ACTION_END) != 1:
        raise ValueError("Model output must contain exactly one complete action block")
    thought_part, _, remainder = raw_string.partition(ACTION_START)
    body, end_marker, trailing = remainder.partition(ACTION_END)
    if not end_marker or trailing.strip():
        raise ValueError("Action block must terminate cleanly with <|action_end|>")
    parts = body.split(ACTION_SEP)
    slices = parts[1:]
    if not 1 <= len(slices) <= NUM_CHUNK:
        raise ValueError(f"Action block must contain 1..{NUM_CHUNK} keyboard slices, got {len(slices)}")

    mouse_tokens = parts[0].split()
    if len(mouse_tokens) != 3 or any(_INTEGER_RE.fullmatch(t) is None for t in mouse_tokens):
        raise ValueError(f"Mouse header must be 3 ints (dx dy wheel), got {parts[0]!r}")
    dx, dy, wheel = (int(t) for t in mouse_tokens)
    if abs(dx) > MAX_MOUSE_DELTA or abs(dy) > MAX_MOUSE_DELTA or abs(wheel) > MAX_WHEEL_DELTA:
        raise ValueError(f"Mouse/wheel out of bounds: {(dx, dy, wheel)}")

    keyboards: list[list[str]] = []
    for kslice in slices:
        keys = []
        for token in kslice.split():
            canonical = _KEY_TO_CANONICAL.get(token.casefold())
            if canonical is None:
                raise ValueError(f"Unsupported Lumine 2 key: {token!r}")
            keys.append(canonical)
        keyboards.append(keys)
    while len(keyboards) < NUM_CHUNK:
        keyboards.append([])

    dx_s = split_evenly(dx, NUM_CHUNK)
    dy_s = split_evenly(dy, NUM_CHUNK)
    wh_s = split_evenly(wheel, len(slices)) + [0] * (NUM_CHUNK - len(slices))
    actions = [((dx_s[i], dy_s[i], wh_s[i]), keyboards[i]) for i in range(NUM_CHUNK)]

    cleaned = _strip_qwen_thinking(thought_part)
    m = _THOUGHT_RE.search(cleaned)
    if m:
        thought = m.group(1).strip()
    else:
        thought = (
            cleaned.replace("<|im_start|>", "")
            .replace(THOUGHT_START, "")
            .replace(THOUGHT_END, "")
            .strip()
        )
    return thought, actions, (dx, dy, wheel)


def format_lumine2_action(
    dx: int,
    dy: int,
    wheel: int,
    key_slices: Sequence[Sequence[str]],
    thought: str | None = None,
) -> str:
    """Format a 200 ms action batch into Lumine 2's exact wire-format token string."""
    if len(key_slices) != NUM_CHUNK:
        raise ValueError(f"Expected {NUM_CHUNK} key slices, got {len(key_slices)}")
    dx_i = int(max(-MAX_MOUSE_DELTA, min(MAX_MOUSE_DELTA, round(dx))))
    dy_i = int(max(-MAX_MOUSE_DELTA, min(MAX_MOUSE_DELTA, round(dy))))
    wh_i = int(max(-MAX_WHEEL_DELTA, min(MAX_WHEEL_DELTA, round(wheel))))

    formatted_slices = []
    for keys in key_slices:
        proto_keys = []
        for k in keys:
            if k in ALLOWED_KEYS:
                proto_keys.append(k)
            else:
                canon = _KEY_TO_CANONICAL.get(k.casefold())
                if canon is None or canon not in _CANONICAL_TO_PROTOCOL:
                    raise ValueError(f"Unknown key {k!r}")
                proto_keys.append(_CANONICAL_TO_PROTOCOL[canon])
        formatted_slices.append(" " + " ".join(proto_keys) if proto_keys else "")

    action_str = (
        f"{ACTION_START}{dx_i} {dy_i} {wh_i}"
        + "".join(f"{ACTION_SEP}{s}" for s in formatted_slices)
        + ACTION_END
    )
    if thought and thought.strip():
        return f"{THOUGHT_START}{thought.strip()}{THOUGHT_END}{action_str}"
    return action_str


@dataclass
class SASHMemory:
    """Sliding-And-Sawtooth Hybrid (SASH) two-timescale memory from Lumine 2.

    - Upper sliding episodic memory: holds up to `max_reasoning_rounds` (image, thought, action)
      entries capturing long-horizon subtask transitions.
    - Lower sawtooth recent memory: holds up to `max_action_frames` continuous 5 Hz
      observation-action turns; clears whenever a new thought is emitted (sawtooth reset).
    - Supports three operating modes for controlled ablations:
      * 'sash': full Lumine 2 Adaptive Thinking + SASH two-timescale memory
      * 'instant': sliding window of recent frames, no reasoning episodes
      * 'markov': 1-frame memoryless baseline (0 prior history turns)
    """

    mode: str = "sash"
    max_reasoning_rounds: int = 15
    max_action_frames: int = 120
    force_thinking_steps: int = 120
    reasoning_episodes: list[dict[str, Any]] = field(default_factory=list)
    recent_frames: list[dict[str, Any]] = field(default_factory=list)
    steps_since_thought: int = 0
    total_sawtooth_resets: int = 0

    def reset(self) -> None:
        self.reasoning_episodes.clear()
        self.recent_frames.clear()
        self.steps_since_thought = 0
        self.total_sawtooth_resets = 0

    def should_force_thought(self) -> bool:
        if self.mode != "sash" or self.force_thinking_steps <= 0:
            return False
        return self.steps_since_thought >= self.force_thinking_steps

    def append_turn(self, obs_record: Any, reply: str, thought: str = "") -> bool:
        """Append completed turn. Returns True if a sawtooth reset occurred."""
        if self.mode == "markov":
            self.recent_frames.clear()
            self.reasoning_episodes.clear()
            return False

        entry = {"obs": obs_record, "reply": reply, "thought": thought}
        if self.mode == "sash" and thought.strip():
            if self.max_reasoning_rounds > 0:
                self.reasoning_episodes.append(entry)
                self.reasoning_episodes = self.reasoning_episodes[-self.max_reasoning_rounds:]
            self.recent_frames.clear()
            self.steps_since_thought = 0
            self.total_sawtooth_resets += 1
            return True

        self.recent_frames.append(entry)
        if len(self.recent_frames) > self.max_action_frames:
            self.recent_frames = self.recent_frames[-self.max_action_frames:]
        self.steps_since_thought += 1
        return False

    def get_context_turns(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (episodic_reasoning_turns, continuous_recent_turns)."""
        if self.mode == "markov":
            return [], []
        if self.mode == "instant":
            return [], list(self.recent_frames)
        return list(self.reasoning_episodes), list(self.recent_frames)


def build_so101_system_prompt(
    instruction: str,
    control_mode: str = "cartesian_ik",
    operating_mode: str = "reasoning",
    history_rounds: int = 15,
) -> str:
    """Build a Lumine 2 game system prompt tailored for SO-101 tabletop robot control."""
    if control_mode == "cartesian_ik":
        controls_block = """**Current game**
SO-101 Tabletop Robot Arm Simulator (MuJoCo)

**Basic controls for the current game**
The screen shows two views side by side: LEFT is the Front tabletop view (looking toward the turquoise SO-101 robot arm), RIGHT is the Wrist gripper camera view (looking straight down between the gripper jaws).
End-effector movement (screen-aligned Cartesian joystick via Inverse Kinematics):
Move deeper onto table (away from front camera, -X): W
Move closer to front camera (+X): S
Move left on screen (-Y): A
Move right on screen (+Y, toward green box): D
Lift gripper up (+Z): Space
Lower gripper down (-Z): Ctrl
Fine proportional horizontal move (left/right on screen): Mouse dx (dx>0 right, dx<0 left)
Fine proportional vertical move (up/down on screen): Mouse dy (dy>0 down, dy<0 up)
Fine proportional depth move (deeper/closer): Mouse wheel (wheel>0 deeper, wheel<0 closer)
Rotate wrist counter-clockwise: Q
Rotate wrist clockwise: E
Close gripper / Grasp cube (hold): LB
Open gripper / Release cube (hold): RB"""
    else:
        controls_block = """**Current game**
SO-101 Tabletop Robot Arm Simulator (MuJoCo, Joint-Space Control)

**Basic controls for the current game**
The screen shows two views side by side: LEFT is the Front tabletop view, RIGHT is the Wrist gripper camera view.
Direct 6-DOF joint velocity controls:
Shoulder pan left/right: A / D (fine: Mouse dx)
Shoulder lift down/up: W / S (fine: Mouse dy)
Elbow flex up/down: Space / Ctrl (fine: Mouse wheel)
Wrist pitch down/up: R / F
Wrist roll CCW/CW: Q / E
Close gripper / Grasp (hold): LB
Open gripper / Release (hold): RB"""

    if operating_mode == "reasoning":
        mode_block = f"""**Operating mode**
Adaptive Thinking

**Overall objective**
{instruction}

**Reasoning history**
Up to {history_rounds} previous reasoning rounds follow in chronological order, from oldest to newest. Each round contains the images, actions, and reasoning from that time. Intermediate frames with actions only and no reasoning are omitted. The most recent reasoning round represents the current plan; continue following it by default, and replan when a subtask completes or the scene changes."""
    else:
        mode_block = f"""**Operating mode**
Instant

**Current objective**
{instruction}"""

    return f"""You are an experienced PC gamer and precision teleoperator with advanced keyboard and mouse skills. You understand 3D spatial alignment and timing, quickly identify objects and gripper alignment in real-time video frames, and output precise 200 ms control batches based on the current objective.

You receive consecutive historical images sampled at 200 ms intervals (5 Hz), along with their corresponding executed actions. Use the historical images, historical actions, current image, and current objective to plan the next 200 ms of input. Each action contains 6 time slices spaced 33 ms apart (30 Hz); the input for each slice remains active for 33 ms until the next slice begins.

You have two operating modes:

1. Instant mode
- Always output actions only.
- Do not output any reasoning.

2. Adaptive Thinking mode
- Output actions only by default.
- Output reasoning only when the situation changes significantly, a subtask finishes, or you need to reassess the objective or adjust your tactics.
- Whenever you output reasoning, you must also output actions.

**Output format**
- In Instant mode, or when reasoning is unnecessary in Adaptive Thinking mode:
<|action_start|>dx dy wheel<|action_sep|> k1 k2<|action_sep|> k3<|action_sep|> k4<|action_sep|> k5<|action_sep|> k6<|action_sep|> k7<|action_end|>

- When reasoning is necessary in Adaptive Thinking mode:
<|thought_start|>reasoning text<|thought_end|><|action_start|>dx dy wheel<|action_sep|> k1 k2<|action_sep|> k3<|action_sep|> k4<|action_sep|> k5<|action_sep|> k6<|action_sep|> k7<|action_end|>

**Instructions**
1. Always output keyboard and mouse actions inside <|action_start|> and <|action_end|>.
2. In Adaptive Thinking mode, output reasoning only when necessary, inside <|thought_start|> and <|thought_end|>.
3. Mouse movement: specify relative integer displacement dx, dy and scroll wheel.
- dx>0 moves right; dx<0 moves left.
- dy>0 moves down; dy<0 moves up.
- wheel>0 scrolls deeper; wheel<0 scrolls closer.
4. Key sequence: after mouse movement, provide exactly 6 groups of keys, each covering 33 ms, separated by <|action_sep|>. Leave empty groups blank while retaining <|action_sep|>.
5. Use key names exactly as listed under "Valid key names".
6. Output only a single string in the required format, with no line breaks or explanations.

**Valid key names**
- Mouse buttons: LB RB MB
- Number keys: Zero One Two Three Four Five Six Seven Eight Nine
- Letter keys: A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
- Function keys: F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12
- Control keys: Caps Esc Alt Ctrl Shift RAlt RCtrl RShift Space Tab Backspace Enter
- Navigation keys: Home End PageUp PageDown Left Up Right Down

{controls_block}

{mode_block}"""

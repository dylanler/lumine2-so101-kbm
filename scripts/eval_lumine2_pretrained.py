"""Evaluate real pretrained LumineResearch/Lumine2-EN (Qwen3.5-9B, 10B) on SO-101 MuJoCo tasks.

Supports both:
- Zero-shot evaluation (H1): raw LumineResearch/Lumine2-EN prompted with SO-101 KBM controls + SASH memory
- LoRA-adapted evaluation (H2): LumineResearch/Lumine2-EN + PEFT LoRA fine-tuned on SO-101 KBM demos

Uses exact Lumine 2 5 Hz observation -> 30 Hz 6-slice KBM string protocol parsed by `parse_lumine2_output`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", "/home/user/hf_cache")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from lumine_so101.protocol import (
    SASHMemory,
    build_so101_system_prompt,
    parse_lumine2_output,
)
from lumine_so101.tasks import SO101LumineEnv, TASK_SPECS


def build_chat_messages(
    system_prompt: str,
    sash: SASHMemory,
    current_img: Image.Image,
    max_recent_ctx: int = 4,
    max_ep_ctx: int = 4,
) -> list[dict[str, Any]]:
    """Construct Qwen3.5 / Lumine 2 multimodal chat history respecting SASH memory."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
    ep_turns, rec_turns = sash.get_context_turns()
    for turn in ep_turns[-max_ep_ctx:] + rec_turns[-max_recent_ctx:]:
        messages.append({"role": "user", "content": [{"type": "image", "image": turn["obs"]}]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": turn["reply"]}]})
    messages.append({"role": "user", "content": [{"type": "image", "image": current_img}]})
    return messages


def classify_failure(task_name: str, info: dict[str, Any], max_cube_z: float) -> str:
    if info["is_success"]:
        return "SUCCESS"
    if task_name in ("multi_pick_place", "arrange_line"):
        if info.get("cubes_in_box", info.get("pads_matched", 0)) >= 1:
            return "PARTIAL_MULTI_STAGE"
    if max_cube_z < 0.030:
        return "MISSED_GRASP"
    if task_name == "pick_place_red" and info.get("red_to_box_m", 1.0) < 0.065:
        return "IMPRECISE_PLACEMENT"
    if task_name == "stack_blocks" and info.get("stack_xy_err_m", 1.0) < 0.045:
        return "IMPRECISE_PLACEMENT"
    return "DROPPED_IN_TRANSIT"


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="/home/user/hf_cache/Lumine2-EN")
    parser.add_argument("--lora-path", type=str, default=None)
    parser.add_argument("--variant-name", type=str, default="lumine2_en_zeroshot")
    parser.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()))
    parser.add_argument("--n-seeds", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on 5 Hz steps per episode")
    parser.add_argument("--render-w", type=int, default=224)
    parser.add_argument("--render-h", type=int, default=168)
    parser.add_argument("--hud", action="store_true", default=False)
    parser.add_argument("--max-recent-ctx", type=int, default=3)
    parser.add_argument("--max-ep-ctx", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.85, help="Official Lumine 2 uses sampling (temp~0.85-1.0, top_p=0.95)")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true", default=False)
    parser.add_argument("--out-path", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading Lumine 2 model from {args.model_path} (lora={args.lora_path})...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    if args.lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora_path)
        model = model.merge_and_unload()
        print(f"Merged LoRA adapter from {args.lora_path}", flush=True)
    model.eval()
    print(f"Model loaded in {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    tok = processor.tokenizer
    action_end_ids = tok.encode("<|action_end|>", add_special_tokens=False)
    eos_ids = list({tok.eos_token_id, *(action_end_ids if len(action_end_ids) == 1 else [])})
    print(f"Stop/EOS token IDs: {eos_ids}", flush=True)

    seeds = list(range(1000, 1000 + args.n_seeds))
    all_episodes: list[dict[str, Any]] = []
    out_path = Path(args.out_path or f"artifacts/evals/{args.variant_name}_episodes.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for task_name in args.tasks:
        max_steps = args.max_steps or TASK_SPECS[task_name].max_obs_steps
        env = SO101LumineEnv(
            task_name=task_name,
            control_mode="cartesian_ik",
            enable_mouse=True,
            view_mode="multi_view",
            render_width=args.render_w,
            render_height=args.render_h,
            hud_overlay=args.hud,
            max_obs_steps=max_steps,
        )
        sys_prompt = build_so101_system_prompt(
            instruction=env.spec.instruction,
            control_mode="cartesian_ik",
            operating_mode="reasoning",
            history_rounds=args.max_ep_ctx,
        )

        for seed in tqdm(seeds, desc=f"{args.variant_name}:{task_name}"):
            obs, info = env.reset(seed=seed, render=True)
            sash = SASHMemory(mode="sash", max_reasoning_rounds=args.max_ep_ctx, max_action_frames=args.max_recent_ctx)
            latencies = []
            parse_oks = 0
            n_thoughts = 0
            key_counter: Counter = Counter()
            mouse_mags = []
            sample_thoughts = []
            sample_raw = []
            max_cube_z = 0.0

            for step in range(max_steps):
                pil_img = Image.fromarray(obs["frame"])
                msgs = build_chat_messages(sys_prompt, sash, pil_img, args.max_recent_ctx, args.max_ep_ctx)

                ts = time.perf_counter()
                inputs = processor.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to("cuda")
                gen_kwargs = dict(
                    max_new_tokens=96,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                )
                if args.greedy:
                    gen_kwargs["do_sample"] = False
                else:
                    gen_kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
                gen_ids = model.generate(**inputs, **gen_kwargs)
                new_ids = gen_ids[0, inputs["input_ids"].shape[1]:]
                raw_text = tok.decode(new_ids, skip_special_tokens=False).strip()
                # Ensure closing tag present if stopped right on <|action_end|>
                if "<|action_start|>" in raw_text and "<|action_end|>" not in raw_text:
                    raw_text = raw_text + "<|action_end|>"
                if "<|im_end|>" in raw_text:
                    raw_text = raw_text.split("<|im_end|>")[0]
                latencies.append((time.perf_counter() - ts) * 1000.0)

                if step < 3:
                    sample_raw.append(raw_text[:220])

                thought_str = ""
                try:
                    th, slices, (dx, dy, wh) = parse_lumine2_output(raw_text)
                    parse_oks += 1
                    thought_str = th
                    if th:
                        n_thoughts += 1
                        if len(sample_thoughts) < 3:
                            sample_thoughts.append(th[:180])
                    mouse_mags.append(abs(dx) + abs(dy))
                    for _, ks in slices:
                        for k in ks:
                            key_counter[k] += 1
                except ValueError:
                    pass

                obs, prog, terminated, truncated, info = env.step_lumine2_string(raw_text, render=True)
                sash.append_turn(pil_img, raw_text, thought=thought_str)
                for cname in env.spec.cube_order:
                    max_cube_z = max(max_cube_z, float(env.body_pos(cname)[2]))
                if terminated or truncated:
                    break

            steps_run = max(1, int(info["obs_step"]))
            ep_rec = {
                "variant": args.variant_name,
                "task": task_name,
                "seed": int(seed),
                "is_success": int(info["is_success"]),
                "progress": float(info["progress"]),
                "obs_steps": steps_run,
                "n_thoughts": int(n_thoughts),
                "sawtooth_resets": int(sash.total_sawtooth_resets),
                "parse_errors": int(env.parse_errors),
                "parse_valid_rate": float(parse_oks / steps_run),
                "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
                "mean_mouse_l1": float(np.mean(mouse_mags)) if mouse_mags else 0.0,
                "top_keys": dict(key_counter.most_common(6)),
                "sample_thoughts": sample_thoughts,
                "sample_raw": sample_raw,
                "failure_mode": classify_failure(task_name, info, max_cube_z),
            }
            all_episodes.append(ep_rec)
            # Incrementally persist after every episode
            out_path.write_text(json.dumps(all_episodes, indent=2), encoding="utf-8")

        env.close()
        sub = [e for e in all_episodes if e["task"] == task_name]
        print(
            f"[{args.variant_name} | {task_name:16s}] SR={np.mean([e['is_success'] for e in sub])*100:5.1f}% "
            f"prog={np.mean([e['progress'] for e in sub]):.3f} "
            f"parse_ok={np.mean([e['parse_valid_rate'] for e in sub])*100:5.1f}% "
            f"lat={np.mean([e['mean_latency_ms'] for e in sub]):6.1f}ms "
            f"thoughts={np.mean([e['n_thoughts'] for e in sub]):4.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

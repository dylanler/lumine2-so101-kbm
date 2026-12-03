"""Fine-tune real pretrained LumineResearch/Lumine2-EN (Qwen3.5-9B, 10B) on SO-101 KBM demos via LoRA.

Faithfully follows Lumine 2's reasoning post-training recipe (arXiv:2612.02332):
- Keeps the vision encoder frozen (`visual` untouched), applying LoRA (r=16, alpha=32) to the
  Qwen3.5 hybrid Gated DeltaNet + full-attention language layers and MLP projections.
- Trains directly on Lumine 2 wire-format assistant targets:
    [<|thought_start|>...<|thought_end|>]<|action_start|>dx dy wheel<|action_sep|>K1...K6<|action_end|>
  conditioned on the SO-101 system prompt + SASH two-timescale image-action history!
- Masks loss to assistant tokens only (`labels = -100` for system/user prompt tokens).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/home/user/hf_cache")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, get_peft_model
import qualia

from lumine_so101.protocol import build_so101_system_prompt
from lumine_so101.tasks import TASK_SPECS


def build_lora_training_examples(
    data_root: Path,
    split: str,
    max_per_task: int = 300,
    max_ep_ctx: int = 2,
    max_rec_ctx: int = 2,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample balanced SASH conversation turns across all 4 SO-101 tasks."""
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    base = data_root / "cartesian_ik_mouse" / split

    for task_name, spec in TASK_SPECS.items():
        tdir = base / task_name
        files = sorted(tdir.glob("seed_*.npz"))
        sys_prompt = build_so101_system_prompt(
            instruction=spec.instruction,
            control_mode="cartesian_ik",
            operating_mode="reasoning",
            history_rounds=max_ep_ctx,
        )
        task_candidates = []
        for p in files:
            z = np.load(p, allow_pickle=True)
            fronts = z["front"]
            wrists = z["wrist"]
            raw_actions = [str(x) for x in z["raw_actions"]]
            thoughts = [str(x) if x is not None else "" for x in z["thoughts"]]
            T = len(fronts)

            def make_img(idx: int) -> Image.Image:
                comp = np.concatenate([fronts[idx], wrists[idx]], axis=1)  # 120 x 320
                return Image.fromarray(comp)

            for t in range(T):
                th_steps = [j for j in range(t) if thoughts[j]]
                ep_idx = th_steps[-max_ep_ctx:]
                last_th = th_steps[-1] if th_steps else -1
                rec_idx = list(range(max(last_th + 1, t - max_rec_ctx), t))
                ctx_idx = ep_idx + rec_idx

                task_candidates.append(
                    {
                        "task": task_name,
                        "sys_prompt": sys_prompt,
                        "ctx_imgs": [make_img(j) for j in ctx_idx],
                        "ctx_replies": [raw_actions[j] for j in ctx_idx],
                        "cur_img": make_img(t),
                        "target": raw_actions[t],
                        "has_thought": bool(thoughts[t]),
                    }
                )

        # Stratified balance: keep generous thought-transition turns + uniform execution turns
        rng.shuffle(task_candidates)
        th_cands = [c for c in task_candidates if c["has_thought"]]
        ac_cands = [c for c in task_candidates if not c["has_thought"]]
        n_th = min(len(th_cands), max_per_task // 2)
        n_ac = min(len(ac_cands), max_per_task - n_th)
        chosen = th_cands[:n_th] + ac_cands[:n_ac]
        examples.extend(chosen)
        print(f"  [{split:5s} | {task_name:16s}] sampled {len(chosen)} turns (thought={n_th}, action={n_ac})", flush=True)

    rng.shuffle(examples)
    return examples


def encode_sash_turn(processor, ex: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Build exact input_ids, pixel_values, and assistant-only labels for one SASH turn."""
    prompt_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": ex["sys_prompt"]}]}
    ]
    for img, rep in zip(ex["ctx_imgs"], ex["ctx_replies"]):
        prompt_msgs.append({"role": "user", "content": [{"type": "image", "image": img}]})
        prompt_msgs.append({"role": "assistant", "content": [{"type": "text", "text": rep}]})
    prompt_msgs.append({"role": "user", "content": [{"type": "image", "image": ex["cur_img"]}]})

    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": ex["target"]}]}]

    prompt_inp = processor.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    full_inp = processor.apply_chat_template(
        full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
    )
    prompt_len = prompt_inp["input_ids"].shape[1]
    labels = full_inp["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inp["labels"] = labels
    return {k: v.to(device) for k, v in full_inp.items()}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="/home/user/hf_cache/Lumine2-EN")
    parser.add_argument("--data-root", type=str, default="data/so101_kbm_demos_v2")
    parser.add_argument("--out-dir", type=str, default="artifacts/checkpoints/lumine2_en_lora")
    parser.add_argument("--train-per-task", type=int, default=260)
    parser.add_argument("--val-per-task", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building SASH LoRA training/validation turns...", flush=True)
    train_exs = build_lora_training_examples(data_root, "train", max_per_task=args.train_per_task, seed=42)
    val_exs = build_lora_training_examples(data_root, "val", max_per_task=args.val_per_task, seed=123)
    print(f"Total LoRA turns: train={len(train_exs)}, val={len(val_exs)}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Freeze vision encoder (mirroring Lumine 2 Section 3.3 reasoning stage), apply LoRA to LM projections
    for name, p in model.named_parameters():
        p.requires_grad = False

    # Discover linear projection names in language_model layers (both full attention + GDN linear attention + MLP)
    candidate_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkvz", "out_proj"}
    found_targets = sorted(
        {
            name.split(".")[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
            and "visual" not in name
            and name.split(".")[-1] in candidate_targets
        }
    )
    print(f"LoRA target modules (language backbone only, vision frozen): {found_targets}", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=found_targets,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(train_exs) * args.epochs) // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=args.lr * 0.1)

    log_table = qualia.table(
        "lumine2-en-lora-training",
        title="LoRA post-training curve for LumineResearch/Lumine2-EN on SO-101 KBM",
        replace_own=True,
    )

    def eval_val() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for ex in val_exs:
                batch = encode_sash_turn(processor, ex, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**batch)
                if torch.isfinite(out.loss):
                    losses.append(float(out.loss.item()))
        return float(np.mean(losses)) if losses else float("nan")

    init_val = eval_val()
    print(f"[Epoch 0 | Pre-LoRA] val_ce_loss={init_val:.4f}", flush=True)
    await log_table.write([{"step": 0, "epoch": 0.0, "train_loss": init_val, "val_loss": init_val}])

    opt_step = 0
    best_val = init_val
    running_losses: list[float] = []

    for ep in range(1, args.epochs + 1):
        random.Random(42 + ep).shuffle(train_exs)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for i, ex in enumerate(tqdm(train_exs, desc=f"LoRA ep {ep}/{args.epochs}"), start=1):
            batch = encode_sash_turn(processor, ex, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            running_losses.append(float(out.loss.item()))

            if i % args.grad_accum == 0 or i == len(train_exs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 20 == 0 or i == len(train_exs):
                    tr_l = float(np.mean(running_losses[-40:]))
                    va_l = eval_val()
                    model.train()
                    ep_frac = (ep - 1) + i / len(train_exs)
                    print(
                        f"  [opt_step {opt_step:3d} | ep {ep_frac:.2f}] train_loss={tr_l:.4f} val_loss={va_l:.4f} "
                        f"elapsed={time.perf_counter()-t0:.0f}s",
                        flush=True,
                    )
                    await log_table.write(
                        [{"step": int(opt_step), "epoch": float(ep_frac), "train_loss": tr_l, "val_loss": va_l}]
                    )
                    if va_l < best_val:
                        best_val = va_l
                        model.save_pretrained(out_dir)

    await log_table.flush()
    print(f"LoRA fine-tuning complete in {time.perf_counter()-t0:.1f}s | best_val_loss={best_val:.4f} -> {out_dir}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

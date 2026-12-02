#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multiple-choice AI2D evaluation for Qwen3-VL checkpoints.

Each process evaluates one shard (round-robin over the test set) and writes
JSONL; ``--aggregate`` merges the shard files and prints accuracy.

Example:
    CUDA_VISIBLE_DEVICES=0 python tools/eval_ai2d.py \
        --model-path /path/to/Qwen3-VL-8B-Instruct \
        --output-dir output/eval_ai2d/base --shard-index 0 --num-shards 1 --limit 8
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

LETTERS = "ABCD"


def build_prompt(question: str, options: list[str]) -> str:
    lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    return (
        "You are an expert in diagrams. Answer the multiple-choice question using the image.\n\n"
        f"Question: {question}\n"
        "Options:\n" + "\n".join(lines) + "\n\n"
        "Respond with only the letter (A, B, C, or D) of the correct option."
    )


def parse_letter(text: str) -> str | None:
    match = re.search(r"\b([A-D])\b", text.strip().upper())
    if match:
        return match.group(1)
    first = text.strip().upper()[:1]
    return first if first in LETTERS else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="0 = all samples")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate:
        total = correct = invalid = 0
        for path in sorted(out_dir.glob("shard_*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                total += 1
                correct += int(row["correct"])
                invalid += int(row["pred"] is None)
        print(
            json.dumps(
                {"total": total, "correct": correct, "accuracy": correct / max(total, 1), "invalid": invalid}, indent=2
            )
        )
        return

    ds = load_dataset("lmms-lab/ai2d", split="test")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    indices = list(range(args.shard_index, len(ds), args.num_shards))

    processor = AutoProcessor.from_pretrained(args.model_path)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    model.eval()

    out_path = out_dir / f"shard_{args.shard_index:02d}.jsonl"
    correct = total = invalid = 0
    with out_path.open("w") as out, torch.inference_mode():
        for start in range(0, len(indices), args.batch_size):
            batch_indices = indices[start : start + args.batch_size]
            texts, images, refs = [], [], []
            for idx in batch_indices:
                row = ds[idx]
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": build_prompt(row["question"], row["options"])},
                        ],
                    }
                ]
                texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                images.append(row["image"].convert("RGB"))
                refs.append((idx, int(row["answer"]), row["question"], row["options"]))

            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
            prompt_len = inputs["input_ids"].shape[1]
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            decoded = processor.tokenizer.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)

            for (idx, ref_idx, question, options), text in zip(refs, decoded):
                pred = parse_letter(text)
                expected = LETTERS[ref_idx]
                is_correct = pred == expected
                total += 1
                correct += int(is_correct)
                invalid += int(pred is None)
                out.write(
                    json.dumps(
                        {
                            "id": idx,
                            "question": question,
                            "options": options,
                            "answer_index": ref_idx,
                            "answer_letter": expected,
                            "pred": pred,
                            "correct": is_correct,
                            "raw": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    print(
        json.dumps(
            {
                "shard": args.shard_index,
                "total": total,
                "correct": correct,
                "accuracy": correct / max(total, 1),
                "invalid": invalid,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

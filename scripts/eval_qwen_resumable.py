#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import transformers
from peft import PeftModel
from transformers import AutoConfig, AutoProcessor

from NeedRank.qwen_device import detect_qwen_device_settings
from NeedRank.qwen_eval import (
    evaluate_completion_records,
    iter_batches,
    load_jsonl,
    render_adapter_report_markdown,
)
from NeedRank.qwen_training import force_qwen_no_think_template


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resumable Qwen adapter evaluation for NeedRank.")
    parser.add_argument("--method", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(args.eval_file)
    if args.limit is not None:
        records = records[: args.limit]

    completions_path = output / f"{args.method}_completions.jsonl"
    completion_records = load_jsonl(completions_path) if completions_path.exists() else []
    start = min(len(completion_records), len(records))
    if start < len(records):
        completion_records.extend(
            generate_missing_completions(
                records=records,
                start=start,
                completions_path=completions_path,
                method=args.method,
                adapter_dir=args.adapter_dir,
                base_model_id=args.base_model,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )
        )
    else:
        print(f"[resumable_eval] reuse {start}/{len(records)} completions", flush=True)

    completion_records = completion_records[: len(records)]
    completions = [str(record.get("completion", "")) for record in completion_records]
    report = evaluate_completion_records(
        records,
        completions,
        method=args.method,
    )
    report.update(
        {
            "adapter_dir": args.adapter_dir,
            "eval_file": args.eval_file,
            "base_model_id": args.base_model,
            "completions_file": str(completions_path),
            "resumable_eval": True,
        }
    )
    report_path = output / f"{args.method}_qwen_eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / f"{args.method}_qwen_eval_report.md").write_text(
        render_adapter_report_markdown(report),
        encoding="utf-8",
    )
    print(f"[resumable_eval] wrote {report_path}", flush=True)


def generate_missing_completions(
    records: list[dict[str, Any]],
    start: int,
    completions_path: Path,
    method: str,
    adapter_dir: str,
    base_model_id: str,
    max_new_tokens: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    device_settings = detect_qwen_device_settings()
    device = torch.device(device_settings.device)
    model_config = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    force_qwen_no_think_template(tokenizer)

    architecture = getattr(transformers, list(model_config.architectures)[0])
    load_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if device_settings.bf16:
        load_kwargs["torch_dtype"] = torch.bfloat16
    elif device_settings.fp16:
        load_kwargs["torch_dtype"] = torch.float16
    base_model = architecture.from_pretrained(base_model_id, **load_kwargs)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.to(device)
    model.eval()

    generated_records: list[dict[str, Any]] = []
    with completions_path.open("a", encoding="utf-8") as handle:
        for offset, batch in iter_batches(records[start:], batch_size):
            absolute_offset = start + offset
            prompt_texts = [
                tokenizer.apply_chat_template(
                    _prompt_messages(record),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for record in batch
            ]
            inputs = tokenizer(prompt_texts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            prompt_width = inputs["input_ids"].shape[-1]
            batch_records: list[dict[str, Any]] = []
            for batch_index, (record, generated_ids) in enumerate(zip(batch, output_ids)):
                generated = generated_ids[prompt_width:]
                completion = tokenizer.decode(generated, skip_special_tokens=True).strip()
                example_index = absolute_offset + batch_index
                batch_records.append(
                    {
                        "method": method,
                        "example_index": example_index,
                        "group_id": record.get("group_id"),
                        "query_id": record.get("query_id"),
                        "completion": completion,
                    }
                )
            for completion_record in batch_records:
                handle.write(json.dumps(completion_record, ensure_ascii=False) + "\n")
            handle.flush()
            generated_records.extend(batch_records)
            print(
                f"[resumable_eval] {method}: generated {absolute_offset + len(batch)}/{len(records)}",
                flush=True,
            )
    return generated_records


def _prompt_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    if "prompt" in record:
        return list(record["prompt"])
    messages = list(record.get("messages", []))
    if messages and messages[-1].get("role") == "assistant":
        return messages[:-1]
    return messages


if __name__ == "__main__":
    main()

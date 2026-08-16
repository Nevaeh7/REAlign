from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .qwen_device import detect_qwen_device_settings
from .qwen_training import force_qwen_no_think_template


def run_sft(output_dir: str | Path | None = None) -> dict[str, Any]:
    output = Path(output_dir or os.environ.get("NEEDRANK_QWEN_OUTPUT_DIR", "NeedRank/artifacts/qwen_full"))
    base_model_id = os.environ.get("NEEDRANK_QWEN_MODEL_ID", "Qwen/Qwen3.5-4B")
    model_id = os.environ.get("NEEDRANK_QWEN_SFT_MODEL_ID", base_model_id)
    dry_run = os.environ.get("NEEDRANK_QWEN_DRY_RUN", "0") == "1"
    max_steps = int(os.environ.get("NEEDRANK_QWEN_SFT_MAX_STEPS", "300"))
    sft_output = Path(os.environ.get("NEEDRANK_QWEN_SFT_OUTPUT_DIR", str(output / "sft_lora")))
    device_settings = detect_qwen_device_settings()
    resume_from_checkpoint = _resolve_resume_checkpoint(sft_output)

    if dry_run:
        result = {
            "stage": "sft",
            "dry_run": True,
            "model_id": model_id,
            "base_model_id": base_model_id,
            "train_file": str(output / "qwen_sft_train.jsonl"),
            "eval_file": str(output / "qwen_sft_eval.jsonl"),
            "output_dir": str(sft_output),
            "max_steps": max_steps,
            "resume_from_checkpoint": resume_from_checkpoint,
            **device_settings.to_log_dict(),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return result

    _require_file(output / "qwen_sft_train.jsonl")
    _require_file(output / "qwen_sft_eval.jsonl")

    from peft import LoraConfig, PeftModel
    from transformers import AutoConfig, AutoProcessor
    import transformers
    from trl import SFTConfig, SFTTrainer

    dataset = _load_sft_dataset(output)
    model_config = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    model_profile = _model_profile(model_config)
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    no_think_template = force_qwen_no_think_template(tokenizer)

    model: str | Any = model_id
    peft_config = None
    if _is_lora_adapter_path(model_id):
        model = _load_sft_adapter_model(
            adapter_dir=model_id,
            base_model_id=base_model_id,
            model_config=model_config,
            peft_model_class=PeftModel,
            transformers_module=transformers,
        )
    else:
        peft_config = LoraConfig(
            r=int(os.environ.get("NEEDRANK_QWEN_LORA_R", "16")),
            lora_alpha=int(os.environ.get("NEEDRANK_QWEN_LORA_ALPHA", "32")),
            lora_dropout=float(os.environ.get("NEEDRANK_QWEN_LORA_DROPOUT", "0.05")),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_target_modules(),
        )
    print(
        json.dumps(
            {
                "stage": "sft",
                "resume_from_checkpoint": resume_from_checkpoint,
                "device": device_settings.to_log_dict(),
                "model": {
                    **model_profile,
                    "base_model_id": base_model_id,
                    "start_model_id": model_id,
                    "continues_lora_adapter": _is_lora_adapter_path(model_id),
                },
                "no_think_template": no_think_template,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    assistant_only_loss = _assistant_only_loss(model_profile["is_vlm"])
    args = SFTConfig(
        output_dir=str(sft_output),
        model_init_kwargs={"trust_remote_code": True},
        num_train_epochs=float(os.environ.get("NEEDRANK_QWEN_SFT_EPOCHS", "2")),
        max_steps=max_steps,
        per_device_train_batch_size=int(os.environ.get("NEEDRANK_QWEN_SFT_BATCH_SIZE", "1")),
        per_device_eval_batch_size=int(os.environ.get("NEEDRANK_QWEN_SFT_EVAL_BATCH_SIZE", "1")),
        gradient_accumulation_steps=int(os.environ.get("NEEDRANK_QWEN_GRAD_ACCUM", "16")),
        learning_rate=float(os.environ.get("NEEDRANK_QWEN_SFT_LR", "2e-4")),
        max_length=int(os.environ.get("NEEDRANK_QWEN_MAX_LENGTH", "2048")),
        logging_steps=int(os.environ.get("NEEDRANK_QWEN_LOGGING_STEPS", "10")),
        save_steps=int(os.environ.get("NEEDRANK_QWEN_SAVE_STEPS", "200")),
        eval_strategy=os.environ.get("NEEDRANK_QWEN_EVAL_STRATEGY", "steps"),
        eval_steps=int(os.environ.get("NEEDRANK_QWEN_EVAL_STEPS", "200")),
        bf16=device_settings.bf16,
        fp16=device_settings.fp16,
        gradient_checkpointing=True,
        assistant_only_loss=assistant_only_loss,
        report_to=_report_to(),
        run_name=os.environ.get("NEEDRANK_QWEN_RUN_NAME", "needrank-qwen-sft"),
        push_to_hub=os.environ.get("NEEDRANK_QWEN_PUSH_TO_HUB", "0") == "1",
        hub_model_id=os.environ.get("NEEDRANK_QWEN_HUB_MODEL_ID") or None,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=processor,
        peft_config=peft_config,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(sft_output))
    if args.push_to_hub:
        trainer.push_to_hub()
    return {
        "stage": "sft",
        "dry_run": False,
        "output_dir": str(sft_output),
        **device_settings.to_log_dict(),
    }


def main() -> None:
    run_sft()


def _target_modules() -> list[str]:
    raw = os.environ.get(
        "NEEDRANK_QWEN_LORA_TARGET_MODULES",
        "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    return [item.strip() for item in raw.split(",") if item.strip()]


def _report_to() -> list[str] | str:
    raw = os.environ.get("NEEDRANK_QWEN_REPORT_TO", "none")
    if raw == "none":
        return "none"
    return [item.strip() for item in raw.split(",") if item.strip()]


def _is_lora_adapter_path(model_id: str) -> bool:
    return (Path(model_id) / "adapter_config.json").exists()


def _resolve_resume_checkpoint(output_dir: Path) -> str | None:
    explicit = os.environ.get("NEEDRANK_QWEN_RESUME_FROM_CHECKPOINT", "").strip()
    if explicit:
        return explicit
    if os.environ.get("NEEDRANK_QWEN_AUTO_RESUME", "1") != "1":
        return None
    checkpoint = _latest_checkpoint(output_dir)
    return str(checkpoint) if checkpoint is not None else None


def _latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.exists():
        return None
    checkpoints: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, path))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda item: item[0])
    return checkpoints[-1][1]


def _load_sft_adapter_model(
    adapter_dir: str,
    base_model_id: str,
    model_config: Any,
    peft_model_class: Any,
    transformers_module: Any,
) -> Any:
    architectures = list(getattr(model_config, "architectures", None) or [])
    if not architectures:
        raise ValueError(f"Cannot infer Qwen model architecture for {base_model_id}")
    architecture = getattr(transformers_module, architectures[0])
    base_model = architecture.from_pretrained(base_model_id, trust_remote_code=True)
    return peft_model_class.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=True,
    )


SFT_METADATA_KEYS = [
    "task_type",
    "group_id",
    "query_id",
    "item_id",
    "candidate_type",
    "label",
    "satisfaction_label",
    "violation_label",
    "evidence_label",
    "num_candidates",
    "representation_variant",
]


def _load_sft_dataset(output: Path) -> Any:
    from datasets import Dataset, DatasetDict

    task_types = _sft_task_type_filter()
    return DatasetDict(
        {
            "train": Dataset.from_list(_read_sft_records(output / "qwen_sft_train.jsonl", task_types=task_types)),
            "validation": Dataset.from_list(_read_sft_records(output / "qwen_sft_eval.jsonl", task_types=task_types)),
        }
    )


def _read_sft_records(path: Path, task_types: set[str] | None = None) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = _normalize_sft_record(json.loads(line))
                if task_types is None or str(record["metadata"].get("task_type")) in task_types:
                    records.append(record)
    if task_types is not None and not records:
        raise ValueError(f"No SFT records matched NEEDRANK_QWEN_SFT_TASK_TYPES={sorted(task_types)} in {path}")
    return records


def _sft_task_type_filter() -> set[str] | None:
    raw = os.environ.get("NEEDRANK_QWEN_SFT_TASK_TYPES", "").strip()
    if not raw:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def _normalize_sft_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(record)
    metadata = dict(normalized.get("metadata") or {})
    task_type = metadata.get("task_type")
    if task_type is None:
        task_type = "group_ranking" if metadata.get("num_candidates") is not None else "pointwise_candidate"
    normalized["metadata"] = {
        key: (task_type if key == "task_type" else metadata.get(key))
        for key in SFT_METADATA_KEYS
    }
    return normalized


def _assistant_only_loss(is_vlm: bool) -> bool:
    if "NEEDRANK_QWEN_ASSISTANT_ONLY_LOSS" in os.environ:
        return os.environ["NEEDRANK_QWEN_ASSISTANT_ONLY_LOSS"] == "1"
    return not is_vlm


def _model_profile(config: Any) -> dict[str, Any]:
    architectures = list(getattr(config, "architectures", None) or [])
    model_type = str(getattr(config, "model_type", "unknown"))
    is_vlm = hasattr(config, "text_config") or any(
        "ConditionalGeneration" in architecture and "CausalLM" not in architecture
        for architecture in architectures
    )
    return {
        "model_type": model_type,
        "architectures": architectures,
        "is_vlm": is_vlm,
        "assistant_only_loss": _assistant_only_loss(is_vlm),
    }


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required Qwen SFT artifact: {path}")


if __name__ == "__main__":
    main()

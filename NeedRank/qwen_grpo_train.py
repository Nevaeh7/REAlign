from __future__ import annotations

import json
import os
import inspect
from pathlib import Path
from typing import Any

from .qwen_device import detect_qwen_device_settings
from .qwen_training import (
    force_qwen_no_think_template,
    score_rank_aligned_rgrpo_completion,
    score_group_completion,
)


def run_grpo(output_dir: str | Path | None = None) -> dict[str, Any]:
    output = Path(output_dir or os.environ.get("NEEDRANK_QWEN_OUTPUT_DIR", "NeedRank/artifacts/qwen_full"))
    base_model_id = os.environ.get("NEEDRANK_QWEN_MODEL_ID", "Qwen/Qwen3.5-4B")
    sft_output = Path(os.environ.get("NEEDRANK_QWEN_SFT_OUTPUT_DIR", str(output / "sft_lora")))
    model_id = os.environ.get("NEEDRANK_QWEN_GRPO_MODEL_ID", str(sft_output if sft_output.exists() else base_model_id))
    grpo_output = Path(os.environ.get("NEEDRANK_QWEN_GRPO_OUTPUT_DIR", str(output / "grpo_lora")))
    dry_run = os.environ.get("NEEDRANK_QWEN_DRY_RUN", "0") == "1"
    max_steps = int(os.environ.get("NEEDRANK_QWEN_GRPO_MAX_STEPS", "300"))
    seed = _grpo_seed()
    device_settings = detect_qwen_device_settings()
    reward_mode = os.environ.get("NEEDRANK_QWEN_GRPO_REWARD_MODE", "rgrpo").strip().lower()
    reward_func = _select_reward_func(reward_mode)
    resume_from_checkpoint = _resolve_resume_checkpoint(grpo_output)

    if dry_run:
        result = {
            "stage": "grpo",
            "dry_run": True,
            "reward_mode": reward_mode,
            "model_id": model_id,
            "train_file": str(output / "qwen_grpo_train.jsonl"),
            "eval_file": str(output / "qwen_grpo_eval.jsonl"),
            "output_dir": str(grpo_output),
            "max_steps": max_steps,
            "resume_from_checkpoint": resume_from_checkpoint,
            "seed": seed,
            "data_seed": seed,
            **device_settings.to_log_dict(),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return result

    _require_file(output / "qwen_grpo_train.jsonl")
    _require_file(output / "qwen_grpo_eval.jsonl")

    from datasets import load_dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoConfig, AutoProcessor
    import transformers
    from trl import GRPOConfig, GRPOTrainer

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(output / "qwen_grpo_train.jsonl"),
            "validation": str(output / "qwen_grpo_eval.jsonl"),
        },
    )
    model_config = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    model_profile = _model_profile(model_config)
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    no_think_template = force_qwen_no_think_template(tokenizer)
    processing_class = tokenizer if _text_only_grpo(model_profile) else processor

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
            r=int(os.environ.get("NEEDRANK_QWEN_RL_LORA_R", os.environ.get("NEEDRANK_QWEN_LORA_R", "16"))),
            lora_alpha=int(os.environ.get("NEEDRANK_QWEN_RL_LORA_ALPHA", os.environ.get("NEEDRANK_QWEN_LORA_ALPHA", "32"))),
            lora_dropout=float(os.environ.get("NEEDRANK_QWEN_LORA_DROPOUT", "0.05")),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_target_modules(),
        )

    print(
        json.dumps(
            {
                "stage": "grpo",
                "reward_mode": reward_mode,
                "resume_from_checkpoint": resume_from_checkpoint,
                "seed": seed,
                "data_seed": seed,
                "device": device_settings.to_log_dict(),
                "model": {
                    **model_profile,
                    "processing_class": processing_class.__class__.__name__,
                    "no_think_template": no_think_template,
                },
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    batch_size = int(os.environ.get("NEEDRANK_QWEN_GRPO_BATCH_SIZE", "2"))
    num_generations = int(os.environ.get("NEEDRANK_QWEN_NUM_GENERATIONS", "2"))
    _validate_grpo_batch(batch_size=batch_size, num_generations=num_generations)
    args = GRPOConfig(**_supported_config_kwargs(
        GRPOConfig,
        {
            "output_dir": str(grpo_output),
            "model_init_kwargs": {"trust_remote_code": True},
            "seed": seed,
            "data_seed": seed,
            "num_train_epochs": float(os.environ.get("NEEDRANK_QWEN_GRPO_EPOCHS", "1")),
            "max_steps": max_steps,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": _grpo_gradient_accumulation_steps(),
            "learning_rate": float(os.environ.get("NEEDRANK_QWEN_GRPO_LR", "5e-6")),
            "logging_steps": int(os.environ.get("NEEDRANK_QWEN_LOGGING_STEPS", "10")),
            "save_steps": int(os.environ.get("NEEDRANK_QWEN_SAVE_STEPS", "200")),
            "max_prompt_length": int(os.environ.get("NEEDRANK_QWEN_MAX_PROMPT_LENGTH", "2048")),
            "max_completion_length": int(os.environ.get("NEEDRANK_QWEN_MAX_COMPLETION_LENGTH", "256")),
            "num_generations": num_generations,
            "temperature": float(os.environ.get("NEEDRANK_QWEN_TEMPERATURE", "0.7")),
            "bf16": device_settings.bf16,
            "fp16": device_settings.fp16,
            "report_to": _report_to(),
            "run_name": os.environ.get("NEEDRANK_QWEN_GRPO_RUN_NAME", "needrank-qwen-grpo"),
            "push_to_hub": os.environ.get("NEEDRANK_QWEN_PUSH_TO_HUB", "0") == "1",
            "hub_model_id": os.environ.get("NEEDRANK_QWEN_GRPO_HUB_MODEL_ID") or os.environ.get("NEEDRANK_QWEN_HUB_MODEL_ID") or None,
        },
    ))
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=processing_class,
        peft_config=peft_config,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(grpo_output))
    if args.push_to_hub:
        trainer.push_to_hub()
    return {
        "stage": "grpo",
        "dry_run": False,
        "reward_mode": reward_mode,
        "output_dir": str(grpo_output),
        "seed": seed,
        "data_seed": seed,
        **device_settings.to_log_dict(),
    }


def main() -> None:
    run_grpo()


def _target_modules() -> list[str]:
    raw = os.environ.get(
        "NEEDRANK_QWEN_LORA_TARGET_MODULES",
        "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    return [item.strip() for item in raw.split(",") if item.strip()]


def _select_reward_func(mode: str | None = None):
    reward_mode = (mode or os.environ.get("NEEDRANK_QWEN_GRPO_REWARD_MODE", "rgrpo")).strip().lower()
    if reward_mode == "rgrpo":
        return score_group_completion
    if reward_mode == "rgrpo_rank_aligned":
        return score_rank_aligned_rgrpo_completion
    raise ValueError(
        "NEEDRANK_QWEN_GRPO_REWARD_MODE must be rgrpo or rgrpo_rank_aligned"
    )


def _report_to() -> list[str] | str:
    raw = os.environ.get("NEEDRANK_QWEN_REPORT_TO", "none")
    if raw == "none":
        return "none"
    return [item.strip() for item in raw.split(",") if item.strip()]


def _supported_config_kwargs(config_class: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    supported = set(inspect.signature(config_class).parameters)
    return {key: value for key, value in kwargs.items() if key in supported}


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
    }


def _validate_grpo_batch(batch_size: int, num_generations: int) -> None:
    if batch_size <= 0:
        raise ValueError("NEEDRANK_QWEN_GRPO_BATCH_SIZE must be positive")
    if num_generations <= 0:
        raise ValueError("NEEDRANK_QWEN_NUM_GENERATIONS must be positive")
    if batch_size % num_generations != 0:
        raise ValueError(
            "TRL GRPO requires NEEDRANK_QWEN_GRPO_BATCH_SIZE to be divisible by "
            "NEEDRANK_QWEN_NUM_GENERATIONS. For MPS smoke runs, use "
            "NEEDRANK_QWEN_GRPO_BATCH_SIZE=2 NEEDRANK_QWEN_NUM_GENERATIONS=2."
        )


def _grpo_gradient_accumulation_steps() -> int:
    return int(os.environ.get("NEEDRANK_QWEN_GRPO_GRAD_ACCUM", os.environ.get("NEEDRANK_QWEN_GRAD_ACCUM", "16")))


def _grpo_seed() -> int:
    raw = os.environ.get("NEEDRANK_QWEN_GRPO_SEED", "42")
    try:
        seed = int(raw)
    except ValueError as exc:
        raise ValueError(
            "NEEDRANK_QWEN_GRPO_SEED must be an integer in [0, 2**32)"
        ) from exc
    if not 0 <= seed < 2**32:
        raise ValueError(
            "NEEDRANK_QWEN_GRPO_SEED must be an integer in [0, 2**32)"
        )
    return seed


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


def _text_only_grpo(model_profile: dict[str, Any]) -> bool:
    if "NEEDRANK_QWEN_GRPO_TEXT_ONLY" in os.environ:
        return os.environ["NEEDRANK_QWEN_GRPO_TEXT_ONLY"] == "1"
    return bool(model_profile["is_vlm"])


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
    base_model = architecture.from_pretrained(
        base_model_id,
        trust_remote_code=True,
    )
    return peft_model_class.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=True,
    )


def _is_lora_adapter_path(model_id: str) -> bool:
    path = Path(model_id)
    return path.exists() and (path / "adapter_config.json").exists()


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required Qwen GRPO artifact: {path}")


if __name__ == "__main__":
    main()

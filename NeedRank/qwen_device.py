from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QwenDeviceSettings:
    train_device: str
    bf16: bool
    fp16: bool
    mps_available: bool
    cuda_available: bool
    cuda_bf16_supported: bool

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "train_device": self.train_device,
            "bf16": self.bf16,
            "fp16": self.fp16,
            "mps_available": self.mps_available,
            "cuda_available": self.cuda_available,
            "cuda_bf16_supported": self.cuda_bf16_supported,
        }

    @property
    def device(self) -> str:
        return self.train_device


def detect_qwen_device_settings(torch_module: Any | None = None) -> QwenDeviceSettings:
    torch = torch_module if torch_module is not None else _import_torch()
    mps_available = _mps_available(torch)
    cuda_available = _cuda_available(torch)
    cuda_bf16_supported = _cuda_bf16_supported(torch) if cuda_available else False
    train_device = _select_from_availability(mps_available=mps_available, cuda_available=cuda_available)
    bf16, fp16 = _precision_flags(
        train_device=train_device,
        cuda_bf16_supported=cuda_bf16_supported,
    )
    return QwenDeviceSettings(
        train_device=train_device,
        bf16=bf16,
        fp16=fp16,
        mps_available=mps_available,
        cuda_available=cuda_available,
        cuda_bf16_supported=cuda_bf16_supported,
    )


def _select_from_availability(mps_available: bool, cuda_available: bool) -> str:
    if mps_available:
        return "mps"
    if cuda_available:
        return "cuda"
    return "cpu"


def _precision_flags(train_device: str, cuda_bf16_supported: bool) -> tuple[bool, bool]:
    if "NEEDRANK_QWEN_BF16" in os.environ or "NEEDRANK_QWEN_FP16" in os.environ:
        return (
            os.environ.get("NEEDRANK_QWEN_BF16", "0") == "1",
            os.environ.get("NEEDRANK_QWEN_FP16", "0") == "1",
        )
    if train_device == "cuda" and cuda_bf16_supported:
        return True, False
    if train_device == "cuda":
        return False, True
    return False, False


def _import_torch() -> Any | None:
    try:
        import torch
    except Exception:
        return None
    return torch


def _mps_available(torch: Any | None) -> bool:
    if torch is None:
        return False
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    is_available = getattr(mps, "is_available", None)
    if not callable(is_available):
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


def _cuda_available(torch: Any | None) -> bool:
    if torch is None:
        return False
    cuda = getattr(torch, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    if not callable(is_available):
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


def _cuda_bf16_supported(torch: Any | None) -> bool:
    cuda = getattr(torch, "cuda", None)
    is_supported = getattr(cuda, "is_bf16_supported", None)
    if not callable(is_supported):
        return False
    try:
        return bool(is_supported())
    except Exception:
        return False

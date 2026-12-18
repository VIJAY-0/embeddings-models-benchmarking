"""Precision strategies: each knows how to convert a loaded network to its precision."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch


class Precision(ABC):
    """Strategy interface. Subclasses set `name` and implement `apply`."""

    name: ClassVar[str]

    @abstractmethod
    def apply(self, network: torch.nn.Module) -> torch.nn.Module:
        """Return the network converted to this precision."""


class Fp32Precision(Precision):
    name: ClassVar[str] = "fp32"

    def apply(self, network: torch.nn.Module) -> torch.nn.Module:
        return network


class Bf16Precision(Precision):
    name: ClassVar[str] = "bf16"

    def apply(self, network: torch.nn.Module) -> torch.nn.Module:
        return network.to(torch.bfloat16)


class Int8Precision(Precision):
    """PyTorch dynamic quantization of every nn.Linear layer (qint8 weights)."""

    name: ClassVar[str] = "int8"

    def apply(self, network: torch.nn.Module) -> torch.nn.Module:
        return torch.ao.quantization.quantize_dynamic(network, {torch.nn.Linear}, dtype=torch.qint8)


PRECISIONS: dict[str, Precision] = {
    strategy.name: strategy for strategy in (Fp32Precision(), Bf16Precision(), Int8Precision())
}


def get_precision(name: str) -> Precision:
    try:
        return PRECISIONS[name]
    except KeyError:
        raise ValueError(f"unknown precision: {name!r}; choose from {sorted(PRECISIONS)}") from None

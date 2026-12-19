"""LLM access. One interface (BaseLLM). Backends shipped: Heuristic (offline, not an LLM) and Scripted (tests).
A real provider = subclass BaseLLM and implement _call(); the budget, validation and sanitizing are inherited.

All calls go through BaseLLM.structured(): budget check -> call -> pydantic validation -> usage accounting.
Dataset text (column names) is passed only inside the JSON payload and is sanitized first.
"""
from __future__ import annotations

import os
import re
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    pass


def clean_text(s: str, n: int = 60) -> str:
    """Untrusted text (column names): strip control chars and newlines, cap length."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(s))[:n]


class BaseLLM:
    name = "base"
    writes_text = True   # False for non-LLM stand-ins: report text then comes from the template

    def __init__(self, max_calls: int = 40, max_cost_usd: float | None = None):
        self.max_calls, self.max_cost = max_calls, max_cost_usd
        self.calls = self.tokens_in = self.tokens_out = 0
        self.price_in = float(os.environ.get("TABML_PRICE_IN_PER_M", 0))   # USD per 1M tokens; 0 = free tier
        self.price_out = float(os.environ.get("TABML_PRICE_OUT_PER_M", 0))

    @property
    def cost_usd(self) -> float:
        return (self.tokens_in * self.price_in + self.tokens_out * self.price_out) / 1e6

    def usage(self) -> dict:
        return {"llm": self.name, "calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out, "cost_usd": round(self.cost_usd, 6)}

    def structured(self, schema: type[T], system: str, payload: dict) -> T:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"max LLM calls reached ({self.max_calls})")
        if self.max_cost is not None and self.cost_usd >= self.max_cost:
            raise BudgetExceeded(f"max cost reached (${self.max_cost})")
        self.calls += 1
        err = None
        for attempt in range(2):  # second try shows the model its validation error
            try:
                raw = self._call(schema, system, payload, err)
                return schema.model_validate(raw) if isinstance(raw, dict) else raw
            except ValidationError as e:
                err = str(e)[:500]
        raise ValueError(f"LLM output failed validation twice: {err}")

    def _call(self, schema, system, payload, prev_error) -> dict | BaseModel:  # pragma: no cover
        raise NotImplementedError


class ScriptedLLM(BaseLLM):
    """Tests: fn(schema_name, payload) -> dict. Counts calls like the real one."""
    name = "scripted"

    def __init__(self, fn: Callable[[str, dict], dict], **kw):
        super().__init__(**kw)
        self.fn = fn

    def _call(self, schema, system, payload, prev_error):
        return self.fn(schema.__name__, payload)


def make_llm(kind: str, **kw) -> BaseLLM | None:
    kind = (kind or "none").lower()
    if kind == "none":
        return None
    if kind == "heuristic":
        from .agents import HeuristicLLM
        return HeuristicLLM(**kw)
    raise ValueError("llm must be none or heuristic")

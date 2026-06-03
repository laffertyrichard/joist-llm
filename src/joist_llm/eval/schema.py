"""Pydantic models for the construction eval set and its scorecards."""
from __future__ import annotations

from pydantic import BaseModel


class EvalItem(BaseModel):
    """One held-out scope->output case extracted from a trainable spreadsheet row."""

    id: str
    source_project: str
    sheet_type: str  # takeoff | scope_price | materials
    scope: str
    quantity: float | None = None
    unit: str | None = None  # UOM (SF/LF/EA) or a dimension string (6")
    unit_inches: float | None = None  # parse_dimension(unit) if dimensional, else None
    price: float | None = None
    raw: dict


class EvalPrediction(BaseModel):
    """What a model-under-test emits for one EvalItem."""

    quantity: float | None = None
    unit: str | None = None
    price: float | None = None


class Scorecard(BaseModel):
    """Per-item result. None on a field = not applicable (no expected value)."""

    unit_ok: bool | None
    qty_ok: bool | None
    price_ok: bool | None

    @property
    def passed(self) -> bool:
        return all(v for v in (self.unit_ok, self.qty_ok, self.price_ok) if v is not None)

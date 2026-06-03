"""Pure scoring of a model prediction against an EvalItem. Unit correctness is
checked via joist_llm.domain.parse_dimension for dimensional cells (the 6"-bug
oracle) and normalized exact-match for UOM (SF/LF/EA). Quantities and prices use a
relative tolerance. A None expected field scores as None (not applicable), never as
a failure.
"""
from __future__ import annotations

from joist_llm.domain import parse_dimension
from joist_llm.eval.schema import EvalItem, EvalPrediction, Scorecard

_QTY_TOL = 0.01
_PRICE_TOL = 0.05


def _norm_uom(text: str) -> str:
    return text.strip().lower().replace(".", "").replace(" ", "")


def _unit_ok(pred_unit: str | None, expected: EvalItem) -> bool | None:
    if expected.unit is None:
        return None
    if expected.unit_inches is not None:
        parsed = parse_dimension(pred_unit)
        return parsed is not None and abs(parsed.inches - expected.unit_inches) < 1e-6
    if pred_unit is None:
        return False
    return _norm_uom(pred_unit) == _norm_uom(expected.unit)


def _rel_ok(pred: float | None, expected: float | None, tol: float) -> bool | None:
    if expected is None:
        return None
    if pred is None:
        return False
    if expected == 0:
        return pred == 0
    return abs(pred - expected) / abs(expected) <= tol


def score(
    prediction: EvalPrediction,
    expected: EvalItem,
    qty_tol: float = _QTY_TOL,
    price_tol: float = _PRICE_TOL,
) -> Scorecard:
    return Scorecard(
        unit_ok=_unit_ok(prediction.unit, expected),
        qty_ok=_rel_ok(prediction.quantity, expected.quantity, qty_tol),
        price_ok=_rel_ok(prediction.price, expected.price, price_tol),
    )

from joist_llm.eval.schema import EvalItem, EvalPrediction
from joist_llm.eval.scorer import score


def _item(**kw):
    base = dict(id="x", source_project="p", sheet_type="takeoff", scope="s", raw={})
    base.update(kw)
    return EvalItem(**base)


def test_dimensional_unit_compared_in_inches():
    # expected 6 inches; a prediction of 0.5' is the SAME dimension -> unit_ok.
    exp = _item(unit='6"', unit_inches=6.0, quantity=10.0)
    assert score(EvalPrediction(unit="0.5'", quantity=10.0), exp).unit_ok is True
    assert score(EvalPrediction(unit='5"', quantity=10.0), exp).unit_ok is False


def test_uom_unit_exact_match_normalized():
    exp = _item(unit="SF", quantity=100.0)
    assert score(EvalPrediction(unit="sf", quantity=100.0), exp).unit_ok is True
    assert score(EvalPrediction(unit="EA", quantity=100.0), exp).unit_ok is False
    assert score(EvalPrediction(unit=None, quantity=100.0), exp).unit_ok is False


def test_quantity_relative_tolerance():
    exp = _item(quantity=100.0)
    assert score(EvalPrediction(quantity=100.5), exp).qty_ok is True   # 0.5% <= 1%
    assert score(EvalPrediction(quantity=110.0), exp).qty_ok is False  # 10% > 1%


def test_price_relative_tolerance():
    exp = _item(quantity=1.0, price=1000.0)
    assert score(EvalPrediction(quantity=1.0, price=1040.0), exp).price_ok is True   # 4% <= 5%
    assert score(EvalPrediction(quantity=1.0, price=1100.0), exp).price_ok is False  # 10% > 5%


def test_not_applicable_when_expected_is_none():
    exp = _item(quantity=5.0, unit=None, price=None)
    card = score(EvalPrediction(quantity=5.0), exp)
    assert card.unit_ok is None and card.price_ok is None
    assert card.qty_ok is True
    assert card.passed is True

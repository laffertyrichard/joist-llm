from joist_llm.eval.schema import EvalItem, EvalPrediction, Scorecard


def test_eval_item_roundtrips_json():
    item = EvalItem(
        id="abc123",
        source_project="2515R_demo",
        sheet_type="takeoff",
        scope="Demo existing tile",
        quantity=120.0,
        unit="SF",
        unit_inches=None,
        price=3.5,
        raw={"sheet": "Takeoff"},
    )
    again = EvalItem.model_validate_json(item.model_dump_json())
    assert again == item


def test_scorecard_passed_ignores_not_applicable():
    # None means "not applicable" (no expected value); only real checks count.
    assert Scorecard(unit_ok=True, qty_ok=True, price_ok=None).passed is True
    assert Scorecard(unit_ok=True, qty_ok=False, price_ok=None).passed is False
    assert Scorecard(unit_ok=None, qty_ok=None, price_ok=None).passed is True


def test_eval_prediction_defaults_none():
    p = EvalPrediction()
    assert (p.quantity, p.unit, p.price) == (None, None, None)

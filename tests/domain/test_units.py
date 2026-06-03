import pytest

from joist_llm.domain.units import parse_dimension, parse_size_pair


@pytest.mark.parametrize(
    "text, inches",
    [
        ('6"', 6.0),            # THE BUG: six inches, never 72
        ('14\'-6"', 174.0),     # feet-inches
        ("14'", 168.0),         # bare feet
        ('16" o.c.', 16.0),     # strip spacing note
        ("3'-0\"", 36.0),       # zero inches
        ('9¾"', 9.75),          # unicode fraction
        ('9 3/4"', 9.75),       # ascii mixed fraction
        ('3/4"', 0.75),         # bare fraction
        ("2'-11 1/2\"", 35.5),  # feet + mixed fraction inches
        ("6'-0\" o.c.", 72.0),    # round-foot on-center spacing (was 0.0)
        ("14'-6\" o.c.", 174.0),  # feet-inches + o.c. (was 6.0)
        ("14' o.c.", 168.0),      # bare feet + o.c. (was ValueError)
    ],
)
def test_parse_dimension_inches(text, inches):
    dim = parse_dimension(text)
    assert dim is not None
    assert dim.inches == pytest.approx(inches)


def test_six_inches_is_not_six_feet():
    # Regression guard for the measured 12x error class.
    assert parse_dimension('6"').inches == 6.0
    assert parse_dimension('6"').feet == pytest.approx(0.5)


def test_parse_dimension_never_raises_on_malformed():
    # Contract is Dimension | None — must never raise.
    assert parse_dimension('1/0"') is None


def test_parse_dimension_returns_none_on_garbage():
    assert parse_dimension("not a dimension") is None
    assert parse_dimension("") is None
    assert parse_dimension(None) is None


def test_dimension_feet_property():
    assert parse_dimension("14'").feet == pytest.approx(14.0)


def test_parse_size_pair():
    a, b = parse_size_pair("16x16")
    assert (a.inches, b.inches) == (16.0, 16.0)
    a, b = parse_size_pair("9¾x9¾")
    assert a.inches == pytest.approx(9.75)


def test_parse_size_pair_none():
    assert parse_size_pair("just one 16") is None

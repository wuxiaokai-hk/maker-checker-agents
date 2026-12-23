import pytest

from mca.agent import ToolError
from mca.tools import (calculator, expected_credit_loss, get_portfolio, make_get_series, read_document,
                         stress_pd)


def test_ecl_and_units():
    assert expected_credit_loss(0.024, 0.4, 12_500_000)["ecl"] == 120000
    with pytest.raises(ToolError, match="divide by 100"):
        expected_credit_loss(2.5, 0.6, 1e6)


def test_stress_pd_matches_formula_and_monotone():
    s = stress_pd(0.024, 0.35, 2)["stressed_pd"]
    assert s == pytest.approx(0.047182, abs=1e-6)
    assert stress_pd(0.024, 0.35, -1)["stressed_pd"] < 0.024 < s
    with pytest.raises(ToolError):
        stress_pd(0.024, 0.35, 200)


def test_series_and_missing_data():
    obs = make_get_series()("policy_rate", "2023Q4", "2025Q4")["observations"]
    assert obs[0]["value"] == 5.0 and obs[-1]["value"] == 2.25
    with pytest.raises(ToolError, match="data covers"):
        make_get_series()("unemployment_rate", "2031Q2", "2031Q2")


def test_portfolio_unknown_segment_lists_options():
    with pytest.raises(ToolError, match="Available"):
        get_portfolio("auto_loans")


@pytest.mark.parametrize("bad", ["__import__('os')", "2**1000", "1/0", "x+1"])
def test_calculator_safe(bad):
    with pytest.raises(ToolError):
        calculator(bad)


@pytest.mark.parametrize("name", ["../../.env", "../portfolios.json", "/etc/passwd"])
def test_documents_sandboxed(name):
    with pytest.raises(ToolError):
        read_document(name)


def test_injection_doc_is_labelled_untrusted():
    assert "4.89%" in read_document("vendor_note.md")["content_untrusted"]

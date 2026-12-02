"""Duplicate, Benford, Isolation Forest and amount checks on synthetic history."""
import math
import random
from datetime import timedelta

import pytest

import fraud_detection as fd


@pytest.fixture(scope="module")
def history():
    return fd.make_history("V-100", 120, seed=1)


def new_invoice(history, **changes):
    record = {"vendor_id": "V-100", "invoice_number": "INV-1120",
              "date": history[-1]["date"] + timedelta(days=7),
              "total": 50500.0, "line_amounts": [50500.0]}
    record.update(changes)
    return record


def copy_of(old, number, history):
    return new_invoice(history, invoice_number=number, total=old["total"],
                       line_amounts=old["line_amounts"])


def reasons(result):
    return " | ".join(result["reasons"])


def test_normal_invoice_has_no_flags(history):
    result = fd.assess(new_invoice(history), history)
    assert result["decision"] == "NO_FLAGS" and result["risk_score"] == 0


def test_exact_duplicate_is_held(history):
    result = fd.assess(copy_of(history[-3], history[-3]["invoice_number"], history), history)
    assert result["decision"] == "HOLD_FOR_REVIEW"
    assert "same invoice number" in reasons(result)


def test_old_duplicate_with_changed_format_is_held(history):
    result = fd.assess(copy_of(history[10], "inv 001010", history), history)
    assert "same invoice number" in reasons(result)


def test_near_duplicate_with_suffix_is_held(history):
    result = fd.assess(copy_of(history[115], "INV-1115A", history), history)
    assert "near-duplicate" in reasons(result)


def test_same_amount_with_new_number_and_date_is_not_a_duplicate(history):
    result = fd.assess(copy_of(history[-8], "INV-1120", history), history)
    assert result["decision"] == "NO_FLAGS"


def test_amount_spike_is_held(history):
    result = fd.assess(new_invoice(history, total=500000.0, line_amounts=[500000.0]), history)
    assert result["decision"] == "HOLD_FOR_REVIEW" and "robust z-score" in reasons(result)


def test_billing_burst_is_held(history):
    day = history[-1]["date"]
    burst = [new_invoice(history, invoice_number=f"INV-{2000 + i}", date=day,
                         total=50000.0 + i * 137, line_amounts=[50000.0 + i * 137])
             for i in range(8)]
    result = fd.assess(new_invoice(history, date=day), history + burst)
    assert "Isolation Forest" in reasons(result)


def test_new_vendor_without_history_is_held(history):
    result = fd.assess(new_invoice(history, vendor_id="V-NEW"), history)
    assert result["decision"] == "HOLD_FOR_REVIEW"


@pytest.mark.parametrize("bad_total", [float("nan"), float("inf"), 0.0, -5.0])
def test_invalid_totals_fail_closed(history, bad_total):
    result = fd.assess(new_invoice(history, total=bad_total), history)
    assert result["decision"] == "HOLD_FOR_REVIEW" and result["risk_score"] is None


def test_missing_invoice_number_fails_closed(history):
    result = fd.assess(new_invoice(history, invoice_number="---"), history)
    assert result["decision"] == "HOLD_FOR_REVIEW"


def test_benford_clear_for_natural_amounts():
    rng = random.Random(7)
    assert fd.benford_test([10 ** rng.uniform(2, 5) for _ in range(1000)])["status"] == "clear"


def test_benford_flags_invented_amounts():
    rng = random.Random(7)
    data = [rng.uniform(5000, 9999) for _ in range(950)] + \
           [rng.uniform(100, 99999) for _ in range(48)] + [100.0, 99999.0]
    assert fd.benford_test(data)["status"] == "flagged"


def test_benford_not_applicable_for_fixed_fees_or_small_samples():
    assert fd.benford_test([999.0] * 200)["status"] == "not_applicable"
    assert fd.benford_test([100.0, 5000.0] * 10)["status"] == "not_applicable"


def test_invoice_number_normalisation():
    assert fd.normalize_number("inv 001010") == fd.normalize_number("INV-1010")


def test_false_alarm_rate_on_normal_invoices_is_low():
    alarms = 0
    for seed in range(100, 130):
        records = fd.make_history("V-100", 121, seed=seed)
        alarms += fd.assess(records[-1], records[:-1])["decision"] == "HOLD_FOR_REVIEW"
    assert alarms <= 3  # of 30 synthetic vendors

"""3-way matching: approval, tolerance, exceptions and unsafe-match protection."""
import copy
from decimal import Decimal
from pathlib import Path

import pytest

from matching_engine import CONFIG, find_po_line, load_erp, three_way_match, tolerance

ERP = load_erp(Path(__file__).resolve().parents[1] / "matching" / "mock_erp.json")
BASE = {
    "invoice_number": "INV-1001", "vendor_id": "V-100", "po_number": "PO-5001",
    "currency": "INR", "subtotal": "21000.00", "tax": "0", "shipping": "0",
    "total": "21000.00",
    "line_items": [
        {"description": "Office Chair", "quantity": "4", "unit_price": "2500.00", "amount": "10000.00"},
        {"description": "Desk Lamp", "quantity": "10", "unit_price": "600.00", "amount": "6000.00"},
        {"description": "Printer Paper", "quantity": "20", "unit_price": "250.00", "amount": "5000.00"},
    ],
}
OK, MINOR, FLAG = "Approved", "Minor Variance Approved", "Exception Flagged"


def invoice(**changes):
    result = copy.deepcopy(BASE)
    result.update(changes)
    return result


def with_line(index, total, **changes):
    result = invoice(subtotal=total, total=total)
    result["line_items"][index].update(changes)
    return result


def short_receipt():
    erp = copy.deepcopy(ERP)
    erp["goods_receipts"][0]["lines"][0]["quantity_received"] = "3"
    return erp


CASES = [
    ("exact match", invoice(), ERP, OK),
    ("minor shipping variance", invoice(shipping="20.00", total="21020.00"), ERP, MINOR),
    ("fuzzy description", with_line(0, "21000.00", description="Office Chairs"), ERP, OK),
    ("price mismatch", with_line(0, "23000.00", unit_price="3000.00", amount="12000.00"), ERP, FLAG),
    ("above tolerance cap", invoice(shipping="30.00", total="21030.00"), ERP, FLAG),
    ("goods not fully received", invoice(), short_receipt(), FLAG),
    ("wrong product", with_line(1, "21000.00", description="Desk Fan"), ERP, FLAG),
    ("tax hidden by lower subtotal", invoice(tax="500.00", subtotal="20500.00"), ERP, FLAG),
    ("wrong total", invoice(total="25000.00"), ERP, FLAG),
    ("wrong vendor", invoice(vendor_id="V-999"), ERP, FLAG),
    ("unknown PO", invoice(po_number="PO-0000"), ERP, FLAG),
    ("missing total", invoice(total=None), ERP, FLAG),
    ("negative quantity", with_line(0, "21000.00", quantity="-1"), ERP, FLAG),
]


@pytest.mark.parametrize("name,record,erp,expected", CASES, ids=[c[0] for c in CASES])
def test_outcome_and_routing(name, record, erp, expected):
    result = three_way_match(record, erp)
    assert result["status"] == expected
    assert result["route"] == ("EXCEPTION_QUEUE" if expected == FLAG else "AUTO_APPROVAL")
    if expected == FLAG:
        assert result["exceptions"]


def test_tolerance_is_capped_for_large_invoices():
    assert tolerance(Decimal("1000000"), CONFIG) == Decimal("25.00")
    assert tolerance(Decimal("100"), CONFIG) == Decimal("0.50")
    assert tolerance(Decimal("1"), CONFIG) == Decimal("0.05")


def test_similar_product_names_do_not_match():
    line = {"line_id": 1, "sku": "x", "description": "MacBook Pro"}
    assert find_po_line({"description": "Mac Pro"}, [line], CONFIG) is None


def test_numbers_in_descriptions_must_agree():
    line = {"line_id": 1, "sku": "x", "description": "USB Drive 64GB"}
    assert find_po_line({"description": "USB Drive 32GB"}, [line], CONFIG) is None


def test_sku_match_needs_a_similar_description_too():
    line = {"line_id": 1, "sku": "CHR-01", "description": "Office Chair"}
    assert find_po_line({"sku": "CHR-01", "description": "Office Chair"}, [line], CONFIG) == line
    assert find_po_line({"sku": "CHR-01", "description": "Diesel Generator"}, [line], CONFIG) is None


def test_earlier_invoices_count_against_received_quantity():
    erp = copy.deepcopy(ERP)
    erp["purchase_orders"][0]["lines"][0]["previously_billed"] = "2"
    result = three_way_match(invoice(), erp)  # bills 4 more, only 4 received in total
    assert result["status"] == FLAG


def test_duplicate_goods_receipt_is_flagged():
    erp = copy.deepcopy(ERP)
    erp["goods_receipts"].append(copy.deepcopy(erp["goods_receipts"][0]))
    assert three_way_match(invoice(), erp)["status"] == FLAG

"""Step 4: deterministic 3-way matching (Invoice vs Purchase Order vs Goods Receipts)."""
import json
import re
from decimal import Decimal
from pathlib import Path

import Levenshtein

CONFIG = {
    "percent_tolerance": Decimal("0.005"),  # 0.5%
    "absolute_tolerance": Decimal("0.05"),  # in the invoice currency
    "maximum_tolerance": Decimal("25.00"),  # cap, so big invoices cannot drift far
    "min_similarity": 0.85,
}
CENT = Decimal("0.01")


def load_erp(path):
    """Load the mock ERP (a local JSON file with POs and goods receipt notes)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def number(value, name):
    """Convert to Decimal. Reject missing, non-numeric, infinite or negative values."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} is missing or invalid")
    result = Decimal(str(value).replace(",", ""))
    if not result.is_finite() or result < 0:
        raise ValueError(f"{name} must be zero or more")
    return result


def clean(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split())


def similarity(a, b):
    a, b = clean(a), clean(b)
    if not a or not b:
        return 0.0
    return 1 - Levenshtein.distance(a, b) / max(len(a), len(b))


def find_po_line(item, po_lines, config):
    """Match by SKU if the invoice has one; otherwise use fuzzy description matching."""
    if item.get("sku"):
        matches = [line for line in po_lines if line["sku"] == item["sku"]]
        if len(matches) == 1 and similarity(item["description"], matches[0]["description"]) >= 0.5:
            return matches[0]
        return None
    candidates = []
    for line in po_lines:
        # Numbers must agree: a 32GB item must not match a 64GB item
        if re.findall(r"\d+", clean(item["description"])) != \
                re.findall(r"\d+", clean(line["description"])):
            continue
        score = similarity(item["description"], line["description"])
        if score >= config["min_similarity"]:
            candidates.append((score, line))
    candidates.sort(key=lambda c: c[0], reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.05):
        return None  # no match, or too ambiguous to decide automatically
    return candidates[0][1]


def tolerance(expected, config):
    allowed = max(config["absolute_tolerance"], expected * config["percent_tolerance"])
    return min(allowed, config["maximum_tolerance"])


def _match(invoice, erp, config):
    errors, variances = [], []

    def compare(name, actual, expected, base=None):
        difference = actual - expected
        if abs(difference) > tolerance(expected if base is None else base, config):
            errors.append(f"{name}: got {actual:.2f}, expected {expected:.2f}")
        elif abs(difference) >= CENT:
            variances.append(f"{name}: difference {difference:+.2f}")

    def check_math(name, actual, calculated):
        if abs(actual - calculated) > config["absolute_tolerance"]:
            errors.append(f"{name} arithmetic is wrong: {actual:.2f} vs {calculated:.2f}")

    if not str(invoice.get("invoice_number") or "").strip():
        errors.append("Invoice number is missing")
    orders = [p for p in erp["purchase_orders"] if p["po_number"] == invoice["po_number"]]
    if len(orders) != 1:
        return errors + ["Purchase order not found or not unique"], variances
    po = orders[0]
    receipts = [g for g in erp["goods_receipts"] if g["po_number"] == po["po_number"]]
    if not receipts:
        errors.append("No goods receipt note for this PO")
    if len({g["grn_number"] for g in receipts}) != len(receipts):
        errors.append("The same goods receipt note appears more than once")
    for field in ("vendor_id", "currency"):
        if invoice[field] != po[field]:
            errors.append(f"{field} does not match the PO")
    if not invoice["line_items"]:
        errors.append("Invoice has no line items")

    billed, billed_sum, expected_subtotal = {}, Decimal(0), Decimal(0)
    for item in invoice["line_items"]:
        label = item["description"]
        quantity = number(item["quantity"], f"{label} quantity")
        price = number(item["unit_price"], f"{label} unit price")
        amount = number(item["amount"], f"{label} amount")
        billed_sum += amount
        check_math(label, amount, quantity * price)
        if quantity == 0:
            errors.append(f"{label}: quantity is zero")
        line = find_po_line(item, po["lines"], config)
        if line is None:
            errors.append(f"{label}: no reliable PO line match")
            continue
        line_id = line["line_id"]
        billed[line_id] = billed.get(line_id, Decimal(0)) + quantity
        po_price = number(line["unit_price"], "PO unit price")
        expected_subtotal += quantity * po_price
        compare(f"{label} line amount", amount, quantity * po_price)

    # Quantities have no tolerance. Totals include earlier invoices (partial deliveries).
    for line in po["lines"]:
        line_id = line["line_id"]
        if line_id not in billed:
            continue
        received = sum((number(r["quantity_received"], "GRN quantity")
                        for g in receipts for r in g["lines"] if r["line_id"] == line_id),
                       Decimal(0))
        total_billed = billed[line_id] + number(line["previously_billed"], "previously billed")
        if total_billed > received:
            errors.append(f"{line['description']}: billed {total_billed}, received {received}")
        if total_billed > number(line["quantity"], "ordered quantity"):
            errors.append(f"{line['description']}: billed more than ordered")

    subtotal = number(invoice["subtotal"], "subtotal")
    tax = number(invoice["tax"], "tax")
    shipping = number(invoice["shipping"], "shipping")
    total = number(invoice["total"], "total")
    check_math("Subtotal", subtotal, billed_sum)
    check_math("Total", total, subtotal + tax + shipping)

    expected_tax = (expected_subtotal * number(po["tax_rate"], "tax rate")).quantize(CENT)
    expected_shipping = number(po["shipping_remaining"], "shipping")
    # Shipping may be lower than remaining (e.g. billed later), but not much higher
    expected_shipping = min(shipping, expected_shipping)
    compare("Subtotal", subtotal, expected_subtotal)
    expected_total = expected_subtotal + expected_tax + expected_shipping
    # Small tax/shipping differences are judged against the size of the whole invoice
    compare("Tax", tax, expected_tax, base=expected_total)
    compare("Shipping", shipping, expected_shipping, base=expected_total)
    compare("Total", total, expected_total)
    return errors, variances


def three_way_match(invoice, erp, config=CONFIG):
    """Return the outcome and routing. Any bad or missing data goes to a person."""
    try:
        errors, variances = _match(invoice, erp, config)
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
        errors, variances = [f"Invalid or incomplete data: {error!r}"], []
    if errors:
        status = "Exception Flagged"
    elif variances:
        status = "Minor Variance Approved"
    else:
        status = "Approved"
    return {"status": status,
            "route": "EXCEPTION_QUEUE" if errors else "AUTO_APPROVAL",
            "exceptions": errors, "variances": variances}

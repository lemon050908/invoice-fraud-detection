"""Step 5: duplicate, Benford, Isolation Forest and amount checks with a risk score.

The risk score (0-100) is a rule-based priority score, NOT a fraud probability.
A flag means "a person should review this", not "this is fraud".
Run: python fraud_detection.py   (runs the tests on synthetic history)
"""
import math
import random
import re
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import chisquare
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

VECTORIZER = HashingVectorizer(analyzer="char", ngram_range=(2, 3),
                               n_features=512, alternate_sign=False)


def normalize_number(text):
    """Ignore case, punctuation, leading zeros and common O/0 and I/1 mix-ups."""
    text = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    text = re.sub(r"(?<=\d)O|O(?=\d)", "0", text)
    text = re.sub(r"(?<=\d)I|I(?=\d)", "1", text)
    return re.sub(r"(?<!\d)0+(?=\d)", "", text)


def digits(text):
    return "".join(re.findall(r"\d+", normalize_number(text)))


def embed(records):
    """Dense character n-gram vectors of the invoice number, total and line amounts."""
    texts = []
    for r in records:
        amounts = " ".join(f"{a:.2f}" for a in sorted(r.get("line_amounts", [])))
        texts.append(f"{normalize_number(r['invoice_number'])} {r['total']:.2f} {amounts}")
    return VECTORIZER.transform(texts).toarray()


def check_duplicates(invoice, history, threshold=0.80):
    """Compare with ALL earlier invoices from the same vendor, however old."""
    same_vendor = [h for h in history if h["vendor_id"] == invoice["vendor_id"]]
    if not same_vendor:
        return []
    scores = cosine_similarity(embed([invoice]), embed(same_vendor))[0]
    matches = []
    for old, score in zip(same_vendor, scores):
        same_number = normalize_number(old["invoice_number"]) == \
            normalize_number(invoice["invoice_number"])
        same_amount = abs(old["total"] - invoice["total"]) <= 0.01
        # Same amount alone is not enough: subscriptions repeat amounts legitimately
        supporting = (old["date"] == invoice["date"]
                      or (digits(old["invoice_number"]) != ""
                          and digits(old["invoice_number"]) == digits(invoice["invoice_number"])))
        if same_number:
            kind = "same invoice number"
        elif same_amount and supporting and score >= threshold:
            kind = "likely near-duplicate"
        else:
            continue
        matches.append({"matches": old["invoice_number"], "type": kind,
                        "cosine": round(float(score), 3)})
    return matches


def benford_test(amounts, min_count=100):
    """Chi-square test of leading digits. Only used when the data is suitable."""
    values = [a for a in amounts if math.isfinite(a) and a >= 1]
    if len(values) < min_count or max(values) / min(values) < 100:
        return {"status": "not_applicable",
                "reason": "needs 100+ amounts spanning at least a 100x range"}
    first = [int(str(int(v))[0]) for v in values]
    observed = np.array([first.count(d) for d in range(1, 10)])
    expected_share = np.log10(1 + 1 / np.arange(1, 10))
    expected = expected_share / expected_share.sum() * observed.sum()
    result = chisquare(observed, expected)
    deviation = float(np.mean(np.abs(observed / observed.sum() - expected_share)))
    flagged = bool(result.pvalue < 0.01 and deviation > 0.015)
    return {"status": "flagged" if flagged else "clear",
            "chi_square": round(float(result.statistic), 2),
            "p_value": float(result.pvalue), "mean_abs_deviation": round(deviation, 4)}


def behaviour_features(records):
    """Per invoice: amount vs usual amount, days since last bill, bills in last 30 days."""
    frame = pd.DataFrame(records).sort_values("date", kind="stable").reset_index(drop=True)
    rows = []
    for i in range(1, len(frame)):
        earlier, current = frame.iloc[:i], frame.iloc[i]
        usual = earlier["total"].median()
        gap = (current["date"] - earlier["date"].iloc[-1]).days
        recent = sum((current["date"] - d).days <= 30 for d in earlier["date"])
        rows.append([math.log(current["total"] / usual), math.log1p(gap), recent])
    return np.array(rows)


def amount_outlier(total, past_totals, limit=5.0):
    """Robust z-score on log amounts. Isolation Forest cannot tell how far outside
    the training range a value is, so large amount jumps need their own rule."""
    logs = np.log(past_totals)
    centre = np.median(logs)
    # The 0.05 floor stops tiny changes to near-fixed fees from being flagged
    spread = max(1.4826 * np.median(np.abs(logs - centre)), 0.05)
    z = float((math.log(total) - centre) / spread)
    return {"flagged": abs(z) > limit, "robust_z": round(z, 2)}


def check_behaviour(invoice, history, min_history=40):
    """Isolation Forest trained only on this vendor's earlier invoices."""
    past = sorted((h for h in history if h["vendor_id"] == invoice["vendor_id"]
                   and h["date"] <= invoice["date"]), key=lambda h: h["date"])
    if len(past) < min_history:
        return {"status": "insufficient_history", "history_count": len(past)}
    features = behaviour_features(past + [invoice])
    train, new = features[10:-1], features[-1:]  # skip the unstable first rows
    model = IsolationForest(n_estimators=200, random_state=42).fit(train)
    train_scores = model.score_samples(train)  # lower means more unusual
    new_score = model.score_samples(new)[0]
    percentile = float(np.mean(train_scores > new_score))
    return {"status": "flagged" if percentile >= 0.99 else "clear",
            "more_unusual_than": round(percentile, 3)}


def assess(invoice, history):
    """Combine the checks. If a required check cannot run, the invoice is held."""
    try:
        if not (math.isfinite(invoice["total"]) and invoice["total"] > 0):
            raise ValueError("total must be a positive number")
        if not normalize_number(invoice["invoice_number"]):
            raise ValueError("invoice number is missing")
        duplicates = check_duplicates(invoice, history)
        behaviour = check_behaviour(invoice, history)
        amount = None
        if behaviour["status"] != "insufficient_history":
            amount = amount_outlier(invoice["total"], [
                h["total"] for h in history if h["vendor_id"] == invoice["vendor_id"]
                and h["date"] <= invoice["date"]])
        benford = benford_test([h["total"] for h in history
                                if h["vendor_id"] == invoice["vendor_id"]
                                and h["date"] <= invoice["date"]])
    except Exception as error:  # fail closed: errors never clear an invoice
        return {"risk_score": None, "decision": "HOLD_FOR_REVIEW",
                "reasons": [f"fraud check failed: {error!r}"]}

    score, reasons = 0, []
    if duplicates:
        exact = any(m["type"] == "same invoice number" for m in duplicates)
        score += 90 if exact else 70
        reasons.append(f"duplicate: {duplicates[0]['type']} of {duplicates[0]['matches']}")
    if behaviour["status"] == "flagged":
        score += 50
        reasons.append("unusual vendor behaviour (Isolation Forest)")
    if amount and amount["flagged"]:
        score += 50
        reasons.append("amount far from this vendor's usual amount (robust z-score)")
    if benford["status"] == "flagged":
        score += 20
        reasons.append("vendor history deviates from Benford's Law")
    if behaviour["status"] == "insufficient_history":
        reasons.append("not enough history for the behaviour check")
    return {"risk_score": min(score, 100),
            "decision": "HOLD_FOR_REVIEW" if reasons else "NO_FLAGS",
            "reasons": reasons, "duplicates": duplicates,
            "behaviour": behaviour, "amount_check": amount, "benford": benford}


# ---------------------------------------------------------------- tests
def make_history(vendor, count, seed, amount=lambda r: r.gauss(50000, 4000)):
    rng, day, records = random.Random(seed), date(2024, 1, 1), []
    for i in range(count):
        day += timedelta(days=rng.randint(5, 9))
        total = round(amount(rng), 2)
        records.append({"vendor_id": vendor, "invoice_number": f"INV-{1000 + i}",
                        "date": day, "total": total, "line_amounts": [total]})
    return records


def run_tests():
    history = make_history("V-100", 120, seed=1)
    last = history[-1]
    next_day = last["date"] + timedelta(days=7)

    def new(**changes):
        record = {"vendor_id": "V-100", "invoice_number": "INV-1120", "date": next_day,
                  "total": 50500.0, "line_amounts": [50500.0]}
        record.update(changes)
        return record

    def copy_of(old, number):
        return new(invoice_number=number, total=old["total"], line_amounts=old["line_amounts"])

    results = []

    def check(name, passed, detail):
        results.append(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}\n       {detail}")

    def scenario(name, record, past, should_hold, reason=""):
        result = assess(record, past)
        passed = (result["decision"] == "HOLD_FOR_REVIEW") == should_hold \
            and any(reason in r for r in result["reasons"] or [""])
        check(name, passed, f"{result['decision']}, risk score {result['risk_score']}, "
                            f"{result['reasons']}")

    scenario("Normal invoice", new(), history, False)
    scenario("Exact duplicate", copy_of(history[-3], history[-3]["invoice_number"]),
             history, True, "same invoice number")
    scenario("Old duplicate, changed format (inv 001010)",
             copy_of(history[10], "inv 001010"), history, True, "duplicate")
    scenario("Near-duplicate with suffix (INV-1115A)",
             copy_of(history[115], "INV-1115A"), history, True, "near-duplicate")
    scenario("Same amount, new number and date",
             copy_of(history[-8], "INV-1120"), history, False)
    scenario("Amount spike (10x)", new(total=500000.0, line_amounts=[500000.0]),
             history, True, "robust z-score")
    burst = [new(invoice_number=f"INV-{2000 + i}", date=last["date"],
                 total=50000.0 + i * 137, line_amounts=[50000.0 + i * 137]) for i in range(8)]
    scenario("Billing burst (many bills on one day)",
             new(date=last["date"]), history + burst, True, "Isolation Forest")
    scenario("New vendor with no history", new(vendor_id="V-NEW"), history, True,
             "not enough history")
    scenario("Invalid total", new(total=float("nan")), history, True, "check failed")

    rng = random.Random(7)
    natural = [10 ** rng.uniform(2, 5) for _ in range(1000)]  # follows Benford
    invented = [rng.uniform(5000, 9999) for _ in range(950)] + \
               [rng.uniform(100, 99999) for _ in range(48)] + [100.0, 99999.0]
    for name, data, expected in [("Benford: natural-looking amounts", natural, "clear"),
                                 ("Benford: invented 5000-9999 amounts", invented, "flagged"),
                                 ("Benford: fixed fee, test not suitable", [999.0] * 200,
                                  "not_applicable")]:
        result = benford_test(data)
        check(name, result["status"] == expected, str(result))

    print(f"\n{sum(results)}/{len(results)} scenario tests passed")

    # False alarms: normal invoices the model was not trained on
    alarms, trials = 0, 100
    for seed in range(100, 100 + trials):
        records = make_history("V-100", 121, seed=seed)
        alarms += assess(records[-1], records[:-1])["decision"] == "HOLD_FOR_REVIEW"
    print(f"False alarms on normal synthetic invoices: {alarms}/{trials}")
    return all(results)


if __name__ == "__main__":
    raise SystemExit(0 if run_tests() else 1)

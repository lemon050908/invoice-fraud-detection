"""HTML for the human-in-the-loop review page. All invoice data is escaped."""
from html import escape as e

STYLE = """body{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}
.card{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1rem 0}
.tag{background:#fde8e8;border-radius:4px;padding:2px 6px;margin-right:4px;font-size:.8rem}
button{padding:.4rem .9rem;margin-right:.5rem}"""


def render_review_page(jobs):
    cards = []
    for job in jobs:
        p, r = job["payload"], job["result"] or {}
        tags = "".join(f'<span class="tag">{e(q)}</span>' for q in r.get("queues", []))
        reasons = "".join(f"<li>{e(str(x))}</li>" for x in r.get("reasons", []))
        cards.append(f"""<div class="card">
<b>{e(p["invoice_number"])}</b> &middot; vendor {e(p["vendor_id"])} &middot; PO {e(p["po_number"])}
&middot; total {e(str(p["total"]))} {e(p["currency"])}<br>
{tags} confidence {e(str(r.get("confidence")))}<br>
<small>job {e(job["job_id"])}</small>
<ul>{reasons}</ul>
<form method="post" action="/review/{e(job["job_id"])}">
<input name="reviewer" placeholder="Your name" required maxlength="50">
<button name="decision" value="approve">Approve</button>
<button name="decision" value="reject">Reject</button>
</form></div>""")
    body = "".join(cards) or "<p>No invoices are waiting for review.</p>"
    return (f"<!doctype html><meta charset='utf-8'><title>Invoice review</title>"
            f"<style>{STYLE}</style><h1>Invoices needing review ({len(jobs)})</h1>{body}"
            "<p><small>Approving here does not release payment.</small></p>")

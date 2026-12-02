"""Step 3: key-value extraction with LayoutLM, plus rule-based line-item parsing.

The base LayoutLM model has an UNTRAINED classification head, so this script
fine-tunes it on synthetic invoices first, then tests it on rendered, OCR-read ones.
"""
import argparse
import json
import random
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ingestion"))  # reuse the Step 2 OCR pipeline

BASE_MODEL = "microsoft/layoutlm-base-uncased"
MODEL_DIR = HERE / "model"
SAMPLES, OUTPUT = HERE / "samples", HERE / "output"
LABELS = ["O", "INVOICE_NUMBER", "VENDOR_TAX_ID", "TOTAL_AMOUNT"]
FIELDS = LABELS[1:]
WIDTH, HEIGHT = 1654, 2339

TRAIN_VENDORS = ["Example Supplies", "Demo Traders", "Sample Office Mart",
                 "Test Hardware", "Mock Stationers"]
TEST_VENDORS = ["Placeholder Goods", "Dummy Wholesale"]
PRODUCTS = ["Office Chair", "Desk Lamp", "Printer Paper", "Wireless Mouse",
            "White Board", "File Cabinet", "USB Cable", "Stapler Set"]


def load_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def make_invoice(rng, vendors):
    """Create one fictional invoice: image, labelled words and expected answers."""
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    words = []

    def put(x, y, text, label="O", size=34):
        font = load_font(size)
        for word in text.split():
            box = draw.textbbox((x, y), word, font=font)
            draw.text((x, y), word, font=font, fill="black")
            words.append({"text": word, "bbox": list(box), "label": label})
            x = box[2] + 14

    left, top = 120 + rng.randint(-20, 30), 120 + rng.randint(-20, 40)
    number = f"INV-{rng.randint(1000, 9999)}"
    tax_id = f"TX-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
    put(left, top, "SAMPLE INVOICE", size=64)
    put(left, top + 130, f"Vendor: {rng.choice(vendors)} (Fictional)")

    header = [(rng.choice(["Vendor Tax ID:", "Tax ID:", "Tax Registration:"]),
               tax_id, "VENDOR_TAX_ID"),
              (rng.choice(["Invoice Number:", "Invoice No:", "Bill Number:"]),
               number, "INVOICE_NUMBER"),
              ("Invoice Date:", f"2026-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}", "O"),
              ("PO Number:", f"PO-{rng.randint(1000, 9999)}", "O")]
    rng.shuffle(header)
    for i, (name, value, label) in enumerate(header):
        y = top + 195 + i * 65
        put(left, y, name)
        put(words[-1]["bbox"][2] + 18, y, value, label)

    columns = [left, left + 660, left + 870, left + 1160]
    table_y = top + 540
    for x, name in zip(columns, ["Description", "Qty", "Unit Price", "Total"]):
        put(x, table_y, name)

    items, total = [], Decimal("0")
    for i, product in enumerate(rng.sample(PRODUCTS, rng.randint(2, 5))):
        quantity, price = rng.randint(1, 20), Decimal(rng.randint(2, 100) * 50)
        amount = quantity * price
        total += amount
        row = [product, str(quantity), f"{price:.2f}", f"{amount:.2f}"]
        for x, value in zip(columns, row):
            put(x, table_y + 100 + i * 80, value)
        items.append({"description": product, "quantity": str(quantity),
                      "unit_price": row[2], "amount": row[3]})

    total_y = table_y + 120 + len(items) * 80 + rng.randint(0, 50)
    put(columns[2], total_y, rng.choice(["Total:", "Grand Total:", "Amount Due:"]))
    put(words[-1]["bbox"][2] + 18, total_y, f"{total:.2f}", "TOTAL_AMOUNT")
    expected = {"INVOICE_NUMBER": number, "VENDOR_TAX_ID": tax_id,
                "TOTAL_AMOUNT": f"{total:.2f}", "line_items": items}
    return image, words, expected


def normalize_box(box, width, height):
    """Scale pixel coordinates to the 0-1000 range that LayoutLM expects."""
    sizes = (width, height, width, height)
    return [max(0, min(1000, int(1000 * v / s))) for v, s in zip(box, sizes)]


def encode_page(words, width, height, tokenizer, max_length=512):
    """Turn words and boxes into model inputs, splitting long pages into chunks."""
    chunks = []

    def new_chunk():
        return {"input_ids": [tokenizer.cls_token_id], "bbox": [[0, 0, 0, 0]],
                "labels": [-100], "word_index": [None]}

    def close(chunk):
        chunk["input_ids"].append(tokenizer.sep_token_id)
        chunk["bbox"].append([1000, 1000, 1000, 1000])
        chunk["labels"].append(-100)
        chunk["word_index"].append(None)
        chunks.append(chunk)

    chunk = new_chunk()
    for index, word in enumerate(words):
        tokens = tokenizer.tokenize(word["text"]) or [tokenizer.unk_token]
        ids = tokenizer.convert_tokens_to_ids(tokens)[:max_length - 2]
        if len(chunk["input_ids"]) + len(ids) > max_length - 1:
            close(chunk)
            chunk = new_chunk()
        box = normalize_box(word["bbox"], width, height)
        label = LABELS.index(word.get("label", "O"))
        for position, token_id in enumerate(ids):
            chunk["input_ids"].append(token_id)
            chunk["bbox"].append(box)
            # Only the first piece of each word is used for training and prediction
            chunk["labels"].append(label if position == 0 else -100)
            chunk["word_index"].append(index if position == 0 else None)
    close(chunk)
    return chunks


def load_model(source):
    """Load the LayoutLM tokenizer and token classification model."""
    from transformers import AutoTokenizer, LayoutLMForTokenClassification
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = LayoutLMForTokenClassification.from_pretrained(
        source, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)})
    return tokenizer, model


def train(count, epochs, batch_size=4):
    import torch

    torch.manual_seed(42)
    rng = random.Random(42)
    print("Loading base model (first run downloads it)...", flush=True)
    tokenizer, model = load_model(BASE_MODEL)

    # Freeze the lower layers so that CPU training is faster
    for part in [model.layoutlm.embeddings, *model.layoutlm.encoder.layer[:8]]:
        for parameter in part.parameters():
            parameter.requires_grad = False

    data = []
    for _ in range(count):
        _, words, _ = make_invoice(rng, TRAIN_VENDORS)
        data.extend(encode_page(words, WIDTH, HEIGHT, tokenizer))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4)
    # Most words are "O", so give the three fields more weight
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 5.0, 5.0, 5.0]), ignore_index=-100)
    model.train()
    for epoch in range(epochs):
        rng.shuffle(data)
        total_loss, steps = 0.0, 0
        for start in range(0, len(data), batch_size):
            batch = data[start:start + batch_size]
            length = max(len(c["input_ids"]) for c in batch)

            def pad(key, value):
                return torch.tensor([c[key] + [value] * (length - len(c[key]))
                                     for c in batch])

            ids = pad("input_ids", tokenizer.pad_token_id)
            mask = torch.tensor([[1] * len(c["input_ids"]) +
                                 [0] * (length - len(c["input_ids"])) for c in batch])
            logits = model(input_ids=ids, bbox=pad("bbox", [0, 0, 0, 0]),
                           attention_mask=mask).logits
            loss = loss_function(logits.view(-1, len(LABELS)), pad("labels", -100).view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            steps += 1
            if steps % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, step {steps}, "
                      f"average loss {total_loss / steps:.4f}", flush=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "training_done.txt").write_text("ok")
    print(f"Model saved to {MODEL_DIR}")


def extract_fields(words, width, height, tokenizer, model):
    """Run token classification and keep the most confident word for each field."""
    import torch

    model.eval()
    best = {field: None for field in FIELDS}
    for chunk in encode_page(words, width, height, tokenizer):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([chunk["input_ids"]]),
                           bbox=torch.tensor([chunk["bbox"]])).logits[0]
        scores, predictions = logits.softmax(-1).max(-1)
        for position, index in enumerate(chunk["word_index"]):
            if index is None:
                continue
            label = LABELS[int(predictions[position])]
            score = float(scores[position])
            if label != "O" and (best[label] is None or score > best[label]["score"]):
                best[label] = {"value": words[index]["text"], "score": round(score, 4),
                               "bbox": words[index]["bbox"]}
    return best


def group_rows(words):
    """Group words whose vertical centres are close together."""
    rows = []
    for word in sorted(words, key=lambda w: (w["bbox"][1] + w["bbox"][3]) / 2):
        centre = (word["bbox"][1] + word["bbox"][3]) / 2
        height = word["bbox"][3] - word["bbox"][1]
        if rows and abs(centre - rows[-1]["centre"]) <= max(12, height * 0.6):
            rows[-1]["words"].append(word)
        else:
            rows.append({"centre": centre, "words": [word]})
    return [sorted(r["words"], key=lambda w: w["bbox"][0]) for r in rows]


def parse_line_items(words, width):
    """Rule-based table parser for left-aligned Description/Qty/Unit Price/Total tables."""
    starts, items = None, []
    for row in group_rows(words):
        texts = [w["text"].lower().strip(":") for w in row]
        if starts is None:
            if all(name in texts for name in ("description", "qty", "unit", "total")):
                starts = [row[texts.index(n)]["bbox"][0] for n in ("qty", "unit", "total")]
            continue
        if re.match(r"^(total|grand total|sub ?total|amount due)\b", " ".join(texts)):
            break
        cells = [[], [], [], []]
        for word in row:
            column = sum(word["bbox"][0] >= s - 0.03 * width for s in starts)
            cells[column].append(word["text"])
        if all(cells):
            item = dict(zip(["description", "quantity", "unit_price", "amount"],
                            [" ".join(c) for c in cells]))
            try:
                numbers = [Decimal(item[k].replace(",", ""))
                           for k in ("quantity", "unit_price", "amount")]
                item["arithmetic_ok"] = abs(numbers[0] * numbers[1] - numbers[2]) <= Decimal("0.05")
            except InvalidOperation:
                item["arithmetic_ok"] = False
            items.append(item)
    return items


def prepare_test_set(count=5):
    """Render tilted test invoices and read them with the Step 2 OCR pipeline."""
    from ingestion_pipeline import process_file

    rng = random.Random(2026)
    SAMPLES.mkdir(exist_ok=True)
    cases = []
    for i in range(1, count + 1):
        image, _, expected = make_invoice(rng, TEST_VENDORS)
        path = SAMPLES / f"test_invoice_{i}.png"
        image.rotate(rng.uniform(-3, 3), resample=Image.Resampling.BICUBIC,
                     fillcolor="white").save(path)
        page = process_file(path, OUTPUT / "ocr")["pages"][0]
        cases.append((path.name, page, expected))
    return cases


def evaluate(tokenizer, model):
    field_hits, table_hits, report = 0, 0, []
    cases = prepare_test_set()
    for name, page, expected in cases:
        fields = extract_fields(page["words"], page["width"], page["height"], tokenizer, model)
        items = parse_line_items(page["words"], page["width"])
        values = {k: (v["value"] if v else None) for k, v in fields.items()}
        checks = {k: values[k] == expected[k] for k in FIELDS}
        found = [{k: v for k, v in item.items() if k != "arithmetic_ok"} for item in items]
        table_ok = found == expected["line_items"]
        field_hits += sum(checks.values())
        table_hits += table_ok
        result = {"file": name, "key_values": values, "details": fields,
                  "line_items": items, "expected": expected,
                  "field_matches": checks, "line_items_match": table_ok}
        (OUTPUT / f"{Path(name).stem}_extracted.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        report.append(result)

    print("\n===== TEST RESULTS (synthetic invoices) =====")
    for result in report:
        print(f"{result['file']}: {result['key_values']}")
        print(f"  field matches: {sum(result['field_matches'].values())}/3, "
              f"line items match: {result['line_items_match']}")
    print(f"\nKey-value fields correct (LayoutLM): {field_hits}/{len(cases) * 3}")
    print(f"Line-item tables correct (rules):    {table_hits}/{len(cases)}")
    passed = field_hits == len(cases) * 3 and table_hits == len(cases)
    print("RESULT:", "PASS" if passed else "NEEDS REVIEW")


def main():
    parser = argparse.ArgumentParser(description="LayoutLM invoice extraction")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--train-size", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.retrain or not (MODEL_DIR / "training_done.txt").exists():
        train(args.train_size, args.epochs)
    evaluate(*load_model(str(MODEL_DIR)))


if __name__ == "__main__":
    main()

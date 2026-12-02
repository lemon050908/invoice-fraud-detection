"""Step 2: ingest invoice PDFs/images, preprocess with OpenCV, run Tesseract OCR."""
import argparse
import json
import os
import queue
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract

WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(WINDOWS_TESSERACT):
    pytesseract.pytesseract.tesseract_cmd = WINDOWS_TESSERACT

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# For multi-page TIFF files, only the first page is read.


def load_pages(path):
    """Return a list of BGR image arrays, one per page."""
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(path))
        try:
            pages = []
            for i in range(len(pdf)):
                pil = pdf[i].render(scale=300 / 72).to_pil().convert("RGB")
                pages.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
            return pages
        finally:
            pdf.close()
    # imdecode also handles Windows paths with non-English characters
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return [image]


def rotate(image, angle, border):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += (new_w - w) / 2
    matrix[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(image, matrix, (new_w, new_h),
                          flags=cv2.INTER_LINEAR, borderValue=border)


def find_skew(binary):
    """Return the correction angle (within +/-10 degrees) that best aligns text rows."""
    ink = 255 - binary
    scale = min(1.0, 1000 / max(ink.shape))
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def score(angle):
        rows = rotate(small, angle, 0).sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(rows) ** 2))

    angles = np.arange(-10, 10.01, 0.25)
    return float(max(angles, key=score))


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 15)
    angle = find_skew(binary)
    return rotate(binary, angle, 255), angle


def run_ocr(image):
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT,
                                     config="--psm 4")
    words, lines = [], {}
    for i, raw in enumerate(data["text"]):
        word, conf = raw.strip(), float(data["conf"][i])
        if not word or conf < 0:
            continue
        x, y = data["left"][i], data["top"][i]
        box = [x, y, x + data["width"][i], y + data["height"][i]]
        words.append({"text": word, "confidence": conf, "bbox": box})
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    raw_text = "\n".join(" ".join(items) for items in lines.values())
    return raw_text, words


def process_file(path, output_dir="output"):
    path, output_dir = Path(path), Path(output_dir)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{path.stem}_{path.suffix[1:].lower()}"
    result = {"source_file": path.name,
              "bbox_format": "[x_min, y_min, x_max, y_max] in pixels on the deskewed page",
              "pages": []}

    for number, image in enumerate(load_pages(path), start=1):
        processed, angle = preprocess(image)
        raw_text, words = run_ocr(processed)
        boxed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        for item in words:
            x1, y1, x2, y2 = item["bbox"]
            cv2.rectangle(boxed, (x1, y1), (x2, y2), (0, 0, 255), 2)
        ok, encoded = cv2.imencode(".png", boxed)
        if not ok:
            raise RuntimeError("Could not create the boxed image")
        encoded.tofile(str(output_dir / f"{stem}_page{number}_boxes.png"))
        result["pages"].append({"page": number, "correction_angle": angle,
                                "width": processed.shape[1], "height": processed.shape[0],
                                "raw_text": raw_text, "words": words})
        print(f"\n--- {path.name}, page {number}: {len(words)} words, "
              f"correction angle {angle:.2f} ---\n{raw_text}")
        for item in words[:5]:
            print(f"  {item['text']!r}: {item['bbox']}")

    if not any(page["words"] for page in result["pages"]):
        raise RuntimeError("No words were detected")
    json_path = output_dir / f"{stem}_ocr.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {json_path}")
    return result


def wait_until_ready(path, timeout=60):
    """Wait until the file stops changing, so half-copied files are not read."""
    last, stable, end = None, 0, time.time() + timeout
    while time.time() < end:
        info = path.stat()
        current = (info.st_size, info.st_mtime)
        stable = stable + 1 if current == last and info.st_size > 0 else 0
        if stable >= 2:
            return
        last = current
        time.sleep(1)
    raise TimeoutError(f"File did not become ready: {path.name}")


def move_to(path, folder):
    folder.mkdir(exist_ok=True)
    target = folder / path.name
    if target.exists():
        target = folder / f"{path.stem}_{time.time_ns()}{path.suffix}"
    shutil.move(str(path), str(target))


def watch_inbox(folder):
    """Process files as they arrive in a simulated Accounts Payable inbox."""
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    inbox = Path(folder)
    inbox.mkdir(parents=True, exist_ok=True)
    events = queue.Queue()

    class Handler(FileSystemEventHandler):
        def on_created(self, event):
            if not event.is_directory:
                events.put(Path(event.src_path))

        def on_moved(self, event):
            if not event.is_directory:
                events.put(Path(event.dest_path))

    observer = Observer()
    observer.schedule(Handler(), str(inbox), recursive=False)
    observer.start()
    for existing in inbox.iterdir():  # files already waiting
        if existing.is_file():
            events.put(existing)
    print(f"Watching {inbox.resolve()} (press Ctrl+C to stop)", flush=True)

    try:
        while True:
            try:
                path = events.get(timeout=1)
            except queue.Empty:
                continue
            if not path.is_file() or path.suffix.lower() not in SUPPORTED:
                continue
            try:
                wait_until_ready(path)
                # A unique output folder keeps results from same-named files
                process_file(path, Path("output") / f"inbox_{time.time_ns()}")
                move_to(path, inbox / "processed")
            except Exception as error:
                print(f"Failed: {path.name}: {error}")
                if path.exists():
                    try:
                        move_to(path, inbox / "failed")
                    except OSError as move_error:
                        print(f"Could not move {path.name}: {move_error}")
    except KeyboardInterrupt:
        print("\nStopped watching.")
    finally:
        observer.stop()
        observer.join()


def main():
    parser = argparse.ArgumentParser(description="Invoice ingestion and OCR")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="Process one invoice file")
    group.add_argument("--watch", help="Watch an inbox folder")
    args = parser.parse_args()
    if args.input:
        process_file(args.input)
    else:
        watch_inbox(args.watch)


if __name__ == "__main__":
    main()

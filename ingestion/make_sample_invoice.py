"""Create a fictional, slightly tilted sample invoice (PNG and PDF)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


img = Image.new("RGB", (1654, 2339), "white")  # A4 at 200 DPI
draw = ImageDraw.Draw(img)


def text(x, y, value, size=34):
    draw.text((x, y), value, fill="black", font=load_font(size))


text(120, 120, "SAMPLE INVOICE", 64)
text(120, 260, "Vendor: Example Supplies (Fictional)")
text(120, 320, "Invoice Number: INV-1001")
text(120, 380, "Invoice Date: 2026-11-15")
text(120, 440, "PO Number: PO-5001")

columns = (120, 780, 990, 1280)
for x, heading in zip(columns, ("Description", "Qty", "Unit Price", "Total")):
    text(x, 600, heading)
draw.line((120, 660, 1530, 660), fill="black", width=3)

rows = [("Office Chair", "4", "2500.00", "10000.00"),
        ("Desk Lamp", "10", "600.00", "6000.00"),
        ("Printer Paper", "20", "250.00", "5000.00")]
for i, row in enumerate(rows):
    for x, value in zip(columns, row):
        text(x, 700 + i * 80, value)

draw.line((120, 960, 1530, 960), fill="black", width=3)
text(990, 1010, "Total: 21000.00")

tilted = img.rotate(3, resample=Image.Resampling.BICUBIC, fillcolor="white")
Path("samples").mkdir(exist_ok=True)
tilted.save("samples/sample_invoice.png", dpi=(200, 200))
tilted.save("samples/sample_invoice.pdf", resolution=200)
print("Created samples/sample_invoice.png and samples/sample_invoice.pdf")

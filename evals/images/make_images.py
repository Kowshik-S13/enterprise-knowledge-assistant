"""Draw the test images used by the image eval cases.

    uv run --extra ui python evals/images/make_images.py

The PNGs are committed; rerun this only to change them. Pillow comes with the `ui` extra.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def robot_error_screen() -> Image.Image:
    """The status display of an NR-200 showing fault E-217 (no explanation on screen)."""
    img = Image.new("RGB", (800, 480), "#1b1f24")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((30, 30, 770, 450), radius=24, fill="#0b1620", outline="#3a4654", width=6)
    d.rectangle((54, 54, 746, 110), fill="#13283a")
    d.text((74, 66), "NORTHWIND  NR-200   ·   UNIT 07", font=font(30), fill="#9fb7cc")
    d.text((74, 150), "FAULT", font=font(44), fill="#f2a33a")
    d.text((74, 205), "E-217", font=font(120), fill="#f2a33a")
    d.text((74, 350), "Mission paused", font=font(32), fill="#d8dee6")
    d.text((74, 395), "Battery 64%     Zone B-3     14:07", font=font(26), fill="#7f93a6")
    return img


def purchase_request() -> Image.Image:
    """A purchase request naming a robot model and quantity (the question names neither)."""
    img = Image.new("RGB", (900, 560), "#fbfaf7")
    d = ImageDraw.Draw(img)
    ink, muted, rule = "#1f2328", "#5b6470", "#c9ced6"
    d.text((50, 40), "PURCHASE REQUEST", font=font(40), fill=ink)
    d.text((620, 52), "PR-2026-118", font=font(26), fill=muted)
    d.line((50, 100, 850, 100), fill=rule, width=3)
    d.text((50, 125), "Requested by: Pune distribution centre", font=font(26), fill=ink)
    d.text((50, 165), "Needed by: 15 January 2027", font=font(26), fill=ink)
    d.rectangle((50, 220, 850, 270), fill="#eef1f5")
    d.text((70, 233), "Item", font=font(26), fill=muted)
    d.text((520, 233), "Model", font=font(26), fill=muted)
    d.text((740, 233), "Qty", font=font(26), fill=muted)
    d.text((70, 295), "Autonomous mobile robot", font=font(26), fill=ink)
    d.text((520, 295), "NR-200X", font=font(26), fill=ink)
    d.text((740, 295), "12", font=font(26), fill=ink)
    d.line((50, 345, 850, 345), fill=rule, width=2)
    d.text((70, 370), "Software: FleetOS licence, 1 year, one per robot", font=font(26), fill=ink)
    d.text((50, 470), "Approved: ____________________", font=font(26), fill=muted)
    return img


if __name__ == "__main__":
    robot_error_screen().save(HERE / "nr200-error-screen.png", optimize=True)
    purchase_request().save(HERE / "purchase-request.png", optimize=True)
    print("wrote", sorted(p.name for p in HERE.glob("*.png")))

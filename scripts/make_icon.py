"""Draw the app icon (assets/app.ico): candlesticks and a rising trend line on a dark rounded tile.

    python scripts/make_icon.py

Drawn large and scaled down, so every Windows size (16 to 256 px) stays crisp.
"""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "app.ico"
S = 1024  # drawing size; scaled to the icon sizes below
GREEN, RED, GOLD = (38, 201, 120), (235, 77, 75), (255, 196, 61)


def draw() -> Image.Image:
    image = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle((32, 32, S - 32, S - 32), radius=200, fill=(22, 27, 38), outline=(52, 60, 78), width=16)
    # (x centre, wick top, body top, body bottom, wick bottom, colour): a pullback, then a breakout
    candles = [
        (250, 520, 560, 700, 760, GREEN),
        (410, 440, 480, 620, 680, RED),
        (570, 360, 400, 560, 610, GREEN),
        (730, 210, 250, 470, 520, GREEN),
    ]
    for x, wick_top, top, bottom, wick_bottom, colour in candles:
        pen.rectangle((x - 9, wick_top, x + 9, wick_bottom), fill=colour)
        pen.rounded_rectangle((x - 52, top, x + 52, bottom), radius=14, fill=colour)
    pen.line([(170, 800), (410, 690), (570, 640), (850, 300)], fill=GOLD, width=34, joint="curve")
    pen.polygon([(850, 300), (790, 318), (842, 368)], fill=GOLD)  # arrow head
    return image


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    big = draw()
    big.save(OUT, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    big.resize((256, 256), Image.LANCZOS).save(OUT.with_suffix(".png"))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

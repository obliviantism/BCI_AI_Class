"""Run with python3 codes/linearBaselines.py (Pillow >= 9)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "docs" / "LinearBaselinesFlow.png"
INK = "#162b40"
S = 2


def render():
    im = Image.new("RGB", (1800*S, 720*S), "white")
    draw = ImageDraw.Draw(im)

    def label(x, y, text, size=34, bold=False, color=INK):
        for family in (("Arial Unicode", "DejaVuSans") if "Σ" in text else ("Arial Bold" if bold else "Arial",
                       "DejaVuSans-Bold" if bold else "DejaVuSans")):
            try:
                font = ImageFont.truetype(family + ".ttf", size*S)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("Install Arial or DejaVu Sans")
        draw.text((x*S, y*S), text, font=font, anchor="mm", fill=color)

    def box(x, y, width, height, fill):
        draw.rounded_rectangle((x*S, y*S, (x+width)*S, (y+height)*S),
                               16*S, fill, INK, 3*S)

    def arrow(x, end, y):
        draw.line((x*S, y*S, (end-12)*S, y*S), INK, 4*S)
        draw.polygon([(end*S, y*S), ((end-19)*S, (y-11)*S),
                      ((end-19)*S, (y+11)*S)], INK)

    label(900, 58, "Linear baselines (LR & LDA)", 55, True)
    label(900, 122, "Rest vs. wrist movement  •  2-second ECoG windows at 500 Hz", 35)
    stages = [
        (20, 260, "#fae1dd", "ECoG input", "64 channels", "1,000 samples"),
        (340, 300, "#ffe6c8", "Periodogram", "Hann window", "Power spectrum"),
        (700, 360, "#cbe9f6", "Log band power", "64 channels", "× 5 bands"),
    ]
    for x, width, fill, title, first, second in stages:
        box(x, 280, width, 196, fill)
        mid = x + width//2
        label(mid, 324, title, 37, True)
        label(mid, 384, first)
        label(mid, 432, second)
    arrow(280, 340, 378)
    arrow(640, 700, 378)
    box(474, 520, 586, 70, "#d9edd5")
    label(767, 555, "Flatten + z-score → 320 features", 34, True)
    # Route the standardized feature vector into both classifiers.
    draw.line([(880*S,476*S),(880*S,520*S)], INK, 4*S)
    draw.line([(1060*S,555*S),(1110*S,555*S),
               (1110*S,274*S)], INK, 4*S)
    for y, title, detail, formula in [
        (274, "Logistic regression", "L2 regularization", "P(movement | x) = σ(wᵀx + b)"),
        (502, "Linear discriminant analysis", "Automatic covariance shrinkage", "w = Σ⁻¹(μ₁ − μ₀)"),
    ]:
        arrow(1110, 1160, y)
        box(1160, y-95, 620, 190, "#e5e5f8")
        label(1470, y-48, title, 38, True)
        label(1470, y+3, detail, 33)
        label(1470, y+55, formula, 38)
    label(900, 672, "Frequency bands (Hz)     4–8   ·   8–13   ·   13–30   ·   30–70   ·   70–150", 34)
    im.save(OUT, dpi=(300, 300))


if __name__ == "__main__":
    render()

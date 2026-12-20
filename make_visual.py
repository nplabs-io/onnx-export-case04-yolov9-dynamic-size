"""Step 3: build the before/after picture ONLY from results/error.json and
results/fixed.json. If a number is missing there, no picture is made.

usage: python make_visual.py
"""
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from yolo_post import bus_image_path, match_flags

BROKEN = "dynamo_auto"
FIXED = "dynamo_multiple_of_32"
SIZES = ["480x640", "1280x1280"]  # neither is the export size (640x640)
GREEN, RED, WHITE, INK = (40, 160, 70), (210, 40, 40), (255, 255, 255), (20, 20, 20)
PANEL_W, GAP, TOP, BOTTOM = 420, 24, 240, 120


def font(size):
    return ImageFont.load_default(size=size)


def to_photo(box, lb, scale):
    r, px, py = lb
    x1, y1, x2, y2 = box
    return [((x1 - px) / r) * scale, ((y1 - py) / r) * scale,
            ((x2 - px) / r) * scale, ((y2 - py) / r) * scale]


def dashed_rect(d, b, color, dash=8, width=2):
    x1, y1, x2, y2 = b
    for a, c in (((x1, y1), (x2, y1)), ((x1, y2), (x2, y2)), ((x1, y1), (x1, y2)), ((x2, y1), (x2, y2))):
        length = max(abs(c[0] - a[0]), abs(c[1] - a[1]))
        n = int(length // (2 * dash)) + 1
        for i in range(n):
            t0, t1 = 2 * i * dash / max(length, 1), min((2 * i + 1) * dash / max(length, 1), 1)
            if t0 >= 1:
                break
            d.line([a[0] + (c[0] - a[0]) * t0, a[1] + (c[1] - a[1]) * t0,
                    a[0] + (c[0] - a[0]) * t1, a[1] + (c[1] - a[1]) * t1], fill=color, width=width)


def broken_panel(photo, report):
    paths = report["paths"]
    failed = [p for p in paths.values() if p["export"] == "FAILED"]
    if BROKEN not in paths or paths[BROKEN]["export"] != "FAILED":
        sys.exit(f"results/error.json has no failed {BROKEN} export: nothing to show")
    img = ImageEnhance.Brightness(ImageEnhance.Color(photo).enhance(0.0)).enhance(0.35)
    d = ImageDraw.Draw(img)
    cx = img.width / 2
    d.text((cx, 70), "export FAILED", font=font(40), fill=RED, anchor="mm")
    d.text((cx, 120), "no ONNX file is written", font=font(22), fill=WHITE, anchor="mm")
    err = paths[BROKEN]["export_error"]
    y = 190
    for line in textwrap.wrap(err, 34):
        d.text((24, y), line, font=font(21), fill=WHITE)
        y += 30
    y += 30
    for line in textwrap.wrap(f"Same error with {len(failed)}/{len(paths)} ways of declaring a dynamic "
                              "height and width (Dim.AUTO, Dim.DYNAMIC, named Dim, dynamic_axes).", 36):
        d.text((24, y), line, font=font(20), fill=(200, 200, 200))
        y += 28
    sub = f"{len(failed)}/{len(paths)} dynamic exports crash"
    return img, "Before - default dynamo export", sub, RED


def fixed_panel(photo, scale, report, size):
    entry = report["paths"][FIXED]["sizes"][size]
    if entry.get("status") != "ok":
        sys.exit(f"no measured result for {FIXED} {size}: {entry}")
    lb = report["letterbox"][size]
    ref, got = report["pytorch"][size], entry["onnx"]
    img = photo.copy()
    d = ImageDraw.Draw(img)
    for r in ref:
        dashed_rect(d, to_photo(r["box"], lb, scale), WHITE)
    for g, ok in zip(got, match_flags(ref, got)):
        d.rectangle(to_photo(g["box"], lb, scale), outline=GREEN if ok else RED, width=4)
    good = entry["matched"] == entry["pytorch_dets"]
    sub = f"{entry['matched']}/{entry['pytorch_dets']} boxes match PyTorch"
    return img, f"After - ONNX at {size.replace('x', ' x ')}", sub, GREEN if good else RED


def main():
    error = json.loads(Path("results/error.json").read_text())
    fixed = json.loads(Path("results/fixed.json").read_text())

    src = Image.open(bus_image_path()).convert("RGB")
    scale = PANEL_W / src.width
    photo = src.resize((PANEL_W, round(src.height * scale)), Image.BILINEAR)
    panels = [broken_panel(photo, error)] + [fixed_panel(photo, scale, fixed, s) for s in SIZES]

    W = 3 * PANEL_W + 4 * GAP
    H = TOP + photo.height + BOTTOM
    canvas = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    d.text((W / 2, 45), "YOLOv9t, dynamic input size, new PyTorch ONNX exporter.", font=font(38), fill=INK, anchor="mm")
    d.text((W / 2, 95), "Before: the export crashes.  After: declare H and W as multiples of 32.",
           font=font(30), fill=INK, anchor="mm")
    for i, (img, title, sub, color) in enumerate(panels):
        x = GAP + i * (PANEL_W + GAP)
        d.text((x + PANEL_W / 2, 158), title, font=font(28), fill=INK, anchor="mm")
        d.text((x + PANEL_W / 2, 203), sub, font=font(30), fill=color, anchor="mm")
        canvas.paste(img, (x, TOP))
    y = TOP + photo.height
    d.text((W / 2, y + 38), "Thick box = ONNX Runtime (green = matches PyTorch, red = does not)    Dashed white = PyTorch, same input tensor",
           font=font(21), fill=INK, anchor="mm")
    env = fixed["env"]
    d.text((W / 2, y + 80), f"official yolov9t.pt, unmodified - torch {env['torch']} - onnxruntime {env['onnxruntime']} CPU - "
           f"opset {env['opset']} - exported at 640 x 640 - match = same class, IoU >= 0.5", font=font(18), fill=(120, 120, 120), anchor="mm")

    Path("docs").mkdir(exist_ok=True)
    out = Path("docs") / "case04_before_after.png"
    canvas.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

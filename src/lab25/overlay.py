"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    return [round(value * size / 1000) for value, size in zip(box, (img_w, img_h, img_w, img_h))]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    stroke = max(3, round(min(width, height) / 200))
    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, width, height)
        rect = (min(x1, width - 1), min(y1, height - 1), min(x2, width - 1), min(y2, height - 1))
        draw.rectangle(rect, outline=color, width=stroke)
        label_y = max(0, y1 - 14) if label == "GOLD" else min(y2 + 1, max(0, height - 14))
        position = (min(x1, max(0, width - 34)), label_y)
        draw.rectangle(draw.textbbox(position, label), fill="black")
        draw.text(position, label, fill=color)

    if caption:
        draw.rectangle(draw.textbbox((2, 2), caption), fill="black")
        draw.text((2, 2), caption, fill="white")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG")
    return target

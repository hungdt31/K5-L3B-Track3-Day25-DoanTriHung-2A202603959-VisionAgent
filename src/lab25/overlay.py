"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    px1 = max(0, min(img_w, round(x1 * img_w / 1000.0)))
    py1 = max(0, min(img_h, round(y1 * img_h / 1000.0)))
    px2 = max(0, min(img_w, round(x2 * img_w / 1000.0)))
    py2 = max(0, min(img_h, round(y2 * img_h / 1000.0)))
    return [px1, py1, px2, py2]


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    lw = max(3, round(min(w, h) / 160))
    font = _load_font(max(14, round(min(w, h) / 36)))

    def _draw_one(box, color, label: str, tag_bottom: bool = False):
        if not box or len(box) != 4:
            return
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 4
        if tag_bottom:
            ty = min(h - th - 2 * pad, y2)
        else:
            ty = y1 - th - 2 * pad if y1 >= th + 2 * pad else y1
        tx = max(0, min(w - tw - 2 * pad, x1))
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=color)
        draw.text((tx + pad, ty + pad - tb[1]), label, fill=(255, 255, 255), font=font)

    _draw_one(gold_box, GOLD_COLOR, "GOLD", tag_bottom=False)
    _draw_one(pred_box, PRED_COLOR, "PRED", tag_bottom=True)

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 6
        draw.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill=(0, 0, 0))
        draw.text((pad, pad - tb[1]), caption, fill=(255, 255, 255), font=font)

    img.save(out, format="PNG")
    return out

"""Bước 3 — Convention Probe: suy ra quy ước toạ độ của model từ 3 ảnh probe có gold box."""
from __future__ import annotations

import json
from pathlib import Path

from .constants import EVIDENCE_HINTS
from .geometry import iou
from .io_utils import abs_image_path, gold_by_split, image_size
from .parsing import extract_raw_box
from .prompts import PROBE_SYSTEM_PROMPT, PROBE_USER_PROMPT

SCALES = ("norm1000", "relative01", "absolute_pixels")
ORDERS = ("xyxy", "yxyx")


def convert_with(raw_box, img_w: int, img_h: int, scale: str, order: str) -> list[float]:
    """Quy đổi raw_box theo giả thuyết (scale, order) về [xmin, ymin, xmax, ymax] 0–1000.

    scale: "norm1000" (0–1000) | "relative01" (0–1) | "absolute_pixels" (pixel theo img_w, img_h)
    order: "xyxy" ([x1,y1,x2,y2]) | "yxyx" ([y1,x1,y2,x2])
    Kết quả: sắp xếp lại để min < max, clip vào [0, 1000], làm tròn 1 chữ số thập phân.
    """
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise ValueError("raw_box must have 4 numeric coordinates")
    a, b, c, d = (float(v) for v in raw_box)
    if order == "xyxy":
        x1, y1, x2, y2 = a, b, c, d
    elif order == "yxyx":
        y1, x1, y2, x2 = a, b, c, d
    else:
        raise ValueError(f"Unsupported order: {order}")

    if scale == "norm1000":
        pass
    elif scale == "relative01":
        x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
    elif scale == "absolute_pixels":
        if img_w <= 0 or img_h <= 0:
            raise ValueError("img_w and img_h must be > 0 for absolute_pixels")
        x1 = x1 * 1000.0 / img_w
        x2 = x2 * 1000.0 / img_w
        y1 = y1 * 1000.0 / img_h
        y2 = y2 * 1000.0 / img_h
    else:
        raise ValueError(f"Unsupported scale: {scale}")

    xmin, xmax = sorted((x1, x2))
    ymin, ymax = sorted((y1, y2))
    clip = lambda v: round(max(0.0, min(1000.0, v)), 1)  # noqa: E731
    return [clip(xmin), clip(ymin), clip(xmax), clip(ymax)]


def infer_convention(samples: list[dict]) -> dict:
    """Chọn (scale, order) cho mean IoU lớn nhất trên các mẫu probe.

    samples: [{"raw_box": [...], "gold_box_norm1000": [...], "img_w": int, "img_h": int}, ...]
             (raw_box có thể None nếu model không trả box — bỏ qua mẫu đó khi chấm giả thuyết)
    Trả về: {"inferred_scale", "inferred_order", "mean_iou", "hypotheses": [{scale, order, mean_iou}, ...]}
    Tie-break: ưu tiên thứ tự trong SCALES rồi ORDERS (norm1000/xyxy trước).
    """
    valid = [
        s for s in samples
        if s.get("raw_box") is not None
        and isinstance(s.get("raw_box"), (list, tuple))
        and len(s["raw_box"]) == 4
        and s.get("gold_box_norm1000") is not None
    ]
    hypotheses = []
    best = None
    for scale in SCALES:
        for order in ORDERS:
            if valid:
                scores = [
                    iou(convert_with(s["raw_box"], s["img_w"], s["img_h"], scale, order),
                        s["gold_box_norm1000"])
                    for s in valid
                ]
                mean_iou = round(sum(scores) / len(scores), 4)
            else:
                mean_iou = 0.0
            entry = {"scale": scale, "order": order, "mean_iou": mean_iou}
            hypotheses.append(entry)
            if best is None or mean_iou > best["mean_iou"]:
                best = entry
    return {
        "inferred_scale": best["scale"],
        "inferred_order": best["order"],
        "mean_iou": best["mean_iou"],
        "hypotheses": hypotheses,
    }


def run_probe(client, submission: str | Path, converter) -> dict:
    """Gọi model trên tập probe, suy ra quy ước, kiểm tra converter, ghi convention_probe.json."""
    submission = Path(submission)
    golds = sorted(gold_by_split(submission, "probe"), key=lambda g: g["image_id"])
    samples = []
    for g in golds:
        path = abs_image_path(submission, g)
        w, h = image_size(path)
        evidence = g.get("evidence_hint") or EVIDENCE_HINTS.get(g["category"], EVIDENCE_HINTS["other"])
        res = client.chat(PROBE_SYSTEM_PROMPT, PROBE_USER_PROMPT.format(evidence=evidence),
                          image_path=path, stage="probe", image_id=g["image_id"])
        w, h = res.get("processed_image_wh") or (w, h)
        samples.append({"image_id": g["image_id"], "category": g["category"], "trace_id": res["trace_id"],
                        "raw_response": res["text"], "raw_box": extract_raw_box(res["text"]),
                        "gold_box_norm1000": g["gold_box_norm1000"], "img_w": w, "img_h": h})
    try:
        conv = infer_convention(samples)
    except NotImplementedError:
        print("  (infer_convention chưa làm — mới ghi raw_box; đối chiếu tay với gold rồi hoàn thiện TODO)")
        conv = {"inferred_scale": None, "inferred_order": None, "mean_iou": None, "hypotheses": []}
    images = []
    for s in samples:
        try:
            converted = converter.to_standard_box(s["raw_box"], s["img_w"], s["img_h"]) if s["raw_box"] else None
        except (NotImplementedError, TypeError, ValueError) as e:
            print(f"  (converter lỗi trên {s['image_id']}: {e!r})")
            converted = None
        images.append({
            "image_id": s["image_id"], "category": s["category"], "trace_id": s["trace_id"],
            "img_w": s["img_w"], "img_h": s["img_h"],
            "raw_box": s["raw_box"], "converted_box_norm1000": converted,
            "gold_box_norm1000": s["gold_box_norm1000"],
            "iou_with_gold": round(iou(converted, s["gold_box_norm1000"]), 4) if converted else 0.0,
        })
    result = {"model": client.model, **conv, "images": images}
    (submission / "convention_probe.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result

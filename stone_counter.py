import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import FastSAM

MODEL_NAME = "FastSAM-x.pt"

FASTSAM_CONF = 0.30
FASTSAM_IOU = 0.7

COARSE_MIN_AREA_RATIO = 0.005
COARSE_MAX_AREA_RATIO = 0.30
COARSE_MIN_BBOX_FILL = 0.3
COARSE_MAX_MEAN_BRIGHTNESS = 180
COARSE_MAX_MEAN_SATURATION = 120

PROTO_MIN_CONF = 0.40
PROTO_AREA_MIN = 0.35
PROTO_AREA_MAX = 2.5
PROTO_BRIGHTNESS_DELTA = 50
PROTO_SATURATION_DELTA = 20
PROTO_STD_DELTA = 20

DEDUP_IOU = 0.4

PALETTE = [
    (255, 87, 51), (51, 161, 255), (46, 204, 113),
    (241, 196, 15), (155, 89, 182), (231, 76, 60),
    (26, 188, 156), (230, 126, 34), (52, 152, 219),
    (236, 64, 122),
]

_model: FastSAM | None = None


def load_model() -> FastSAM:
    global _model
    if _model is None:
        _model = FastSAM(MODEL_NAME)
    return _model


@dataclass
class Candidate:
    mask: np.ndarray
    conf: float
    area: int
    mean_L: float
    mean_S: float
    std_L: float


def count_stones(image_bytes: bytes) -> tuple[int, bytes]:
    model = load_model()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    W, H = image.size

    results = model(
        np.array(image),
        device="cpu",
        retina_masks=True,
        imgsz=1024,
        conf=FASTSAM_CONF,
        iou=FASTSAM_IOU,
        verbose=False,
    )

    if not results or results[0].masks is None:
        return 0, _encode_png(image)

    masks = results[0].masks.data.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()
    gray = np.array(image.convert("L"))
    saturation = np.array(image.convert("HSV"))[:, :, 1]
    img_area = W * H

    candidates = _coarse_filter(masks, confs, gray, saturation, img_area)
    if not candidates:
        return 0, _encode_png(image)

    proto = max(candidates, key=lambda c: c.conf)
    if proto.conf < PROTO_MIN_CONF:
        return 0, _encode_png(image)

    accepted: list[np.ndarray] = [proto.mask]
    for c in candidates:
        if c is proto:
            continue
        if not (proto.area * PROTO_AREA_MIN <= c.area <= proto.area * PROTO_AREA_MAX):
            continue
        if abs(c.mean_L - proto.mean_L) > PROTO_BRIGHTNESS_DELTA:
            continue
        if abs(c.mean_S - proto.mean_S) > PROTO_SATURATION_DELTA:
            continue
        if abs(c.std_L - proto.std_L) > PROTO_STD_DELTA:
            continue
        accepted.append(c.mask)

    accepted = _dedupe(accepted, iou_threshold=DEDUP_IOU)
    annotated = _draw(image, accepted)
    return len(accepted), _encode_png(annotated)


def _coarse_filter(
    masks: np.ndarray,
    confs: np.ndarray,
    gray: np.ndarray,
    saturation: np.ndarray,
    img_area: int,
) -> list[Candidate]:
    out: list[Candidate] = []
    for m, conf in zip(masks, confs):
        mb = m.astype(bool)
        area = int(mb.sum())
        if area == 0:
            continue
        if area < img_area * COARSE_MIN_AREA_RATIO or area > img_area * COARSE_MAX_AREA_RATIO:
            continue
        ys, xs = np.where(mb)
        bbox_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        if bbox_area == 0 or area / bbox_area < COARSE_MIN_BBOX_FILL:
            continue
        mean_L = float(gray[mb].mean())
        if mean_L > COARSE_MAX_MEAN_BRIGHTNESS:
            continue
        mean_S = float(saturation[mb].mean())
        if mean_S > COARSE_MAX_MEAN_SATURATION:
            continue
        std_L = float(gray[mb].std())
        out.append(Candidate(mask=mb, conf=float(conf), area=area, mean_L=mean_L, mean_S=mean_S, std_L=std_L))
    return out


def _dedupe(masks: list[np.ndarray], iou_threshold: float = DEDUP_IOU) -> list[np.ndarray]:
    survivors: list[np.ndarray] = []
    for m in sorted(masks, key=lambda x: -int(x.sum())):
        keep = True
        for s in survivors:
            inter = np.logical_and(m, s).sum()
            union = np.logical_or(m, s).sum()
            if union and inter / union > iou_threshold:
                keep = False
                break
        if keep:
            survivors.append(m)
    return survivors


def _draw(image: Image.Image, masks: list[np.ndarray]) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for idx, m in enumerate(masks):
        color = PALETTE[idx % len(PALETTE)]
        rgba = (*color, 110)
        mask_img = Image.fromarray((m * 255).astype(np.uint8), mode="L")
        color_layer = Image.new("RGBA", base.size, rgba)
        overlay = Image.composite(color_layer, overlay, mask_img)
        draw = ImageDraw.Draw(overlay)

        ys, xs = np.where(m)
        cx, cy = int(xs.mean()), int(ys.mean())
        label = str(idx + 1)
        _draw_label(draw, (cx, cy), label, color)

    return Image.alpha_composite(base, overlay).convert("RGB")


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: tuple[int, int, int]) -> None:
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except OSError:
        font = ImageFont.load_default()
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font, anchor="mm")
    pad = 4
    draw.rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        fill=(255, 255, 255, 230),
        outline=(*color, 255),
        width=2,
    )
    draw.text((x, y), text, fill=(0, 0, 0, 255), font=font, anchor="mm")


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()

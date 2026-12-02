"""NBA-style synthetic jersey number and hard-negative torso crop generator.

Generates realistic `_torso`-proportioned RGB crops simulating:
- Light solid uniforms (LAL gold/white, DEN white/sky, etc.)
- Dark hollow double-outline uniforms (MIN navy/black with neon-green/white outline)
- Perspective warp, cloth wrinkles, illumination shading, limb occlusion,
  directional motion blur, low-res downsample-upsample, and JPEG artifacts.
- Hard negatives (label=""): pure English team wordmarks, referee vertical
  stripes, blank jersey backs/sides, and severely blurred/unreadable crops.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEAM_WORDMARKS = (
    "LAKERS",
    "WOLVES",
    "MINNESOTA",
    "DENVER",
    "THUNDER",
    "NUGGETS",
    "CELTICS",
    "WARRIORS",
    "BUCKS",
    "SUNS",
    "SPURS",
    "HEAT",
    "BULLS",
    "CITY",
    "TOWN",
    "PHX",
    "OKC",
    "MIN",
    "LAL",
    "DEN",
)

COMMON_BASKETBALL_NUMBERS = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
    "17",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "27",
    "28",
    "30",
    "32",
    "33",
    "34",
    "35",
    "44",
    "55",
    "77",
    "88",
    "99",
]


def discover_fonts(font_dirs: list[Path] | None = None) -> list[Path]:
    candidates: list[Path] = []
    search_dirs = list(font_dirs or []) + [
        Path("/root/autodl-tmp/parseq_work/fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/System/Library/Fonts/Supplemental"),
    ]
    for d in search_dirs:
        if d.is_dir():
            for ext in ("*.ttf", "*.otf"):
                for p in sorted(d.glob(ext)):
                    if p.stat().st_size > 10_000:
                        candidates.append(p)
    return candidates


def _jitter_color(
    rng: np.random.Generator, rgb: tuple[int, int, int], spread: int = 16
) -> tuple[int, int, int]:
    arr = np.array(rgb, dtype=np.int32) + rng.integers(-spread, spread + 1, size=3)
    return tuple(int(v) for v in np.clip(arr, 0, 255))


def _load_font(
    fonts: list[Path], size: int, rng: np.random.Generator
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if fonts:
        fpath = fonts[int(rng.integers(0, len(fonts)))]
        try:
            return ImageFont.truetype(str(fpath), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _apply_cloth_wrinkles(img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    freq_x = float(rng.uniform(0.05, 0.14))
    freq_y = float(rng.uniform(0.04, 0.12))
    phase1 = float(rng.uniform(0, 2 * math.pi))
    phase2 = float(rng.uniform(0, 2 * math.pi))
    amp = float(rng.uniform(0.8, 2.4)) * strength
    dx = amp * np.sin(yy * freq_y + xx * 0.03 + phase1)
    dy = amp * 0.7 * np.cos(xx * freq_x + yy * 0.02 + phase2)
    warped = cv2.remap(
        img,
        (xx + dx).astype(np.float32),
        (yy + dy).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # Shading wave simulating jersey fold shadows
    shade = 1.0 + 0.18 * strength * np.sin(xx * freq_x * 1.4 + yy * 0.05 + phase1)
    grad = np.linspace(rng.uniform(0.82, 1.05), rng.uniform(0.82, 1.05), h, dtype=np.float32)[
        :, None, None
    ]
    out = np.clip(warped.astype(np.float32) * shade[:, :, None] * grad, 0, 255).astype(np.uint8)
    return out


def _apply_perspective(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    dx = w * float(rng.uniform(0.03, 0.14))
    dy = h * float(rng.uniform(0.02, 0.10))
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32(
        [
            [rng.uniform(-dx * 0.3, dx), rng.uniform(-dy * 0.3, dy)],
            [w - 1 - rng.uniform(-dx * 0.3, dx), rng.uniform(-dy * 0.3, dy)],
            [w - 1 - rng.uniform(-dx * 0.3, dx), h - 1 - rng.uniform(-dy * 0.3, dy)],
            [rng.uniform(-dx * 0.3, dx), h - 1 - rng.uniform(-dy * 0.3, dy)],
        ]
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def _apply_motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = int(rng.choice([3, 5, 7]))
    angle = float(rng.uniform(0, 180))
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def _apply_camera_degradation(
    img: np.ndarray, rng: np.random.Generator, *, severe: bool = False
) -> np.ndarray:
    h, w = img.shape[:2]
    out = img
    if severe or rng.random() < 0.55:
        out = _apply_motion_blur(out, rng)
    if severe or rng.random() < 0.65:
        scale = float(rng.uniform(0.22, 0.40) if severe else rng.uniform(0.35, 0.72))
        dw = max(10, int(round(w * scale)))
        dh = max(12, int(round(h * scale)))
        small = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if severe:
        k = int(rng.choice([7, 9, 11]))
        out = cv2.GaussianBlur(out, (k, k), sigmaX=float(rng.uniform(2.0, 4.0)))
    # Brightness/contrast jitter & sensor noise
    alpha = float(rng.uniform(0.75, 1.25))
    beta = float(rng.uniform(-22, 22))
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255)
    if rng.random() < 0.70:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), size=out.shape).astype(np.float32)
        out = np.clip(out + noise, 0, 255)
    out_u8 = out.astype(np.uint8)
    if rng.random() < 0.60:
        buf = io.BytesIO()
        Image.fromarray(out_u8).save(buf, format="JPEG", quality=int(rng.integers(38, 86)))
        buf.seek(0)
        out_u8 = np.asarray(Image.open(buf).convert("RGB"))
    return out_u8


def _sample_palette(style: str, rng: np.random.Generator) -> dict[str, tuple[int, int, int] | None]:
    if style == "dark_hollow":
        fabrics = [(15, 29, 58), (18, 22, 34), (16, 48, 32), (32, 26, 42), (24, 24, 28)]
        outers = [(120, 210, 50), (238, 242, 246), (253, 185, 39), (0, 180, 226), (225, 45, 55)]
        inners = [(240, 244, 248), (20, 35, 68), (18, 22, 30), (130, 215, 60)]
        fabric = _jitter_color(rng, fabrics[int(rng.integers(0, len(fabrics)))], 10)
        outer = _jitter_color(rng, outers[int(rng.integers(0, len(outers)))], 14)
        inner = (
            _jitter_color(rng, inners[int(rng.integers(0, len(inners)))], 10)
            if rng.random() < 0.65
            else None
        )
        fill = _jitter_color(rng, fabric, 8)
        return {"fabric": fabric, "fill": fill, "outer": outer, "inner": inner}
    if style == "dark_solid":
        fabrics = [(15, 29, 58), (20, 22, 30), (14, 48, 32), (90, 22, 35)]
        fills = [(242, 244, 248), (253, 185, 39), (120, 210, 50), (160, 215, 245)]
        fabric = _jitter_color(rng, fabrics[int(rng.integers(0, len(fabrics)))], 10)
        fill = _jitter_color(rng, fills[int(rng.integers(0, len(fills)))], 12)
        outer = (
            _jitter_color(rng, (20, 25, 40) if fill[0] > 180 else (240, 240, 240), 12)
            if rng.random() < 0.5
            else None
        )
        return {"fabric": fabric, "fill": fill, "outer": outer, "inner": None}
    # light_solid
    combos = [
        ((246, 188, 42), (85, 37, 131), (242, 242, 242)),  # LAL gold + purple
        ((240, 242, 245), (14, 34, 64), (253, 185, 39)),  # DEN/MIN white + navy
        ((242, 242, 245), (85, 37, 131), (253, 185, 39)),  # LAL white + purple
        ((238, 240, 244), (20, 24, 30), (0, 122, 193)),  # OKC/white + black/blue
        ((155, 205, 235), (15, 30, 65), (245, 245, 245)),  # sky blue + navy
    ]
    fab, fil, out = combos[int(rng.integers(0, len(combos)))]
    return {
        "fabric": _jitter_color(rng, fab, 14),
        "fill": _jitter_color(rng, fil, 12),
        "outer": _jitter_color(rng, out, 10) if rng.random() < 0.7 else None,
        "inner": None,
    }


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: Any,
    *,
    fill: tuple[int, int, int],
    outer: tuple[int, int, int] | None,
    inner: tuple[int, int, int] | None,
    outer_w: int,
    inner_w: int,
) -> None:
    if outer is not None and outer_w > 0:
        draw.text(
            pos, text, font=font, fill=outer, stroke_width=outer_w, stroke_fill=outer, anchor="mm"
        )
    if inner is not None and inner_w > 0:
        draw.text(
            pos, text, font=font, fill=inner, stroke_width=inner_w, stroke_fill=inner, anchor="mm"
        )
    draw.text(pos, text, font=font, fill=fill, anchor="mm")


def generate_positive_crop(
    number_str: str,
    *,
    style: str,
    fonts: list[Path],
    rng: np.random.Generator,
) -> np.ndarray:
    h = int(rng.integers(56, 124))
    w = int(rng.integers(40, 96))
    pal = _sample_palette(style, rng)
    fabric = pal["fabric"]
    assert fabric is not None

    # Base fabric with subtle court/collar border context
    canvas = Image.new("RGB", (w, h), fabric)
    draw = ImageDraw.Draw(canvas)
    if rng.random() < 0.45:
        court_col = _jitter_color(rng, (185, 142, 95), 25)
        side_w = int(rng.uniform(0.06, 0.16) * w)
        if rng.random() < 0.5:
            draw.rectangle([0, 0, side_w, h], fill=court_col)
        else:
            draw.rectangle([w - side_w, 0, w, h], fill=court_col)
    if rng.random() < 0.40:
        # Collar trim at top
        trim_col = pal["outer"] or pal["fill"] or (240, 240, 240)
        draw.arc(
            [int(w * 0.2), -int(h * 0.18), int(w * 0.8), int(h * 0.18)],
            0,
            180,
            fill=trim_col,
            width=max(1, h // 24),
        )

    # Optional faint wordmark above chest number
    if rng.random() < 0.35:
        wm = TEAM_WORDMARKS[int(rng.integers(0, len(TEAM_WORDMARKS)))]
        wm_font = _load_font(fonts, max(8, int(h * rng.uniform(0.11, 0.16))), rng)
        wm_col = pal["outer"] if style == "dark_hollow" else pal["fill"]
        draw.text(
            (w * 0.5, h * rng.uniform(0.18, 0.26)), wm, font=wm_font, fill=wm_col, anchor="mm"
        )

    font_size = int(h * rng.uniform(0.42, 0.62))
    font = _load_font(fonts, font_size, rng)
    cx = w * float(rng.uniform(0.42, 0.58))
    cy = h * float(rng.uniform(0.44, 0.60))
    outer_w = max(2, int(round(font_size * rng.uniform(0.07, 0.13))))
    inner_w = max(1, outer_w // 2)
    _draw_outlined_text(
        draw,
        (cx, cy),
        number_str,
        font,
        fill=pal["fill"] or fabric,
        outer=pal["outer"],
        inner=pal["inner"],
        outer_w=outer_w,
        inner_w=inner_w,
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    # Optional mild partial limb occlusion at corner/bottom
    if rng.random() < 0.25:
        occ = arr.copy()
        skin = _jitter_color(rng, (165, 115, 85), 30)
        ox = int(rng.uniform(0.68, 0.88) * w) if rng.random() < 0.5 else 0
        ow = int(rng.uniform(0.15, 0.28) * w)
        oy = int(rng.uniform(0.55, 0.82) * h)
        cv2.rectangle(occ, (ox, oy), (min(w, ox + ow), h), skin, -1)
        arr = cv2.addWeighted(occ, 0.85, arr, 0.15, 0)

    arr = _apply_cloth_wrinkles(arr, rng, strength=float(rng.uniform(0.4, 1.3)))
    if rng.random() < 0.80:
        arr = _apply_perspective(arr, rng)
    arr = _apply_camera_degradation(arr, rng, severe=False)
    return arr


def generate_hard_negative_crop(
    neg_type: str,
    *,
    fonts: list[Path],
    rng: np.random.Generator,
) -> np.ndarray:
    h = int(rng.integers(56, 124))
    w = int(rng.integers(40, 96))

    if neg_type == "neg_referee":
        base_light = int(rng.integers(145, 215))
        base_dark = int(rng.integers(20, 55))
        arr = np.full((h, w, 3), base_light, dtype=np.uint8)
        stripe_w = int(rng.integers(4, 10))
        for x0 in range(0, w, stripe_w * 2):
            arr[:, x0 : min(w, x0 + stripe_w)] = base_dark
        arr = _apply_cloth_wrinkles(arr, rng, strength=1.0)
        if rng.random() < 0.7:
            arr = _apply_perspective(arr, rng)
        return _apply_camera_degradation(arr, rng, severe=False)

    if neg_type == "neg_wordmark":
        style = str(rng.choice(["light_solid", "dark_hollow", "dark_solid"]))
        pal = _sample_palette(style, rng)
        fabric = pal["fabric"]
        assert fabric is not None
        canvas = Image.new("RGB", (w, h), fabric)
        draw = ImageDraw.Draw(canvas)
        wm = TEAM_WORDMARKS[int(rng.integers(0, len(TEAM_WORDMARKS)))]
        font = _load_font(fonts, max(10, int(h * rng.uniform(0.18, 0.30))), rng)
        _draw_outlined_text(
            draw,
            (w * rng.uniform(0.45, 0.55), h * rng.uniform(0.35, 0.62)),
            wm,
            font,
            fill=pal["fill"] or fabric,
            outer=pal["outer"],
            inner=pal["inner"],
            outer_w=2,
            inner_w=1,
        )
        arr = _apply_cloth_wrinkles(np.asarray(canvas, dtype=np.uint8), rng, strength=1.0)
        if rng.random() < 0.7:
            arr = _apply_perspective(arr, rng)
        return _apply_camera_degradation(arr, rng, severe=False)

    if neg_type == "neg_blank":
        pal = _sample_palette(str(rng.choice(["light_solid", "dark_solid"])), rng)
        fabric = pal["fabric"]
        assert fabric is not None
        arr = np.full((h, w, 3), fabric, dtype=np.uint8)
        if rng.random() < 0.4:
            # Side court patch
            court_col = _jitter_color(rng, (185, 142, 95), 25)
            arr[:, : int(w * rng.uniform(0.1, 0.3))] = court_col
        arr = _apply_cloth_wrinkles(arr, rng, strength=1.2)
        return _apply_camera_degradation(arr, rng, severe=False)

    # neg_blur: severely blurred/unreadable number or blank
    num = COMMON_BASKETBALL_NUMBERS[int(rng.integers(0, len(COMMON_BASKETBALL_NUMBERS)))]
    base = generate_positive_crop(
        num,
        style=str(rng.choice(["light_solid", "dark_hollow", "dark_solid"])),
        fonts=fonts,
        rng=rng,
    )
    return _apply_camera_degradation(base, rng, severe=True)


def sample_number_label(rng: np.random.Generator) -> str:
    if rng.random() < 0.55:
        return COMMON_BASKETBALL_NUMBERS[int(rng.integers(0, len(COMMON_BASKETBALL_NUMBERS)))]
    return str(int(rng.integers(0, 100)))

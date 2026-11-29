"""Offline preview for a straight umbrella shaft crossing an existing person cutout."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageChops, ImageOps


def _horizontal_edges(image, radius):
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    edges = np.zeros(rgb.shape[:2], dtype=np.float32)
    edges[:, radius:-radius] = np.abs(rgb[:, 2 * radius:] - rgb[:, :-2 * radius]).max(axis=2)
    return edges


def _find_axis(image, person_alpha):
    small = image.copy()
    small.thumbnail((430, 430), Image.Resampling.LANCZOS)
    width, height = small.size
    edges = _horizontal_edges(small, 1)
    alpha = np.asarray(person_alpha.resize(small.size, Image.Resampling.BILINEAR))
    rows = np.arange(0, height, 2)[:, None]
    intercepts = np.arange(width)[None, :]
    best_score, axis = 0, None
    for slope in np.linspace(-1, 1, 181):
        centers = intercepts + np.rint((rows - height / 2) * slope).astype(int)
        ix = centers.clip(0, width - 1)
        inside = centers == ix
        covered = (alpha[rows, ix] > 180) & inside
        exposed = (alpha[rows, ix] < 80) & inside
        # Reject lines with no visible shaft on both sides of a person occlusion.
        above = exposed & np.maximum.accumulate(covered[::-1], axis=0)[::-1]
        below = exposed & np.maximum.accumulate(covered, axis=0)
        for radius in range(1, max(3, round(min(width, height) * 0.017)) + 1):
            left = edges[rows, (ix - radius).clip(0, width - 1)]
            right = edges[rows, (ix + radius).clip(0, width - 1)]
            paired = np.minimum(left, right).clip(0, 120)
            scores = (paired * exposed).sum(axis=0)
            scores[((paired * above).sum(axis=0) < height * 1.4) |
                   ((paired * below).sum(axis=0) < height * 1.4)] = 0
            index = int(scores.argmax())
            if scores[index] > best_score:
                best_score = scores[index]
                axis = index, slope, radius
    if axis is None or best_score < height * 9:
        raise ValueError("未找到被人物遮挡、两端仍可见的直伞杆。")
    index, slope, radius = axis
    sx, sy = image.width / width, image.height / height
    return index * sx, slope * sx / sy, radius * sx


def _row_median(values, half_window):
    padded = np.pad(values, half_window, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half_window + 1), axis=1)


def _shaft_mask(image, person_alpha):
    width, height = image.size
    x_mid, slope, radius = _find_axis(image, person_alpha)
    rows = np.arange(height)
    center = x_mid + (rows - height / 2) * slope
    edges = _horizontal_edges(image, max(1, round(radius / 4)))
    offsets = np.arange(-max(1, round(radius / 2)), max(1, round(radius / 2)) + 1)
    sides, strengths = [], []
    for side in (-1, 1):
        predicted = center + side * radius
        samples = np.rint(predicted[:, None]).astype(int) + offsets
        samples = samples.clip(0, width - 1)
        contrast = edges[rows[:, None], samples]
        peaks = contrast.argmax(axis=1)
        window = max(1, round(radius))
        shift = _row_median(samples[rows, peaks] - predicted, window)
        weights = np.full(2 * window + 1, 1 / (2 * window + 1))
        shift = np.convolve(np.pad(shift, window, mode="edge"), weights, mode="valid")
        sides.append(predicted + shift)
        strengths.append(contrast[rows, peaks])
    inside = (center >= 0) & (center < width)
    covered = np.asarray(person_alpha)[rows, center.round().astype(int).clip(0, width - 1)] > 128
    paired = np.minimum(*strengths) > 32
    supported = _row_median(((paired | covered) & inside).astype(float), max(2, round(radius))) > 0
    transitions = np.flatnonzero(np.diff(np.r_[False, supported, False]))
    spans = transitions.reshape(-1, 2)
    # A long scene edge elsewhere in the same projection cannot extend the handle past its tip.
    spans = [(a, b) for a, b in spans if covered[a:b].any() and
             np.count_nonzero(paired[a:b] & ~covered[a:b]) >= 0.16 * height]
    if not spans:
        raise ValueError("伞杆的连续边缘不足，无法确定握点和端点。")
    start, stop = max(spans, key=lambda span: span[1] - span[0])
    # Inset the selected edge so antialiasing does not bring a strip of scenery along.
    x = np.arange(width)[None, :]
    inset = max(0.5, radius * 0.13)
    left, right = (side[start:stop, None] for side in sides)
    coverage = np.minimum(x - left - inset, right - inset - x).clip(0, 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[start:stop] = np.rint(coverage * 255).astype(np.uint8)
    return Image.fromarray(mask)


def render_shaft_preview(original, protected):
    if original.size != protected.size:
        raise ValueError("人物抠图与原图尺寸不一致。")
    guide = original.copy()
    guide.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
    if min(guide.size) < 12:
        raise ValueError("图片过小，无法辨认伞杆。")
    guide_alpha = protected.getchannel("A").resize(guide.size, Image.Resampling.BILINEAR)
    mask = _shaft_mask(guide, guide_alpha)
    if mask.size != original.size:
        mask = mask.resize(original.size, Image.Resampling.BILINEAR)
    # Preserve source RGB, including on antialiased edges.
    shaft = original.convert("RGBA")
    shaft.putalpha(ImageChops.darker(shaft.getchannel("A"), mask))
    return Image.alpha_composite(shaft, protected.convert("RGBA"))


def shaft_preview_png(source_bytes, protected_png):
    with Image.open(BytesIO(source_bytes)) as source, Image.open(BytesIO(protected_png)) as person:
        preview = render_shaft_preview(ImageOps.exif_transpose(source).convert("RGBA"), person.convert("RGBA"))
    out = BytesIO()
    preview.info.clear()
    preview.save(out, format="PNG")
    return out.getvalue()


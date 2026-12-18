"""
Title: Synthetic CV Safety Dataset
Author: Victor Ibhafidon

Procedural generation of synthetic scene images for the mobility safety
scene classifier baseline.

The dataset is synthetic. No real camera images are used. Scenes are drawn
with numpy and OpenCV: a wall and floor background, a path corridor in
perspective, distractor shapes outside the corridor in every class, and,
depending on the class, a person, a crate-like obstacle, or a hazard
(flame blob or warning triangle) inside the corridor, or an empty corridor.

Colours are randomised within wide, overlapping ranges across classes, and
distractors reuse colours and shapes from the foreground classes outside
the corridor, so the label depends on shape and position rather than on a
single pixel colour.

Images are 128x128, three channel, uint8, in OpenCV BGR channel order.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

IMAGE_SIZE = 128
DEFAULT_SEED = 42
DEFAULT_IMAGES_PER_CLASS = 400

CLASSES: Tuple[str, ...] = (
    "clear_path",
    "person_in_path",
    "obstacle_in_path",
    "hazard_object",
)

# Wide, overlapping BGR palettes. Person clothing, crates and distractors
# deliberately share hues with the hazard class so colour alone is not
# a reliable cue.
_CLOTHING_COLOURS = np.array(
    [
        [40, 60, 180],
        [180, 90, 40],
        [60, 160, 60],
        [30, 140, 220],
        [160, 60, 160],
        [90, 90, 90],
        [40, 200, 200],
        [200, 180, 60],
        [70, 70, 200],
        [120, 120, 40],
    ],
    dtype=np.float64,
)
_SKIN_COLOURS = np.array(
    [
        [140, 180, 220],
        [110, 150, 200],
        [80, 120, 170],
        [60, 90, 140],
        [45, 70, 110],
        [160, 200, 235],
    ],
    dtype=np.float64,
)
_CRATE_COLOURS = np.array(
    [
        [60, 110, 160],
        [90, 130, 170],
        [120, 120, 120],
        [80, 140, 90],
        [150, 110, 70],
        [70, 90, 190],
        [100, 160, 200],
        [60, 170, 170],
    ],
    dtype=np.float64,
)
_FLAME_COLOURS = np.array(
    [
        [20, 90, 240],
        [30, 140, 250],
        [40, 190, 250],
        [60, 220, 255],
        [30, 60, 220],
    ],
    dtype=np.float64,
)


def _jitter_colour(
    rng: np.random.Generator, base: np.ndarray, amount: int = 28
) -> Tuple[int, int, int]:
    """Return a jittered BGR colour tuple from a base colour."""
    noisy = base.astype(np.float64) + rng.integers(-amount, amount + 1, size=3)
    clipped = np.clip(noisy, 0, 255).astype(int)
    return (int(clipped[0]), int(clipped[1]), int(clipped[2]))


def _pick_colour(
    rng: np.random.Generator, palette: np.ndarray, amount: int = 28
) -> Tuple[int, int, int]:
    return _jitter_colour(rng, palette[rng.integers(0, len(palette))], amount)


def _darken(colour: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return tuple(int(max(0, min(255, c * factor))) for c in colour)  # type: ignore[return-value]


class _Scene:
    """Randomised scene geometry shared by the drawing helpers."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.size = IMAGE_SIZE
        self.horizon = int(rng.integers(42, 60))
        self.centre_x = float(rng.uniform(54, 74))
        self.top_half_width = float(rng.uniform(10, 17))
        self.bottom_half_width = float(rng.uniform(36, 50))

    def corridor_half_width(self, y: float) -> float:
        """Half width of the path corridor at image row y."""
        if y <= self.horizon:
            return self.top_half_width
        fraction = (y - self.horizon) / max(1.0, self.size - 1 - self.horizon)
        return self.top_half_width + fraction * (
            self.bottom_half_width - self.top_half_width
        )

    def corridor_centre(self, y: float) -> float:
        return self.centre_x


def _draw_background(
    img: np.ndarray, scene: _Scene, rng: np.random.Generator
) -> None:
    size = scene.size
    wall_base = rng.uniform(95, 185, size=3)
    floor_base = rng.uniform(55, 140, size=3)
    # Vertical gradients for wall (top) and floor (bottom).
    for y in range(size):
        if y < scene.horizon:
            factor = 0.82 + 0.30 * (y / max(1, scene.horizon))
            colour = np.clip(wall_base * factor, 0, 255)
        else:
            fraction = (y - scene.horizon) / max(1, size - scene.horizon)
            factor = 0.78 + 0.45 * fraction
            colour = np.clip(floor_base * factor, 0, 255)
        img[y, :, :] = colour.astype(np.uint8)

    # Subtle wall panels and floor tile lines.
    wall_line = tuple(int(c) for c in np.clip(wall_base * 0.82, 0, 255))
    for x in range(int(rng.integers(8, 24)), size, int(rng.integers(24, 40))):
        cv2.line(img, (x, 0), (x, scene.horizon), wall_line, 1)
    floor_line = tuple(int(c) for c in np.clip(floor_base * 0.8, 0, 255))
    y = scene.horizon + int(rng.integers(6, 14))
    step = 7
    while y < size:
        cv2.line(img, (0, y), (size - 1, y), floor_line, 1)
        y += step
        step = int(step * 1.35) + 1

    # Path corridor: a trapezoid from the horizon to the bottom edge.
    cx = scene.centre_x
    corridor = np.array(
        [
            [cx - scene.top_half_width, scene.horizon],
            [cx + scene.top_half_width, scene.horizon],
            [cx + scene.bottom_half_width, size - 1],
            [cx - scene.bottom_half_width, size - 1],
        ],
        dtype=np.int32,
    )
    corridor_colour = tuple(
        int(c) for c in np.clip(floor_base * rng.uniform(1.18, 1.42) + 12, 0, 255)
    )
    cv2.fillPoly(img, [corridor], corridor_colour)
    edge_colour = tuple(int(c) for c in np.clip(floor_base * 0.55, 0, 255))
    cv2.polylines(img, [corridor], True, edge_colour, 2)
    # Centre dashes along the corridor.
    dash_colour = tuple(int(c) for c in np.clip(floor_base * 1.55 + 25, 0, 255))
    for fraction in (0.15, 0.38, 0.62, 0.86):
        y = int(scene.horizon + fraction * (size - scene.horizon))
        half = max(2, int(scene.corridor_half_width(y) * 0.10))
        cv2.line(
            img,
            (int(cx) - half, y),
            (int(cx) + half, y),
            dash_colour,
            2,
        )


def _outside_x(
    scene: _Scene, rng: np.random.Generator, y: float, margin: int
) -> int:
    """Pick an x position outside the corridor at row y."""
    half = scene.corridor_half_width(y)
    left_hi = int(scene.centre_x - half - margin)
    right_lo = int(scene.centre_x + half + margin)
    options: List[Tuple[int, int]] = []
    if left_hi > margin:
        options.append((margin, left_hi))
    if right_lo < scene.size - margin:
        options.append((right_lo, scene.size - margin))
    if not options:
        return margin if rng.random() < 0.5 else scene.size - margin
    lo, hi = options[rng.integers(0, len(options))]
    return int(rng.integers(lo, max(lo + 1, hi)))


def _draw_crate(
    img: np.ndarray,
    centre_x: int,
    base_y: int,
    width: int,
    height: int,
    colour: Tuple[int, int, int],
) -> None:
    x0 = centre_x - width // 2
    x1 = centre_x + width // 2
    y0 = base_y - height
    y1 = base_y
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, -1)
    brace = _darken(colour, 0.62)
    cv2.rectangle(img, (x0, y0), (x1, y1), brace, 2)
    cv2.line(img, (x0, y0), (x1, y1), brace, 2)
    cv2.line(img, (x1, y0), (x0, y1), brace, 2)
    cv2.line(img, (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2), brace, 1)


def _draw_person(
    img: np.ndarray,
    centre_x: int,
    base_y: int,
    height: int,
    rng: np.random.Generator,
) -> None:
    clothing = _pick_colour(rng, _CLOTHING_COLOURS)
    trousers = _pick_colour(rng, _CLOTHING_COLOURS)
    skin = _pick_colour(rng, _SKIN_COLOURS, amount=16)
    head_r = max(5, int(height * rng.uniform(0.11, 0.14)))
    head_cy = base_y - height + head_r
    shoulder_y = head_cy + head_r + max(2, height // 18)
    hip_y = base_y - int(height * rng.uniform(0.38, 0.46))
    shoulder_half = max(6, int(height * rng.uniform(0.20, 0.26)))
    hip_half = max(5, int(shoulder_half * rng.uniform(0.72, 0.88)))
    # Legs.
    leg_colour = _darken(trousers, 0.9)
    cv2.line(
        img,
        (centre_x - hip_half // 2, hip_y),
        (centre_x - hip_half, base_y),
        leg_colour,
        max(3, height // 14),
    )
    cv2.line(
        img,
        (centre_x + hip_half // 2, hip_y),
        (centre_x + hip_half, base_y),
        leg_colour,
        max(3, height // 14),
    )
    # Torso as a trapezoid, arms as lines, head as a circle.
    torso = np.array(
        [
            [centre_x - shoulder_half, shoulder_y],
            [centre_x + shoulder_half, shoulder_y],
            [centre_x + hip_half, hip_y],
            [centre_x - hip_half, hip_y],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [torso], clothing)
    arm_colour = _darken(clothing, 0.85)
    arm_end_y = hip_y - int(height * 0.04)
    cv2.line(
        img,
        (centre_x - shoulder_half, shoulder_y + 2),
        (centre_x - shoulder_half - max(3, height // 12), arm_end_y),
        arm_colour,
        max(3, height // 16),
    )
    cv2.line(
        img,
        (centre_x + shoulder_half, shoulder_y + 2),
        (centre_x + shoulder_half + max(3, height // 12), arm_end_y),
        arm_colour,
        max(3, height // 16),
    )
    cv2.circle(img, (centre_x, head_cy), head_r, skin, -1)
    hair = _jitter_colour(rng, np.array([35.0, 35.0, 45.0]), amount=25)
    cv2.ellipse(
        img,
        (centre_x, head_cy - head_r // 3),
        (head_r, max(3, head_r * 2 // 3)),
        0,
        180,
        360,
        hair,
        -1,
    )


def _draw_flame(
    img: np.ndarray,
    centre_x: int,
    base_y: int,
    width: int,
    height: int,
    rng: np.random.Generator,
) -> None:
    # Layered ellipses and teardrop tips, widest at the base.
    layers = 5
    for i in range(layers):
        fraction = i / max(1, layers - 1)
        layer_w = int(width * (1.0 - 0.62 * fraction) * rng.uniform(0.88, 1.05))
        layer_h = int(height * rng.uniform(0.34, 0.46))
        cy = base_y - int(height * (0.18 + 0.62 * fraction))
        cx = centre_x + int(rng.integers(-3, 4))
        colour = _jitter_colour(
            rng, _FLAME_COLOURS[min(len(_FLAME_COLOURS) - 1, i)], amount=18
        )
        cv2.ellipse(img, (cx, cy), (max(4, layer_w // 2), max(4, layer_h // 2)), 0, 0, 360, colour, -1)
    tip = np.array(
        [
            [centre_x - width // 5, base_y - int(height * 0.72)],
            [centre_x + width // 5, base_y - int(height * 0.72)],
            [centre_x + int(rng.integers(-4, 5)), base_y - height],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [tip], _pick_colour(rng, _FLAME_COLOURS[2:], amount=18))
    # Dark base, like a burning object or spill edge.
    cv2.ellipse(
        img,
        (centre_x, base_y),
        (max(6, width // 2), max(3, height // 12)),
        0,
        0,
        360,
        (35, 35, 40),
        -1,
    )


def _draw_warning_triangle(
    img: np.ndarray,
    centre_x: int,
    base_y: int,
    width: int,
    height: int,
    rng: np.random.Generator,
) -> None:
    triangle = np.array(
        [
            [centre_x, base_y - height],
            [centre_x - width // 2, base_y],
            [centre_x + width // 2, base_y],
        ],
        dtype=np.int32,
    )
    fill = _jitter_colour(rng, np.array([40.0, 210.0, 245.0]), amount=20)
    border = _jitter_colour(rng, np.array([35.0, 45.0, 215.0]), amount=20)
    cv2.fillPoly(img, [triangle], fill)
    cv2.polylines(img, [triangle], True, border, max(3, width // 11))
    # Exclamation mark.
    mark = (30, 30, 30)
    top = base_y - int(height * 0.62)
    bottom = base_y - int(height * 0.30)
    cv2.line(img, (centre_x, top), (centre_x, bottom), mark, max(3, width // 13))
    cv2.circle(img, (centre_x, base_y - int(height * 0.17)), max(2, width // 16), mark, -1)


def _draw_distractors(
    img: np.ndarray, scene: _Scene, rng: np.random.Generator
) -> None:
    """Draw 1 to 4 distractor shapes outside the corridor.

    Distractors reuse foreground shapes and colours (crates, flame-coloured
    blobs, small person silhouettes, triangles, plain shapes) so that the
    classifier must use position inside the corridor, not mere presence.
    """
    count = int(rng.integers(1, 5))
    for _ in range(count):
        base_y = int(rng.integers(scene.horizon + 18, scene.size - 2))
        margin = int(rng.integers(10, 20))
        centre_x = _outside_x(scene, rng, base_y, margin)
        kind = int(rng.integers(0, 6))
        scale = rng.uniform(0.55, 1.0)
        if kind == 0:
            width = int(rng.integers(18, 34) * scale) + 8
            height = int(rng.integers(14, 30) * scale) + 8
            _draw_crate(
                img, centre_x, base_y, width, height,
                _pick_colour(rng, _CRATE_COLOURS),
            )
        elif kind == 1:
            width = int(rng.integers(16, 30) * scale) + 8
            height = int(rng.integers(22, 40) * scale) + 8
            _draw_flame(img, centre_x, base_y, width, height, rng)
        elif kind == 2:
            height = int(rng.integers(30, 52) * scale) + 8
            _draw_person(img, centre_x, base_y, height, rng)
        elif kind == 3:
            width = int(rng.integers(20, 36) * scale) + 8
            height = int(width * rng.uniform(0.8, 1.0))
            _draw_warning_triangle(img, centre_x, base_y, width, height, rng)
        elif kind == 4:
            radius = int(rng.integers(7, 17) * scale) + 4
            palette = np.vstack([_CLOTHING_COLOURS, _CRATE_COLOURS, _FLAME_COLOURS])
            cv2.circle(
                img,
                (centre_x, base_y - radius),
                radius,
                _pick_colour(rng, palette),
                -1,
            )
        else:
            width = int(rng.integers(14, 30) * scale) + 6
            height = int(rng.integers(12, 34) * scale) + 6
            palette = np.vstack([_CLOTHING_COLOURS, _CRATE_COLOURS, _FLAME_COLOURS])
            colour = _pick_colour(rng, palette)
            cv2.rectangle(
                img,
                (centre_x - width // 2, base_y - height),
                (centre_x + width // 2, base_y),
                colour,
                -1,
            )


def _draw_foreground(
    img: np.ndarray, scene: _Scene, label: str, rng: np.random.Generator
) -> None:
    if label == "clear_path":
        return
    # Object depth: base row lower in the image means nearer and larger.
    base_y = int(rng.integers(scene.horizon + 34, scene.size - 3))
    depth = (base_y - scene.horizon) / max(1, scene.size - scene.horizon)
    half = scene.corridor_half_width(base_y)
    max_offset = max(0.0, half * 0.42)
    centre_x = int(scene.centre_x + rng.uniform(-max_offset, max_offset))

    if label == "person_in_path":
        height = int(34 + 42 * depth * rng.uniform(0.85, 1.12))
        height = min(height, base_y - 4)
        _draw_person(img, centre_x, base_y, height, rng)
    elif label == "obstacle_in_path":
        width = int((30 + 34 * depth) * rng.uniform(0.85, 1.15))
        height = int(width * rng.uniform(0.62, 0.95))
        height = min(height, base_y - scene.horizon + 14)
        _draw_crate(
            img, centre_x, base_y, width, height,
            _pick_colour(rng, _CRATE_COLOURS),
        )
        if rng.random() < 0.35:
            # A second smaller crate stacked or beside the first.
            second_w = int(width * rng.uniform(0.45, 0.7))
            second_h = int(second_w * rng.uniform(0.6, 0.9))
            offset = int(rng.integers(-width // 4, width // 4 + 1))
            _draw_crate(
                img,
                centre_x + offset,
                base_y - height + 2,
                second_w,
                second_h,
                _pick_colour(rng, _CRATE_COLOURS),
            )
    elif label == "hazard_object":
        if rng.random() < 0.5:
            width = int((28 + 30 * depth) * rng.uniform(0.85, 1.15))
            height = int(width * rng.uniform(1.05, 1.45))
            height = min(height, base_y - 4)
            _draw_flame(img, centre_x, base_y, width, height, rng)
        else:
            width = int((34 + 34 * depth) * rng.uniform(0.85, 1.15))
            height = int(width * rng.uniform(0.85, 1.0))
            height = min(height, base_y - 4)
            _draw_warning_triangle(img, centre_x, base_y, width, height, rng)
    else:
        raise ValueError(f"Unknown label: {label!r}. Expected one of {CLASSES}.")


def generate_image(label: str, rng: np.random.Generator) -> np.ndarray:
    """Generate one synthetic 128x128 BGR scene image for a class label."""
    if label not in CLASSES:
        raise ValueError(f"Unknown label: {label!r}. Expected one of {CLASSES}.")
    scene = _Scene(rng)
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    _draw_background(img, scene, rng)
    _draw_distractors(img, scene, rng)
    _draw_foreground(img, scene, label, rng)

    # Lighting: global gain and a soft horizontal falloff.
    gain = rng.uniform(0.78, 1.18)
    gradient = np.linspace(rng.uniform(0.9, 1.0), rng.uniform(0.95, 1.08), IMAGE_SIZE)
    lit = img.astype(np.float64) * gain * gradient[None, :, None]
    # Sensor noise.
    noise_sigma = rng.uniform(2.0, 9.0)
    lit = lit + rng.normal(0.0, noise_sigma, lit.shape)
    img = np.clip(lit, 0, 255).astype(np.uint8)
    # Slight blur on some images.
    roll = rng.random()
    if roll < 0.35:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    elif roll < 0.45:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


def generate_sample(label: str, seed: int) -> np.ndarray:
    """Generate one synthetic sample for a label from an explicit seed."""
    return generate_image(label, np.random.default_rng(seed))


def generate_dataset(
    images_per_class: int = DEFAULT_IMAGES_PER_CLASS,
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate the full synthetic dataset.

    Returns X of shape (n, 128, 128, 3) uint8 and y of shape (n,) with
    string labels, shuffled deterministically under the given seed.
    """
    if images_per_class < 5:
        raise ValueError("images_per_class must be at least 5 for a 60/20/20 split.")
    rng = np.random.default_rng(seed)
    images: List[np.ndarray] = []
    labels: List[str] = []
    for label in CLASSES:
        for _ in range(images_per_class):
            images.append(generate_image(label, rng))
            labels.append(label)
    x = np.stack(images)
    y = np.array(labels)
    order = rng.permutation(len(y))
    return x[order], y[order]


def stratified_split(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = DEFAULT_SEED,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Stratified train, validation and test split.

    The test fraction is the remainder (0.2 with the defaults). The split
    is deterministic under the given seed and preserves class proportions.
    """
    if not 0.0 < train_fraction < 1.0 or not 0.0 < validation_fraction < 1.0:
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("Train and validation fractions must sum to less than 1.")
    rng = np.random.default_rng(seed)
    parts: Dict[str, List[int]] = {"train": [], "validation": [], "test": []}
    for label in CLASSES:
        indices = np.flatnonzero(y == label)
        if len(indices) == 0:
            raise ValueError(f"No samples found for class {label!r}.")
        shuffled = indices[rng.permutation(len(indices))]
        n_train = int(round(len(indices) * train_fraction))
        n_validation = int(round(len(indices) * validation_fraction))
        parts["train"].extend(shuffled[:n_train].tolist())
        parts["validation"].extend(shuffled[n_train:n_train + n_validation].tolist())
        parts["test"].extend(shuffled[n_train + n_validation:].tolist())
    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, index_list in parts.items():
        idx = np.array(index_list, dtype=int)
        idx = idx[rng.permutation(len(idx))]
        result[name] = (x[idx], y[idx])
    return result


def class_counts(y: Sequence[str]) -> Dict[str, int]:
    """Count samples per class, in CLASSES order."""
    labels = list(y)
    return {label: int(labels.count(label)) for label in CLASSES}

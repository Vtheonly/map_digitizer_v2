"""Utility helpers — synthetic test data, IO, and progress reporting."""
from __future__ import annotations

import logging
import os
from typing import List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def generate_mock_maps(out_dir: str = "inputs", n_images: int = 3, w: int = 800, h: int = 800):
    """Generate synthetic test maps (anchor + N auxiliary) with random shapes.

    Useful for smoke-testing the pipeline without real input images.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Generate a base map with several disjoint coloured regions
    base = np.ones((h, w, 3), dtype=np.uint8) * 245

    # Draw 6-10 random ellipses with distinct colours (proxy for wilayas)
    rng = np.random.default_rng(42)
    region_colors = [
        (142, 68, 173), (39, 174, 96), (230, 126, 34), (231, 76, 60),
        (52, 152, 219), (241, 196, 15), (155, 89, 182), (26, 188, 156),
        (231, 76, 60), (149, 165, 166),
    ]
    centers = []
    for i in range(min(8, len(region_colors))):
        cx, cy = int(rng.integers(100, w - 100)), int(rng.integers(100, h - 100))
        a, b = int(rng.integers(60, 130)), int(rng.integers(60, 130))
        ang = int(rng.integers(0, 180))
        cv2.ellipse(base, (cx, cy), (a, b), ang, 0, 360, region_colors[i], -1)
        centers.append((cx, cy))

    cv2.imwrite(os.path.join(out_dir, "map_00_anchor.png"), base)

    # Generate auxiliary maps: rotate + colour-shift + slight noise
    for i in range(1, n_images):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-6, 6), rng.uniform(0.95, 1.05))
        warped = cv2.warpAffine(base, M, (w, h), borderValue=(245, 245, 245))
        # Random HSV jitter
        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(int) + int(rng.integers(-15, 15))) % 180
        hsv[..., 1] = np.clip(hsv[..., 1].astype(int) + int(rng.integers(-30, 30)), 0, 255).astype(np.uint8)
        hsv[..., 2] = np.clip(hsv[..., 2].astype(int) + int(rng.integers(-30, 30)), 0, 255).astype(np.uint8)
        warped = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        # Add light noise
        noise = rng.normal(0, 6, warped.shape).astype(np.int16)
        warped = np.clip(warped.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"map_{i:02d}_aux.png"), warped)

    logger.info("Generated %d synthetic maps in %s", n_images, out_dir)


def list_input_images(input_dir: str) -> List[str]:
    """Return sorted list of image filenames in ``input_dir``."""
    if not os.path.isdir(input_dir):
        return []
    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
    return sorted(f for f in os.listdir(input_dir) if f.lower().endswith(exts))


def read_image(path: str) -> np.ndarray:
    """Read an image, ensuring 3-channel BGR."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


class ProgressTracker:
    """Simple stdout progress tracker."""

    def __init__(self, total: int, name: str = ""):
        self.total = total
        self.name = name
        self.current = 0

    def step(self, msg: str = "") -> None:
        self.current += 1
        pct = 100.0 * self.current / max(1, self.total)
        line = f"[{self.name} {self.current}/{self.total} {pct:.0f}%]"
        if msg:
            line += f" {msg}"
        logger.info(line)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

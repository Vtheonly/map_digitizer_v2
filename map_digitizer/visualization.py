"""Visualization helpers — QA diagnostics for every pipeline stage.

Each function writes a single image to ``output_path``:
* ``plot_alignment_results``   — side-by-side reference vs aligned
* ``plot_segmentation_overlay``— region boundaries drawn on the anchor
* ``plot_consensus_heatmap``   — fused-boundary probability heatmap
* ``plot_label_map``           — colour-coded label raster
* ``plot_topology_check``      — overlap/gap diagnostic from verify_coverage
"""
from __future__ import annotations

import logging
from typing import Dict, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# A 16-colour categorical palette (Okabe-Ito + extras) for label visualisation.
LABEL_COLORS = np.array([
    [230, 159,   0], [ 86, 180, 233], [  0, 158, 115], [240, 228,  66],
    [  0, 114, 178], [213,  94,   0], [204, 121, 167], [255, 255, 255],
    [166, 206, 227], [ 31, 120, 180], [178, 223, 138], [ 51, 160,  44],
    [251, 154, 153], [227,  26,  28], [253, 191, 111], [255, 127,   0],
], dtype=np.uint8)


def plot_alignment_results(reference: np.ndarray, warped: np.ndarray, output_path: str):
    """Side-by-side reference and aligned image with diff heatmap below."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 6),
                             gridspec_kw={"width_ratios": [1, 1, 1]})
    axes[0].imshow(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Anchor (reference)")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Aligned (warped)")
    axes[1].axis("off")

    # Difference heatmap
    diff = cv2.absdiff(reference, warped)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    axes[2].imshow(diff_gray, cmap="hot", vmin=0, vmax=80)
    axes[2].set_title("Alignment difference")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Alignment diagnostic saved -> %s", output_path)


def plot_segmentation_overlay(img: np.ndarray, label_map: np.ndarray, output_path: str):
    """Overlay region boundaries on the source image."""
    h, w = label_map.shape[:2]
    overlay = img.copy()
    for lbl in np.unique(label_map):
        if lbl <= 0:
            continue
        mask = (label_map == lbl).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
    cv2.imwrite(output_path, overlay)
    logger.info("Segmentation overlay saved -> %s", output_path)


def plot_consensus_heatmap(prob_map: np.ndarray, output_path: str):
    """Visualize a per-pixel consensus probability (or edge strength) heatmap."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(prob_map, cmap="viridis")
    ax.set_title("Consensus probability / edge strength")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Consensus heatmap saved -> %s", output_path)


def plot_label_map(label_map: np.ndarray, output_path: str, legend: bool = True):
    """Render the integer label map as a colour-coded PNG."""
    h, w = label_map.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    labels = [int(l) for l in np.unique(label_map) if l > 0]
    for i, lbl in enumerate(labels):
        color = LABEL_COLORS[i % len(LABEL_COLORS)]
        out[label_map == lbl] = color
    cv2.imwrite(output_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

    if legend:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, max(4, len(labels) * 0.25)))
        for i, lbl in enumerate(labels):
            color = tuple(int(c) for c in LABEL_COLORS[i % len(LABEL_COLORS)] / 255.0)
            ax.add_patch(plt.Rectangle((0, i), 1, 1, color=color))
            ax.text(1.1, i + 0.5, f"Region {lbl}", va="center", fontsize=9)
        ax.set_xlim(0, 6)
        ax.set_ylim(len(labels), 0)
        ax.axis("off")
        ax.set_title("Region legend")
        plt.savefig(output_path.replace(".png", "_legend.png"), dpi=150, bbox_inches="tight")
        plt.close()
    logger.info("Label map saved -> %s", output_path)


def plot_topology_check(regions: Dict[int, list], width: int, height: int, output_path: str):
    """Render each region's polygon outlines in a distinct colour."""
    from shapely.geometry import Polygon, MultiPolygon
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    for idx, (label, plist) in enumerate(regions.items()):
        color = LABEL_COLORS[idx % len(LABEL_COLORS)].tolist()
        for geom in plist:
            polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
            for poly in polys:
                pts = np.array(poly.exterior.coords, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(canvas, [pts], color)
                cv2.polylines(canvas, [pts], True, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.imwrite(output_path, canvas)
    logger.info("Topology check image saved -> %s", output_path)


def plot_pipeline_summary(images: List[np.ndarray], titles: List[str], output_path: str):
    """Stack arbitrary QA images into a single summary figure."""
    import matplotlib.pyplot as plt
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, im, t in zip(axes, images, titles):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()

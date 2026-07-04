"""Boundary refinement — sharpen the fused label map's edges.

Backends
--------
* ``none``          — skip refinement
* ``morphological`` — OpenCV morphological open/close + small-region removal.
                      Fast, no extra deps.
* ``segrefiner``    — Iterative discrete-diffusion mask refinement
                      (Wang et al., NeurIPS 2023). Model-agnostic. Requires
                      the SegRefiner repo + checkpoint.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from .config import Config

logger = logging.getLogger(__name__)


class MorphologicalRefiner:
    """Open/close + remove tiny components + smooth boundaries."""

    name = "morphological"

    def __init__(self, kernel_size: int = Config.MORPHOLOGICAL_KERNEL_SIZE,
                 iterations: int = Config.MORPHOLOGICAL_ITERATIONS,
                 min_area: float = Config.MIN_REGION_AREA_PX):
        self.kernel = np.ones((kernel_size, kernel_size), np.uint8)
        self.iterations = iterations
        self.min_area = min_area

    def refine(self, label_map: np.ndarray, anchor_image: np.ndarray | None = None) -> np.ndarray:
        # Apply morphology per-label, then RE-PARTITION by argmax so the result
        # remains a true partition (no overlaps between adjacent labels).
        refined = np.zeros_like(label_map, dtype=np.int32)
        label_masks = []
        labels = []
        for lbl in np.unique(label_map):
            if lbl <= 0:
                continue
            mask = (label_map == lbl).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=self.iterations)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=self.iterations)
            # Remove small blobs
            n_cc, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n_cc):
                if stats[i, cv2.CC_STAT_AREA] < self.min_area:
                    mask[comp == i] = 0
            label_masks.append((mask > 0).astype(np.uint8))
            labels.append(int(lbl))

        if not label_masks:
            return refined

        # Re-partition: each pixel goes to the label whose mask covers it.
        # If multiple masks overlap (can happen after close), assign by priority
        # = mask index (deterministic). Background = 0.
        stack = np.stack(label_masks, axis=0)  # (N, H, W)
        # Use priority: the FIRST label (by label value) wins ties
        order = np.argsort(labels)
        stack = stack[order]
        labels_sorted = [labels[i] for i in order]
        # Take argmax from the back so that earlier (higher-priority) labels win
        idx = np.argmax(np.cumsum(stack[::-1] > 0, axis=0) > 0, axis=0)
        presence = stack.max(axis=0)
        idx_arr = np.where(presence > 0, np.array(labels_sorted)[idx], 0)
        logger.info("Morphological refinement done (%d labels).", len(labels))
        return idx_arr.astype(np.int32)


class SegRefinerBackend:
    """Wrap SegRefiner over each label's binary mask."""

    name = "segrefiner"

    def __init__(self, model_path: str | None = None,
                 device: str | None = None,
                 num_iter: int = Config.REFINER_NUM_ITER):
        self.device = device or Config.resolve_device()
        self.num_iter = num_iter
        from .models import load_segrefiner
        self.refiner = load_segrefiner(model_path, self.device)
        logger.info("SegRefiner loaded on device=%s", self.device)

    def refine(self, label_map: np.ndarray, anchor_image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(anchor_image, cv2.COLOR_BGR2RGB)
        refined = np.zeros_like(label_map, dtype=np.int32)
        for lbl in np.unique(label_map):
            if lbl <= 0:
                continue
            coarse = (label_map == lbl).astype(np.uint8)
            try:
                refined_mask = self.refiner.refine(
                    image=rgb, coarse_mask=coarse, num_iter=self.num_iter,
                )
                refined[refined_mask > 0] = lbl
            except Exception as e:
                logger.warning("SegRefiner failed for label %s: %s. Keeping coarse.", lbl, e)
                refined[coarse > 0] = lbl
        logger.info("SegRefiner refinement done.")
        return refined


class NoOpRefiner:
    name = "none"

    def refine(self, label_map: np.ndarray, anchor_image: np.ndarray | None = None) -> np.ndarray:
        return label_map.astype(np.int32)


def build_refiner(backend: str | None = None, **kwargs):
    import inspect
    backend = backend or Config.REFINEMENT_BACKEND

    def _filter(cls):
        sig = inspect.signature(cls.__init__)
        accepted = {p for p in sig.parameters if p != "self"}
        return {k: v for k, v in kwargs.items() if k in accepted}

    if backend == "none":
        return NoOpRefiner()
    if backend == "morphological":
        return MorphologicalRefiner(**_filter(MorphologicalRefiner))
    if backend == "segrefiner":
        return SegRefinerBackend(**_filter(SegRefinerBackend))
    raise ValueError(f"Unknown refinement backend: {backend}")

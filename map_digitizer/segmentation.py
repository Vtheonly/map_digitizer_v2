"""Segmentation engines — turn raw map images into per-pixel region labels.

Backends
--------
* ``watershed`` — Multi-image Canny-edge consensus + distance-transform watershed.
                  Classical, no GPU deps. Robust default.
* ``kmeans``    — Bilateral filter + K-Means colour clustering + watershed relabel.
                  Classical, useful when map is colour-coded.
* ``sam2``      — Segment Anything 2.1 (Meta, 2024). Best promptable segmenter.
                  Requires transformers>=4.45 + torch.
* ``sam_hq``    — SAM-HQ (high-quality mask boundaries). Requires segment-anything-hq.

Each backend implements:
    segment(aligned_images: list[np.ndarray]) -> np.ndarray  # HxW int32 label map

Where labels start at 1 (background = 0, watershed borders = -1 normalised to 0).
"""
from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .config import Config

logger = logging.getLogger(__name__)


class BaseSegmenter:
    """Common interface for all segmentation backends."""

    name: str = "base"

    def __init__(self, target_regions: int = Config.TARGET_REGIONS):
        self.target_regions = target_regions

    def segment(self, aligned_images: List[np.ndarray]) -> np.ndarray:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Classical backends
# ---------------------------------------------------------------------------

class WatershedConsensusSegmenter(BaseSegmenter):
    """Canny-edge consensus + distance-transform watershed.

    Steps:
    1. For each aligned image, compute Canny edges.
    2. Average edge maps across all images -> consensus boundary probability.
    3. Threshold + dilate -> sure background.
    4. Distance transform + threshold -> sure foreground markers.
    5. cv2.watershed on the anchor image for final label assignment.
    """

    name = "watershed"

    def __init__(self, target_regions: int = Config.TARGET_REGIONS):
        super().__init__(target_regions)

    def segment(self, aligned_images: List[np.ndarray]) -> np.ndarray:
        if not aligned_images:
            raise ValueError("No images provided for segmentation.")

        logger.info(
            "Watershed consensus segmentation on %d images (target_regions=%d).",
            len(aligned_images), self.target_regions,
        )

        h, w = aligned_images[0].shape[:2]
        # Edge consensus
        edge_sum = np.zeros((h, w), dtype=np.float32)
        for img in aligned_images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, Config.CANNY_LOW, Config.CANNY_HIGH)
            edge_sum += edges.astype(np.float32) / len(aligned_images)
        fused = (edge_sum > Config.WATERSHED_THRESHOLD_VAL).astype(np.uint8) * 255

        # Background (dilated boundaries)
        kernel = np.ones((3, 3), np.uint8)
        background = cv2.dilate(fused, kernel, iterations=1)

        # Foreground via distance transform
        dist = cv2.distanceTransform(255 - fused, cv2.DIST_L2, 5)
        if dist.max() <= 0:
            logger.warning("Distance transform max is 0 — segmentation may be empty.")
            dist_norm = dist
        else:
            dist_norm = (dist / dist.max() * 255).astype(np.uint8)
        _, fg = cv2.threshold(
            dist, Config.WATERSHED_DISTANCE_FRACTION * dist.max(), 255, 0
        )
        fg = np.uint8(fg)

        # Markers
        n_cc, markers = cv2.connectedComponents(fg)
        markers = markers + 1
        markers[background == 255] = 0

        # Watershed using anchor image
        anchor = aligned_images[0].copy()
        markers = cv2.watershed(anchor, markers)
        markers[markers == -1] = 0  # boundary pixels

        # Optional: merge into N target regions via colour KMeans on region means
        markers = self._merge_to_target(markers, aligned_images[0])
        logger.info("Watershed segmentation done. Unique labels=%d.",
                    len(np.unique(markers)) - 1)
        return markers.astype(np.int32)

    def _merge_to_target(self, markers: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        """If more regions than target, merge closest by colour similarity."""
        unique = [int(u) for u in np.unique(markers) if u > 0]
        if len(unique) <= self.target_regions:
            return markers

        # Compute mean colour per region
        rgb_means = {}
        for lbl in unique:
            mask = markers == lbl
            if mask.sum() == 0:
                continue
            rgb_means[lbl] = anchor[mask].mean(axis=0)

        # Greedy agglomerative merge until target_regions reached
        labels = list(rgb_means.keys())
        while len(labels) > self.target_regions:
            best_pair, best_dist = None, float("inf")
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    d = np.linalg.norm(rgb_means[labels[i]] - rgb_means[labels[j]])
                    if d < best_dist:
                        best_dist, best_pair = d, (labels[i], labels[j])
            if best_pair is None:
                break
            keep, drop = best_pair
            markers[markers == drop] = keep
            rgb_means[keep] = (rgb_means[keep] + rgb_means[drop]) / 2
            del rgb_means[drop]
            labels.remove(drop)
        return markers


class KMeansSegmenter(BaseSegmenter):
    """Bilateral filter + KMeans colour clustering + watershed relabel."""

    name = "kmeans"

    def segment(self, aligned_images: List[np.ndarray]) -> np.ndarray:
        if not aligned_images:
            raise ValueError("No images provided.")
        anchor = aligned_images[0]
        smoothed = cv2.bilateralFilter(
            anchor, Config.BILATERAL_D,
            Config.BILATERAL_SIGMA_COLOR, Config.BILATERAL_SIGMA_SPACE,
        )
        pixels = smoothed.reshape((-1, 3)).astype(np.float32)
        kmeans = KMeans(
            n_clusters=self.target_regions, random_state=42, n_init=10
        )
        labels = kmeans.fit_predict(pixels)
        label_map = labels.reshape(anchor.shape[:2])

        # Re-merge touching clusters with same colour (rare with KMeans)
        label_map = self._enforce_connectivity(label_map)
        return label_map.astype(np.int32) + 1  # ensure positive

    def _enforce_connectivity(self, label_map: np.ndarray) -> np.ndarray:
        """Split disconnected components of the same KMeans label into unique IDs."""
        out = np.zeros_like(label_map, dtype=np.int32)
        next_id = 1
        for lbl in np.unique(label_map):
            mask = (label_map == lbl).astype(np.uint8)
            n, comp = cv2.connectedComponents(mask)
            for i in range(1, n):
                out[comp == i] = next_id
                next_id += 1
        return out


# ---------------------------------------------------------------------------
# Deep-learning backends
# ---------------------------------------------------------------------------

class SAM2Segmenter(BaseSegmenter):
    """SAM 2.1 from the official Facebook sam2 package — promptable segmentation.

    Two modes:
      * ``prompts`` provided  — one (x, y) point per region (best for 69 wilayas).
      * no prompts            — automatic grid-based point prompting.

    Uses the official ``SAM2ImagePredictor`` API:
        predictor.set_image(rgb)
        masks, scores, logits = predictor.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),
            multimask_output=False,
        )
    """

    name = "sam2"

    def __init__(
        self,
        target_regions: int = Config.TARGET_REGIONS,
        model_id: str = Config.SAM_HF_REPO,
        device: str | None = None,
        prompts: Optional[list] = None,
        checkpoint_path: str | None = None,
    ):
        super().__init__(target_regions)
        self.device = device or Config.resolve_device()
        self.model_id = model_id
        self.prompts = prompts
        self.checkpoint_path = checkpoint_path
        self._load()

    def _load(self):
        from .models import load_sam2
        # load_sam2 returns (predictor, None) — official SAM2ImagePredictor
        self.predictor, _ = load_sam2(
            self.model_id, self.device, checkpoint_path=self.checkpoint_path
        )
        logger.info(
            "SAM 2.1 loaded on device=%s (checkpoint=%s)",
            self.device, self.checkpoint_path or "HF auto",
        )

    def segment(self, aligned_images: List[np.ndarray]) -> np.ndarray:
        anchor = aligned_images[0]
        h, w = anchor.shape[:2]
        rgb = cv2.cvtColor(anchor, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)

        if self.prompts:
            return self._segment_with_prompts(h, w)
        return self._segment_automatic(h, w)

    def _segment_with_prompts(self, h, w):
        masks_all = []
        for i, prompt in enumerate(self.prompts):
            if isinstance(prompt, (tuple, list)) and len(prompt) == 2:
                point_coords = np.array([[prompt[0], prompt[1]]])
                point_labels = np.array([1])
                masks, scores, _ = self.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=False,
                )
            else:  # treat as box (x1,y1,x2,y2)
                box = np.array(prompt)
                masks, scores, _ = self.predictor.predict(
                    box=box, multimask_output=False
                )
            best = masks[0]
            if best.any():
                masks_all.append((i + 1, best))
        return self._stack_masks(masks_all, h, w)

    def _segment_automatic(self, h, w):
        """Auto-prompt via a regular grid of points across the image."""
        # Place a denser grid than target_regions so we have spares
        n_per_side = int(np.ceil(np.sqrt(self.target_regions * 4)))
        xs = np.linspace(20, w - 20, n_per_side).astype(int)
        ys = np.linspace(20, h - 20, n_per_side).astype(int)
        points_grid = [(int(x), int(y)) for y in ys for x in xs]

        masks_all = []
        for i, pt in enumerate(points_grid):
            try:
                masks, scores, _ = self.predictor.predict(
                    point_coords=np.array([list(pt)]),
                    point_labels=np.array([1]),
                    multimask_output=False,
                )
            except Exception as e:
                logger.debug("SAM 2 predict failed at %s: %s", pt, e)
                continue
            best = masks[0]
            if best.any():
                masks_all.append((i + 1, best))
        return self._stack_masks(masks_all, h, w)

    def _stack_masks(self, masks_all, h, w):
        """Convert (label, mask) pairs into a single HxW label map (no overlap)."""
        if not masks_all:
            return np.zeros((h, w), dtype=np.int32)
        # Build a (N, H, W) stack and argmax
        stack = np.zeros((len(masks_all), h, w), dtype=np.uint8)
        labels = []
        for i, (lbl, m) in enumerate(masks_all):
            stack[i] = (m > 0).astype(np.uint8)
            labels.append(lbl)
        idx = stack.argmax(axis=0) + 1  # 0 = background
        presence = stack.max(axis=0)
        label_map = np.where(presence > 0, np.array(labels)[idx - 1], 0)
        return label_map.astype(np.int32)


class SAMHQSegmenter(BaseSegmenter):
    """SAM-HQ — high-quality boundary SAM variant."""

    name = "sam_hq"

    def __init__(self, target_regions=Config.TARGET_REGIONS, device=None):
        super().__init__(target_regions)
        self.device = device or Config.resolve_device()
        from .models import load_sam_hq
        self.predictor = load_sam_hq(device=self.device)
        logger.info("SAM-HQ loaded on device=%s", self.device)

    def segment(self, aligned_images):
        import torch
        anchor = aligned_images[0]
        rgb = cv2.cvtColor(anchor, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)
        h, w = anchor.shape[:2]
        n_side = int(np.ceil(np.sqrt(self.target_regions * 4)))
        xs = np.linspace(20, w - 20, n_side).astype(int)
        ys = np.linspace(20, h - 20, n_side).astype(int)
        masks_all = []
        for i, pt in enumerate([(x, y) for y in ys for x in xs]):
            masks, scores, _ = self.predictor.predict(
                point_coords=np.array([pt]),
                point_labels=np.array([1]),
                multimask_output=False,
            )
            if masks[0].any():
                masks_all.append((i + 1, masks[0]))
        if not masks_all:
            return np.zeros((h, w), dtype=np.int32)
        stack = np.stack([m for _, m in masks_all])
        labels = np.array([l for l, _ in masks_all])
        idx = stack.argmax(axis=0)
        presence = stack.max(axis=0)
        return np.where(presence, labels[idx], 0).astype(np.int32)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_segmenter(backend: str | None = None, **kwargs) -> BaseSegmenter:
    """Instantiate a segmenter by backend name.

    Backends that don't accept a given kwarg (e.g. classical backends ignore
    ``device``) silently drop it.
    """
    import inspect
    backend = backend or Config.SEGMENTATION_BACKEND

    def _filter(cls):
        sig = inspect.signature(cls.__init__)
        accepted = {p for p in sig.parameters if p != "self"}
        return {k: v for k, v in kwargs.items() if k in accepted}

    if backend == "watershed":
        return WatershedConsensusSegmenter(**_filter(WatershedConsensusSegmenter))
    if backend == "kmeans":
        return KMeansSegmenter(**_filter(KMeansSegmenter))
    if backend == "sam2":
        return SAM2Segmenter(**_filter(SAM2Segmenter))
    if backend == "sam_hq":
        return SAMHQSegmenter(**_filter(SAMHQSegmenter))
    raise ValueError(f"Unknown segmentation backend: {backend}")

"""Multi-image fusion — combine per-image segmentations into one consensus.

Backends
--------
* ``majority_vote`` — Pixel-wise mode across aligned label maps. Trivial, robust,
                      no extra deps. Treats all images equally.
* ``staple``        — STAPLE algorithm (Warfield et al., 2004). EM-based
                      probabilistic consensus that estimates per-rater
                      sensitivity/specificity. Beats majority vote when images
                      differ in quality.
* ``first_image``   — Trivial: just use the anchor image's segmentation.

All backends implement:
    fuse(per_image_labels: list[np.ndarray]) -> np.ndarray  # HxW int32
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np
from scipy import stats

from .config import Config

logger = logging.getLogger(__name__)


class MajorityVoteFuser:
    """Pixel-wise mode across aligned label maps (fast baseline)."""

    name = "majority_vote"

    def __init__(self, ignore_value: int = 0):
        self.ignore_value = ignore_value

    def fuse(self, per_image_labels: List[np.ndarray]) -> np.ndarray:
        if not per_image_labels:
            raise ValueError("No label maps provided for fusion.")
        if len(per_image_labels) == 1:
            logger.info("Only one label map; skipping fusion.")
            return per_image_labels[0].astype(np.int32)

        stack = np.stack(per_image_labels).astype(np.int32)
        # Use scipy.stats.mode for safe handling of ties
        # (newer scipy returns ModeResult; older returns tuple)
        result = stats.mode(stack, axis=0, keepdims=False)
        if isinstance(result, tuple):
            mode = result[0]
        else:
            mode = result.mode
        logger.info("Majority-vote fusion across %d images done.", len(per_image_labels))
        return mode.astype(np.int32)


class StapleFuser:
    """STAPLE probabilistic consensus fusion.

    Runs STAPLE independently per label (binary one-vs-rest) then resolves
    overlaps by argmax of the per-label consensus probability.
    """

    name = "staple"

    def __init__(self, max_iter: int = Config.STAPLE_MAX_ITER,
                 tolerance: float = Config.STAPLE_TOLERANCE):
        self.max_iter = max_iter
        self.tolerance = tolerance

    def fuse(self, per_image_labels: List[np.ndarray]) -> np.ndarray:
        if not per_image_labels:
            raise ValueError("No label maps provided for fusion.")
        if len(per_image_labels) == 1:
            return per_image_labels[0].astype(np.int32)

        try:
            import staple
        except ImportError:
            logger.warning(
                "staple package not installed; falling back to majority vote."
            )
            return MajorityVoteFuser().fuse(per_image_labels)

        h, w = per_image_labels[0].shape
        all_labels = np.unique(np.concatenate([m.ravel() for m in per_image_labels]))
        all_labels = [int(l) for l in all_labels if l > 0]

        consensus = np.zeros((h, w), dtype=np.float32)
        consensus_label = np.zeros((h, w), dtype=np.int32)

        for lbl in all_labels:
            masks = np.stack(
                [(m == lbl).astype(np.uint8) for m in per_image_labels]
            )  # (N, H, W)
            try:
                result = staple.run(masks, max_iter=self.max_iter)
                prob = result["prob"].astype(np.float32)
            except Exception as e:
                logger.warning("STAPLE failed for label %d: %s. Using mean.", lbl, e)
                prob = masks.mean(axis=0).astype(np.float32)
            # Update where this label's probability exceeds current best
            update = prob > consensus
            consensus[update] = prob[update]
            consensus_label[update] = lbl

        logger.info(
            "STAPLE fusion done across %d images, %d unique labels.",
            len(per_image_labels), len(all_labels),
        )
        return consensus_label


class FirstImageFuser:
    """Trivial: return the anchor image's labels unchanged."""

    name = "first_image"

    def fuse(self, per_image_labels: List[np.ndarray]) -> np.ndarray:
        if not per_image_labels:
            raise ValueError("No label maps provided.")
        return per_image_labels[0].astype(np.int32)


def build_fuser(backend: str | None = None):
    backend = backend or Config.FUSION_BACKEND
    if backend == "majority_vote":
        return MajorityVoteFuser()
    if backend == "staple":
        return StapleFuser()
    if backend == "first_image":
        return FirstImageFuser()
    raise ValueError(f"Unknown fusion backend: {backend}")

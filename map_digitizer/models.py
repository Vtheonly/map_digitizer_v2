"""Lazy model-loading helpers.

All heavy deep-learning dependencies (torch, lightglue, segment_anything_2,
transformers, etc.) are imported lazily inside the functions below. This keeps
the package importable on machines without a GPU or without the optional
extras installed, and lets the classical backends run standalone.
"""
from __future__ import annotations

import importlib
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _try_import(module_name: str) -> Any:
    """Import a module; return None on failure (logged at WARNING level)."""
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        logger.warning("Optional dependency '%s' is not installed: %s", module_name, e)
        return None


# ---------------------------------------------------------------------------
# Image matching / alignment backends
# ---------------------------------------------------------------------------

def load_lightglue(device: str = "cpu", max_num_keypoints: int = 4096):
    """Load ALIKED + LightGlue (1st-place IMC 2024 image matcher).

    Requires: pip install lightglue torch
    """
    lightglue = _try_import("lightglue")
    if lightglue is None:
        raise ImportError(
            "LightGlue is not installed. Install with:\n"
            "  pip install git+https://github.com/cvg/LightGlue.git"
        )
    torch = _try_import("torch")
    extractor = lightglue.ALIKED(max_num_keypoints=max_num_keypoints).eval().to(device)
    matcher = lightglue.LightGlue(features="aliked").eval().to(device)
    return extractor, matcher


def load_xfeat(device: str = "cpu", top_k: int = 4096):
    """Load XFeat — accelerated lightweight features (CPU-friendly).

    Requires: pip install torch (then torch.hub auto-downloads weights)
    """
    torch = _try_import("torch")
    if torch is None:
        raise ImportError("PyTorch is required for XFeat.")
    return torch.hub.load(
        "verlab/accelerated_features", "XFeat", pretrained=True, top_k=top_k
    ).to(device).eval()


def load_loftr(device: str = "cpu", pretrained: str = "outdoor"):
    """Load LoFTR via kornia — detector-free dense matcher.

    Requires: pip install kornia torch
    """
    kornia = _try_import("kornia.feature")
    if kornia is None:
        raise ImportError("kornia is required for LoFTR: pip install kornia")
    return kornia.LoFTR(pretrained=pretrained).eval().to(device)


# ---------------------------------------------------------------------------
# Segmentation backends
# ---------------------------------------------------------------------------

def load_sam2(model_id: str = "facebook/sam2.1-hiera-large", device: str = "cpu"):
    """Load SAM 2.1 predictor from HuggingFace Transformers.

    Requires: pip install transformers torch
    """
    tf = _try_import("transformers")
    if tf is None:
        raise ImportError("transformers is required for SAM 2: pip install transformers")
    try:
        from transformers import Sam2Model, Sam2Processor
    except ImportError as e:
        raise ImportError(
            "SAM 2 model class not found in transformers. "
            "Upgrade: pip install -U transformers>=4.45"
        ) from e
    model = Sam2Model.from_pretrained(model_id).to(device).eval()
    processor = Sam2Processor.from_pretrained(model_id)
    return model, processor


def load_sam_hq(model_id: str = "syscv-community/sam-hq-vit-huge", device: str = "cpu"):
    """Load SAM-HQ (Segment Anything in High Quality).

    Requires: pip install segment-anything-hq torch
    """
    sahq = _try_import("segment_anything_hq")
    if sahq is None:
        raise ImportError(
            "segment-anything-hq not installed: pip install segment-anything-hq"
        )
    torch = _try_import("torch")
    # model_id like "vit_h" / "vit_l" / "vit_b" + checkpoint path
    model_type = model_id.split("-")[-1] if "vit" in model_id else "vit_h"
    sam = sahq.sam_model_registry[model_type](checkpoint=None).to(device)
    predictor = sahq.SamPredictor(sam)
    return predictor


# ---------------------------------------------------------------------------
# Mask refinement
# ---------------------------------------------------------------------------

def load_segrefiner(model_path: str | None = None, device: str = "cpu"):
    """Load SegRefiner — model-agnostic mask boundary refinement.

    Requires: clone https://github.com/MengyuWang826/SegRefiner
    """
    sr = _try_import("segrefiner")
    if sr is None:
        raise ImportError(
            "SegRefiner is not installed. Clone and install:\n"
            "  git clone https://github.com/MengyuWang826/SegRefiner.git\n"
            "  pip install -e SegRefiner"
        )
    return sr.SegRefiner(model_path or "segrefiner_large.pth", device=device)


# ---------------------------------------------------------------------------
# Topology / vectorization
# ---------------------------------------------------------------------------

def load_topojson():
    """Topojson Python library — shared arcs for topology-safe simplification."""
    tp = _try_import("topojson")
    if tp is None:
        raise ImportError("topojson is required: pip install topojson")
    return tp


def load_rasterio():
    """Rasterio.features.shapes — raster → polygon vectorization."""
    rio = _try_import("rasterio")
    if rio is None:
        raise ImportError("rasterio is required: pip install rasterio")
    return rio


def load_staple():
    """STAPLE probabilistic consensus fusion."""
    st = _try_import("staple")
    if st is None:
        raise ImportError("staple is required: pip install staple")
    return st


def check_torch_cuda() -> bool:
    """Return True if a usable CUDA GPU is available via PyTorch."""
    torch = _try_import("torch")
    if torch is None:
        return False
    return torch.cuda.is_available()


def check_shapely_coverage() -> bool:
    """Return True if the installed shapely supports coverage_simplify (>=2.1)."""
    shp = _try_import("shapely")
    if shp is None or not hasattr(shp, "coverage_simplify"):
        return False
    return True

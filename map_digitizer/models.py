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

def load_sam2(
    model_id: str = "facebook/sam2.1-hiera-large",
    device: str = "cpu",
    checkpoint_path: str | None = None,
    config_name: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
):
    """Load SAM 2.1 predictor (official Facebook sam2 package).

    Requires:
        pip install torch torchvision
        pip install git+https://github.com/facebookresearch/sam2.git

    Parameters
    ----------
    checkpoint_path : str | None
        If provided, load the local .pt checkpoint via the official sam2 builder.
        If None, try HuggingFace `from_pretrained` first (requires sam2 >= 1.0
        which auto-downloads weights).
    config_name : str
        YAML config name inside the sam2 package (used only with checkpoint_path).
    """
    sam2_pkg = _try_import("sam2")
    if sam2_pkg is None:
        raise ImportError(
            "SAM 2 is not installed. Install with:\n"
            "  pip install torch torchvision\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git"
        )
    torch = _try_import("torch")

    # Path A: local checkpoint via the official builder (most reliable)
    if checkpoint_path:
        from sam2.build_sam import build_sam2_image_predictor
        from hydra import initialize_config_dir
        import os
        # Resolve the config dir inside the installed sam2 package
        sam2_pkg_dir = os.path.dirname(sam2_pkg.__file__)
        config_dir = os.path.join(sam2_pkg_dir, "configs", "sam2.1")
        cfg_basename = os.path.basename(config_name).replace(".yaml", "")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            predictor = build_sam2_image_predictor(
                cfg_basename, ckpt_path=checkpoint_path, device=device
            )
        logger.info("SAM 2.1 predictor loaded from checkpoint %s", checkpoint_path)
        return predictor, None

    # Path B: HuggingFace from_pretrained (auto-downloads weights)
    try:
        from sam2.build_sam import build_sam2_hf_image_predictor
        predictor = build_sam2_hf_image_predictor(model_id, device=device)
        logger.info("SAM 2.1 predictor loaded from HF %s", model_id)
        return predictor, None
    except Exception as e:
        raise ImportError(
            f"Could not load SAM 2 via HuggingFace ({e}). "
            f"Provide a local checkpoint via checkpoint_path= or download from "
            f"https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"
        ) from e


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

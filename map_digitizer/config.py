"""Central configuration for the Map Digitizer v2 pipeline.

All hyperparameters, model choices, and paths live here so the entire pipeline
can be reconfigured by editing one file (or by subclassing Config).
"""
from __future__ import annotations

import os


# ---------------------------------------------------------------------------
# Backends available per stage (declared as strings so optional heavy deps
# like torch / lightglue are only imported when actually requested).
# ---------------------------------------------------------------------------

ALIGNMENT_BACKENDS = ("lightglue", "xfeat", "sift", "loftr", "orb")
SEGMENTATION_BACKENDS = ("sam2", "sam_hq", "watershed", "kmeans")
FUSION_BACKENDS = ("staple", "majority_vote", "first_image")
REFINEMENT_BACKENDS = ("none", "segrefiner", "morphological")
TOPOLOGY_BACKENDS = ("coverage", "topojson", "snap")
VECTOR_BACKENDS = ("rasterio", "opencv")


class Config:
    """Configuration container — override any field to customise behaviour.

    Plain class attributes are used (not dataclass) so that callers can do
    ``Config.INPUT_DIR = "..."`` and ``Config.SVG_PALETTE[0]`` directly.
    """

    # ---- IO paths ---------------------------------------------------------
    INPUT_DIR: str = "inputs"
    OUTPUT_DIR: str = "outputs"
    CHECKPOINT_DIR: str = "checkpoints"

    # ---- Backend selection (choose one string per stage) ------------------
    ALIGNMENT_BACKEND: str = "sift"          # default: classical, no GPU deps
    SEGMENTATION_BACKEND: str = "watershed"  # default: classical, no GPU deps
    FUSION_BACKEND: str = "majority_vote"
    REFINEMENT_BACKEND: str = "morphological"
    TOPOLOGY_BACKEND: str = "coverage"       # shapely.coverage_simplify
    VECTOR_BACKEND: str = "rasterio"

    # ---- Hardware ---------------------------------------------------------
    USE_GPU: bool = True
    DEVICE: str = "cuda"                     # set to "cpu" to force CPU

    # ---- Alignment parameters --------------------------------------------
    MAX_FEATURES: int = 4000                 # SIFT / XFeat / SuperPoint kpts
    GOOD_MATCH_PERCENT: float = 0.15
    RANSAC_REPROJ_THRESHOLD: float = 5.0     # px
    RANSAC_METHOD: int = 2                   # cv2.USAC_MAGSAC (best in 2024)
    LOWE_RATIO: float = 0.75                 # SIFT ratio test

    # ---- Segmentation parameters -----------------------------------------
    SAM_MODEL_TYPE: str = "sam2.1-hiera-large"  # facebook/sam2.1-hiera-large
    SAM_HF_REPO: str = "facebook/sam2.1-hiera-large"
    SAM_NUM_POINTS_PER_REGION: int = 1      # #prompts per region
    SAM_MULTIMASK_OUTPUT: bool = False

    # Classical fallback (watershed / k-means)
    TARGET_REGIONS: int = 69                 # number of wilayas/provinces
    BILATERAL_D: int = 9
    BILATERAL_SIGMA_COLOR: float = 75.0
    BILATERAL_SIGMA_SPACE: float = 75.0
    CANNY_LOW: int = 30
    CANNY_HIGH: int = 150
    WATERSHED_DISTANCE_FRACTION: float = 0.1
    WATERSHED_THRESHOLD_VAL: float = 40.0

    # ---- Fusion parameters -----------------------------------------------
    STAPLE_MAX_ITER: int = 50
    STAPLE_TOLERANCE: float = 1e-5
    FUSION_MIN_CONFIDENCE: float = 0.5       # below this -> mark as unknown

    # ---- Refinement parameters -------------------------------------------
    REFINER_NUM_ITER: int = 15
    REFINER_MODEL_SIZE: str = "large"        # segrefiner: small / base / large
    MORPHOLOGICAL_KERNEL_SIZE: int = 3
    MORPHOLOGICAL_ITERATIONS: int = 1

    # ---- Topology parameters ---------------------------------------------
    SNAP_TOLERANCE: float = 2.0              # px grid snap (prequantize)
    SIMPLIFY_TOLERANCE: float = 1.0          # px (V-W / RDP)
    SIMPLIFY_BOUNDARY: bool = True           # also simplify outer map border
    MIN_REGION_AREA_PX: float = 25.0         # discard polygons below this size
    COVERAGE_FIX_SLIVERS: bool = True        # auto-repair tiny gaps/overlaps
    COVERAGE_OVERLAP_THRESHOLD: float = 1.0  # px² — slivers below this are ignored

    # ---- SVG output parameters -------------------------------------------
    SVG_VIEWBOX_PADDING: int = 0
    SVG_STROKE_COLOR: str = "#2c3e50"
    SVG_STROKE_WIDTH: float = 1.0
    SVG_HOVER_COLOR: str = "#3498db"
    SVG_COORD_PRECISION: int = 2  # decimals to keep in path data
    SVG_EMBED_SHARED_ARCS: bool = True  # use TopoJSON arcs (smaller file)
    SVG_PALETTE = (
        "#eccc68", "#ff7f50", "#ff6b81", "#ffa502", "#7bed9f",
        "#70a1ff", "#2ed573", "#1e90ff", "#9b59b6", "#f368e0",
        "#ff9ff3", "#feca57", "#48dbfb", "#1dd1a1", "#54a0ff",
        "#feca57", "#5f27cd", "#222f3e", "#ee5253", "#0abde3",
    )

    # ---- Logging ----------------------------------------------------------
    LOG_LEVEL: str = "INFO"

    # ---------------------------------------------------------------------
    @classmethod
    def setup_directories(cls) -> None:
        """Ensure all required directories exist."""
        for d in (cls.INPUT_DIR, cls.OUTPUT_DIR, cls.CHECKPOINT_DIR):
            os.makedirs(d, exist_ok=True)

    @classmethod
    def resolve_device(cls) -> str:
        """Return the actual device to use — falls back to CPU if CUDA missing."""
        if not cls.USE_GPU:
            return "cpu"
        if cls.DEVICE == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    return "cpu"
            except ImportError:
                return "cpu"
        return cls.DEVICE

    @classmethod
    def validate(cls) -> list:
        """Return a list of configuration errors (empty if all OK)."""
        errors = []
        if cls.ALIGNMENT_BACKEND not in ALIGNMENT_BACKENDS:
            errors.append(
                f"ALIGNMENT_BACKEND='{cls.ALIGNMENT_BACKEND}' not in {ALIGNMENT_BACKENDS}"
            )
        if cls.SEGMENTATION_BACKEND not in SEGMENTATION_BACKENDS:
            errors.append(
                f"SEGMENTATION_BACKEND='{cls.SEGMENTATION_BACKEND}' not in {SEGMENTATION_BACKENDS}"
            )
        if cls.FUSION_BACKEND not in FUSION_BACKENDS:
            errors.append(
                f"FUSION_BACKEND='{cls.FUSION_BACKEND}' not in {FUSION_BACKENDS}"
            )
        if cls.REFINEMENT_BACKEND not in REFINEMENT_BACKENDS:
            errors.append(
                f"REFINEMENT_BACKEND='{cls.REFINEMENT_BACKEND}' not in {REFINEMENT_BACKENDS}"
            )
        if cls.TOPOLOGY_BACKEND not in TOPOLOGY_BACKENDS:
            errors.append(
                f"TOPOLOGY_BACKEND='{cls.TOPOLOGY_BACKEND}' not in {TOPOLOGY_BACKENDS}"
            )
        if cls.TARGET_REGIONS < 1:
            errors.append("TARGET_REGIONS must be >= 1")
        return errors

"""
Map Digitizer v2 — SOTA multi-image administrative-map digitization pipeline.

A modular Python package that ingests multiple images of the same administrative
map (different styles, rotations, scales, colours) and produces a single clean,
topologically-consistent SVG where every region is its own vector path with no
gaps or overlaps.

Pipeline
--------
1. alignment    — LightGlue / XFeat / SIFT backends with USAC_MAGSAC homography
2. segmentation — SAM 2.1 / SAM-HQ 2 / classical watershed fallback
3. fusion       — STAPLE probabilistic consensus or majority vote
4. refinement   — SegRefiner mask boundary refinement (optional)
5. vectorization— rasterio.features.shapes → shapely polygons
6. topology     — shapely.coverage_simplify + topojson shared arcs (no gaps)
7. svg_export   — interactive SVG with one <path> per region
"""

from .config import Config  # noqa: F401

__version__ = "2.0.0"
__all__ = ["Config", "__version__"]

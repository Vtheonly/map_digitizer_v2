"""Thin compatibility wrapper around vectorization utilities.

Re-exports ``label_map_to_polygons`` from ``topology.py`` so legacy code that
imports ``from map_digitizer.vectorization import TopologicalVectorizer`` still
works. New code should call ``topology.label_map_to_polygons`` directly.
"""
from __future__ import annotations

import logging

import numpy as np

from .config import Config
from .topology import (
    label_map_to_polygons,
    build_topology,
    verify_coverage,
)
from .svg_export import export_svg

logger = logging.getLogger(__name__)


class TopologicalVectorizer:
    """End-to-end raster → SVG converter (v2 architecture).

    Pipeline:
        label_map -> polygons (rasterio/shapes) -> topology cleanup -> SVG

    Replaces the original v1 class of the same name but keeps the
    ``run(label_map)`` entry point for backward compatibility.
    """

    def __init__(
        self,
        snap_tolerance: float = Config.SNAP_TOLERANCE,
        simplify_tolerance: float = Config.SIMPLIFY_TOLERANCE,
        vector_backend: str = "rasterio",
        topology_backend: str = "coverage",
    ):
        self.snap_tolerance = snap_tolerance
        self.simplify_tolerance = simplify_tolerance
        self.vector_backend = vector_backend
        self.topology_backend = topology_backend

    def run(self, label_map: np.ndarray, anchor_image: np.ndarray | None = None) -> str:
        """Full raster -> SVG conversion. Returns SVG string."""
        # 1. Vectorize
        regions = label_map_to_polygons(label_map, backend=self.vector_backend)
        if not regions:
            logger.warning("No polygons extracted from label map.")
            return "<svg xmlns='http://www.w3.org/2000/svg'/>"

        # 2. Topology cleanup
        topo = build_topology(self.topology_backend)
        regions = topo.clean(regions)

        # 3. Verify (informational)
        report = verify_coverage(regions)
        logger.info("Topology verification: %s", report)

        # 4. SVG
        h, w = label_map.shape[:2]
        return export_svg(regions, w, h)

    # Back-compat helpers from v1 -------------------------------------------------
    def _extract_polygons(self, label_map):
        return label_map_to_polygons(label_map, backend=self.vector_backend)

    def clean_topology(self, regions):
        topo = build_topology(self.topology_backend)
        return topo.clean(regions)

    def to_svg(self, regions, width, height):
        return export_svg(regions, width, height)

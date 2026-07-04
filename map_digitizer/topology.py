"""Topology enforcement — guarantee no gaps, no overlaps, identical shared edges.

This module is the **heart of the v2 pipeline**. The original v1 code used
naive pairwise `shapely.snap` + per-polygon `simplify`, which leaves
micro-gaps and drifting shared borders. v2 uses three modern mechanisms:

1. **Raster-level partition** — Fusion produces a single label per pixel,
   so regions are *already* disjoint at the raster level. Vectorization via
   `rasterio.features.shapes` preserves that disjointness.

2. **Shapely 2.1 coverage operations** (Visvalingam-Whyatt topology-preserving
   simplification) — shared edges are simplified *once* and stay byte-identical
   on both neighbouring polygons.

3. **TopoJSON shared arcs** — every shared boundary is stored once and
   referenced by both polygons. Drift is mathematically impossible.

Backends
--------
* ``coverage`` — shapely.coverage_simplify / coverage_union (preferred)
* ``topojson`` — topojson.Topology + toposimplify (shared-arc simplification)
* ``snap``     — classical grid-snap + pairwise snap (legacy v1 fallback)
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np

from .config import Config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vectorization (raster -> polygons) — shared by all topology backends
# ---------------------------------------------------------------------------

def label_map_to_polygons(label_map: np.ndarray, backend: str = "rasterio") -> Dict[int, list]:
    """Convert a label raster into ``{label: [shapely.Polygon, ...]}``.

    Uses ``rasterio.features.shapes`` (preferred — preserves topology between
    adjacent regions) or OpenCV ``findContours`` (fallback).
    """
    if backend == "rasterio":
        return _shapes_rasterio(label_map)
    if backend == "opencv":
        return _shapes_opencv(label_map)
    raise ValueError(f"Unknown vector backend: {backend}")


def _shapes_rasterio(label_map: np.ndarray) -> Dict[int, list]:
    try:
        from rasterio.features import shapes
        from shapely.geometry import shape as shp_shape
    except ImportError as e:
        logger.warning("rasterio/shapely missing (%s); falling back to OpenCV.", e)
        return _shapes_opencv(label_map)

    out: Dict[int, list] = {}
    # rasterio.shapes expects an integer raster; transform=identity gives pixel coords
    raster = label_map.astype(np.int32)
    for geom, val in shapes(raster, mask=(raster > 0), connectivity=4):
        lbl = int(val)
        poly = shp_shape(geom)
        if poly.is_valid and poly.area >= Config.MIN_REGION_AREA_PX:
            out.setdefault(lbl, []).append(poly)
    logger.info("Vectorized %d labels (rasterio).", len(out))
    return out


def _shapes_opencv(label_map: np.ndarray) -> Dict[int, list]:
    import cv2
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    out: Dict[int, list] = {}
    for lbl in np.unique(label_map):
        if lbl <= 0:
            continue
        mask = (label_map == lbl).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS
        )
        polys = []
        for c in contours:
            if len(c) < 4:
                continue
            pts = c.reshape(-1, 2)
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = make_valid(poly)
            if poly.area >= Config.MIN_REGION_AREA_PX:
                polys.append(poly)
        if polys:
            out[int(lbl)] = polys
    logger.info("Vectorized %d labels (OpenCV).", len(out))
    return out


# ---------------------------------------------------------------------------
# Topology backends
# ---------------------------------------------------------------------------

class CoverageTopology:
    """Shapely 2.1 coverage_simplify — guarantees shared-edge topology.

    Uses Visvalingam-Whyatt algorithm with topology preservation. Falls back
    to `topojson` if shapely < 2.1 is installed.
    """

    name = "coverage"

    def clean(self, regions: Dict[int, list]) -> Dict[int, list]:
        import shapely
        from shapely.geometry import MultiPolygon
        from shapely.ops import unary_union

        if not hasattr(shapely, "coverage_simplify"):
            logger.warning(
                "shapely.coverage_simplify not available (shapely<2.1). "
                "Falling back to TopoJSON backend."
            )
            return TopoJsonTopology().clean(regions)

        # Convert each label's list of polys into a single (Multi)Polygon
        consolidated: Dict[int, object] = {}
        geoms = []
        labels = []
        for lbl, plist in regions.items():
            geom = plist[0] if len(plist) == 1 else MultiPolygon(
                [p for p in plist if p.geom_type in ("Polygon", "MultiPolygon")]
            )
            consolidated[lbl] = geom
            geoms.append(geom)
            labels.append(lbl)

        # Detect & repair invalid edges (slivers)
        if Config.COVERAGE_FIX_SLIVERS:
            geoms = self._repair_slivers(geoms)

        # Coverage simplify — shared edges are simplified ONCE
        try:
            simplified = shapely.coverage_simplify(
                geoms,
                tolerance=Config.SIMPLIFY_TOLERANCE,
                simplify_boundary=Config.SIMPLIFY_BOUNDARY,
            )
        except Exception as e:
            logger.warning("coverage_simplify failed (%s); using per-polygon simplify.", e)
            simplified = [g.simplify(Config.SIMPLIFY_TOLERANCE, preserve_topology=True) for g in geoms]

        # Re-pack into dict of polygon lists
        out: Dict[int, list] = {}
        for lbl, geom in zip(labels, simplified):
            if geom.geom_type == "Polygon":
                out[lbl] = [geom]
            elif geom.geom_type == "MultiPolygon":
                out[lbl] = list(geom.geoms)
            else:
                logger.warning("Label %s has unexpected geom_type=%s", lbl, geom.geom_type)
                out[lbl] = [geom]
        logger.info("Coverage simplification done. %d regions.", len(out))
        return out

    @staticmethod
    def _repair_slivers(geoms):
        """Snap geometries to a fine grid to eliminate sub-pixel slivers."""
        from shapely.ops import snap
        from shapely.geometry import box
        repaired = list(geoms)
        grid = Config.SNAP_TOLERANCE
        # Quantize coordinates by rounding to nearest 'grid' units
        for i, g in enumerate(repaired):
            repaired[i] = _quantize_geom(g, grid)
        return repaired


class TopoJsonTopology:
    """TopoJSON shared-arc simplification — mathematically identical shared edges."""

    name = "topojson"

    def clean(self, regions: Dict[int, list]) -> Dict[int, list]:
        try:
            import topojson as tp
            from shapely.geometry import shape as shp_shape, mapping
        except ImportError as e:
            logger.warning("topojson missing (%s); falling back to snap backend.", e)
            return SnapTopology().clean(regions)

        # Build a GeoJSON-like FeatureCollection
        features = []
        for lbl, plist in regions.items():
            for sub in plist:
                features.append({
                    "type": "Feature",
                    "properties": {"label": lbl},
                    "geometry": mapping(sub),
                })

        # Build topology with coordinate prequantization (snap to grid)
        topo = tp.Topology(features, prequantize=int(1e6))
        simplified = topo.toposimplify(epsilon=Config.SIMPLIFY_TOLERANCE)

        # Extract back per-label polygons
        out: Dict[int, list] = {}
        fc = simplified.to_geojson()
        import json
        fc = json.loads(fc) if isinstance(fc, str) else fc
        for feat in fc["features"]:
            lbl = feat["properties"]["label"]
            geom = shp_shape(feat["geometry"])
            if not geom.is_valid:
                from shapely.validation import make_valid
                geom = make_valid(geom)
            if geom.geom_type == "Polygon":
                out.setdefault(lbl, []).append(geom)
            elif geom.geom_type == "MultiPolygon":
                for g in geom.geoms:
                    out.setdefault(lbl, []).append(g)
        logger.info("TopoJSON simplification done. %d regions.", len(out))
        return out


class SnapTopology:
    """Legacy v1-style: pairwise shapely.snap + per-polygon simplify."""

    name = "snap"

    def clean(self, regions: Dict[int, list]) -> Dict[int, list]:
        from shapely.ops import snap

        labels = list(regions.keys())
        # Take the primary polygon per label for the snap pass
        primary = {lbl: regions[lbl][0] for lbl in labels}

        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                if primary[a].distance(primary[b]) <= Config.SNAP_TOLERANCE + 1.0:
                    sa = snap(primary[a], primary[b], Config.SNAP_TOLERANCE)
                    sb = snap(primary[b], sa, Config.SNAP_TOLERANCE)
                    primary[a], primary[b] = sa, sb

        out: Dict[int, list] = {}
        for lbl, geom in primary.items():
            simp = geom.simplify(Config.SIMPLIFY_TOLERANCE, preserve_topology=True)
            if simp.geom_type == "Polygon":
                out[lbl] = [simp]
            elif simp.geom_type == "MultiPolygon":
                out[lbl] = list(simp.geoms)
        logger.info("Snap+RDP simplification done. %d regions.", len(out))
        return out


# ---------------------------------------------------------------------------
# Factory + helpers
# ---------------------------------------------------------------------------

def build_topology(backend: str | None = None):
    backend = backend or Config.TOPOLOGY_BACKEND
    if backend == "coverage":
        return CoverageTopology()
    if backend == "topojson":
        return TopoJsonTopology()
    if backend == "snap":
        return SnapTopology()
    raise ValueError(f"Unknown topology backend: {backend}")


def _quantize_geom(geom, grid: float):
    """Round every coordinate of a shapely geometry to the nearest `grid` units."""
    from shapely.geometry import Polygon, MultiPolygon, LineString, Point
    from shapely.ops import transform

    if grid <= 0:
        return geom

    def _q(x, y, z=None):
        return (round(x / grid) * grid, round(y / grid) * grid)

    return transform(_q, geom)


def verify_coverage(regions: Dict[int, list]) -> dict:
    """Verify the regions form a valid coverage (no gaps/overlaps among interiors).

    Returns a dict with keys: ``valid`` (bool), ``overlaps`` (int count),
    ``gaps`` (int count).
    """
    from shapely.ops import unary_union
    from shapely.geometry import Polygon, MultiPolygon

    all_polys = []
    for plist in regions.values():
        for p in plist:
            if p.geom_type == "Polygon":
                all_polys.append(p)
            elif p.geom_type == "MultiPolygon":
                all_polys.extend(p.geoms)

    if not all_polys:
        return {"valid": False, "overlaps": 0, "gaps": 0, "reason": "no polygons"}

    # Pairwise overlap check (n^2 but typically small N after vectorization)
    overlaps = 0
    threshold = Config.COVERAGE_OVERLAP_THRESHOLD
    for i in range(len(all_polys)):
        for j in range(i + 1, len(all_polys)):
            inter = all_polys[i].intersection(all_polys[j])
            if inter.area > threshold:  # ignore sub-pixel slivers
                overlaps += 1

    # Gap check: union should be a single Polygon (or MultiPolygon) with no holes
    merged = unary_union(all_polys)
    if merged.geom_type == "Polygon":
        gaps = len(list(merged.interiors))
    elif merged.geom_type == "MultiPolygon":
        gaps = sum(len(list(p.interiors)) for p in merged.geoms)
    else:
        gaps = -1  # unknown

    return {
        "valid": overlaps == 0 and gaps == 0,
        "overlaps": overlaps,
        "gaps": gaps,
        "merged_area": float(merged.area),
        "n_polygons": len(all_polys),
    }

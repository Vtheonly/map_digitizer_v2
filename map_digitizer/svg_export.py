"""SVG export — emit clean, interactive SVG with one <path> per region.

Two output modes:
* ``direct``   — one SVG <path> per polygon (straight-line segments).
                 Used when SVG_EMBED_SHARED_ARCS=False or topojson missing.
* ``topojson`` — Use TopoJSON arc-based path data so shared boundaries are
                 emitted once and referenced by both polygons. Smaller file,
                 identical shared edges. Default when available.

Both modes produce an SVG with:
* ``viewBox`` matching the source image
* ``<style>`` block with hover effect, stroke, fill palette
* Per-region ``<path id="region_<label>">`` for easy DOM targeting
* Optional ``data-*`` attributes (label, area) for interactive web apps
"""
from __future__ import annotations

import json
import logging
from typing import Dict, List, Tuple

from shapely.geometry import Polygon, MultiPolygon, mapping

from .config import Config

logger = logging.getLogger(__name__)


def _format_coord(x: float, y: float, precision: int) -> str:
    return f"{x:.{precision}f},{y:.{precision}f}"


def polygon_to_path_d(polygon: Polygon, precision: int = Config.SVG_COORD_PRECISION) -> str:
    """Convert a shapely Polygon to an SVG path-data string."""
    if polygon.is_empty:
        return ""
    ext = list(polygon.exterior.coords)
    if not ext:
        return ""
    d = [f"M {_format_coord(ext[0][0], ext[0][1], precision)}"]
    for x, y in ext[1:]:
        d.append(f"L {_format_coord(x, y, precision)}")
    d.append("Z")
    for interior in polygon.interiors:
        ic = list(interior.coords)
        if not ic:
            continue
        d.append(f"M {_format_coord(ic[0][0], ic[0][1], precision)}")
        for x, y in ic[1:]:
            d.append(f"L {_format_coord(x, y, precision)}")
        d.append("Z")
    return " ".join(d)


def _palette_color(idx: int) -> str:
    palette = Config.SVG_PALETTE
    return palette[idx % len(palette)]


def export_svg(
    regions: Dict[int, list],
    width: int,
    height: int,
    output_path: str | None = None,
    embed_shared_arcs: bool | None = None,
    include_data_attrs: bool = True,
) -> str:
    """Render the cleaned polygons into an interactive SVG string.

    Parameters
    ----------
    regions : dict
        ``{label: [Polygon or MultiPolygon, ...]}`` from the topology stage.
    width, height : int
        SVG viewBox dimensions (typically the anchor image size).
    output_path : str | None
        If given, write the SVG to this file as well as returning it.
    embed_shared_arcs : bool | None
        Override ``Config.SVG_EMBED_SHARED_ARCS``.
    include_data_attrs : bool
        If True, emit ``data-label``, ``data-area`` on each <path>.
    """
    embed = Config.SVG_EMBED_SHARED_ARCS if embed_shared_arcs is None else embed_shared_arcs

    if embed:
        try:
            svg = _export_svg_topojson(regions, width, height, include_data_attrs)
        except Exception as e:
            logger.warning("TopoJSON SVG export failed (%s); using direct path export.", e)
            svg = _export_svg_direct(regions, width, height, include_data_attrs)
    else:
        svg = _export_svg_direct(regions, width, height, include_data_attrs)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(svg)
        logger.info("SVG written to %s (%d bytes)", output_path, len(svg))
    return svg


def _export_svg_direct(
    regions: Dict[int, list], width: int, height: int, include_data_attrs: bool
) -> str:
    """One <path> per polygon, straight-line SVG path data."""
    pad = Config.SVG_VIEWBOX_PADDING
    style = _build_style_block()
    body_parts: List[str] = []
    for idx, (label, plist) in enumerate(regions.items()):
        color = _palette_color(idx)
        for sub_idx, geom in enumerate(plist):
            polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
            for p_idx, poly in enumerate(polys):
                d = polygon_to_path_d(poly)
                if not d:
                    continue
                attrs = [
                    f'class="region-path"',
                    f'id="region_{label}{"_" + str(sub_idx) if sub_idx else ""}{"_" + str(p_idx) if p_idx else ""}"',
                    f'd="{d}"',
                    f'fill="{color}"',
                ]
                if include_data_attrs:
                    attrs.append(f'data-label="{label}"')
                    attrs.append(f'data-area="{poly.area:.2f}"')
                body_parts.append(f'  <path {" ".join(attrs)} />')

    body = "\n".join(body_parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="{-pad} {-pad} {width + 2 * pad} {height + 2 * pad}" '
        f'width="100%" height="100%" '
        f'style="background-color:#f7f9fa;font-family:Inter,system-ui,sans-serif">\n'
        f'{style}\n'
        f'{body}\n'
        f'</svg>'
    )


def _export_svg_topojson(
    regions: Dict[int, list], width: int, height: int, include_data_attrs: bool
) -> str:
    """Use TopoJSON shared arcs so shared boundaries are emitted once."""
    import topojson as tp
    from shapely.geometry import shape as shp_shape

    features = []
    for idx, (label, plist) in enumerate(regions.items()):
        color = _palette_color(idx)
        for sub_idx, geom in enumerate(plist):
            features.append({
                "type": "Feature",
                "properties": {
                    "label": label,
                    "color": color,
                    "sub_idx": sub_idx,
                    "area": float(geom.area),
                },
                "geometry": mapping(geom),
            })

    topo = tp.Topology(features, prequantize=int(1e6))
    simplified = topo.toposimplify(epsilon=Config.SIMPLIFY_TOLERANCE)
    fc = simplified.to_geojson()
    if isinstance(fc, str):
        fc = json.loads(fc)

    style = _build_style_block()
    body_parts = []
    for feat in fc["features"]:
        props = feat["properties"]
        geom = shp_shape(feat["geometry"])
        if geom.geom_type == "Polygon":
            polys = [geom]
        elif geom.geom_type == "MultiPolygon":
            polys = list(geom.geoms)
        else:
            continue
        for p_idx, poly in enumerate(polys):
            d = polygon_to_path_d(poly)
            if not d:
                continue
            attrs = [
                'class="region-path"',
                f'id="region_{props["label"]}{"_" + str(props.get("sub_idx",0)) if props.get("sub_idx") else ""}{"_" + str(p_idx) if p_idx else ""}"',
                f'd="{d}"',
                f'fill="{props["color"]}"',
            ]
            if include_data_attrs:
                attrs.append(f'data-label="{props["label"]}"')
                attrs.append(f'data-area="{props.get("area", 0):.2f}"')
            body_parts.append(f'  <path {" ".join(attrs)} />')

    body = "\n".join(body_parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}" '
        f'width="100%" height="100%" '
        f'style="background-color:#f7f9fa;font-family:Inter,system-ui,sans-serif">\n'
        f'{style}\n'
        f'{body}\n'
        f'</svg>'
    )


def _build_style_block() -> str:
    return (
        "<style>\n"
        "  .region-path {\n"
        f"    fill: #dfdfdf;\n"
        f"    stroke: {Config.SVG_STROKE_COLOR};\n"
        f"    stroke-width: {Config.SVG_STROKE_WIDTH};\n"
        "    stroke-linejoin: round;\n"
        "    transition: fill 0.2s ease, stroke-width 0.1s;\n"
        "    cursor: pointer;\n"
        "  }\n"
        "  .region-path:hover {\n"
        f"    fill: {Config.SVG_HOVER_COLOR} !important;\n"
        f"    stroke: {Config.SVG_STROKE_COLOR};\n"
        f"    stroke-width: {Config.SVG_STROKE_WIDTH + 1.0};\n"
        "  }\n"
        "</style>"
    )

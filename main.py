#!/usr/bin/env python3
"""Map Digitizer v2 — end-to-end pipeline entry point.

Usage:
    python main.py                       # auto-detect inputs/ -> outputs/
    python main.py --inputs my_maps/ --outputs out/
    python main.py --align lightglue --seg sam2 --fuse staple --refine segrefiner
    python main.py --generate-mock       # create synthetic test inputs
    python main.py --list-backends       # show available backends

The pipeline:
    1. Alignment     — register all auxiliary maps to the anchor frame
    2. Segmentation  — per-image region label maps
    3. Fusion        — combine per-image labels into one consensus
    4. Refinement    — sharpen boundaries
    5. Topology      — gap-free, overlap-free shared-edge polygons
    6. SVG export    — interactive <path> per region
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import List

import cv2
import numpy as np

# Make sure the local package is importable when run as a script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from map_digitizer.config import Config, ALIGNMENT_BACKENDS, SEGMENTATION_BACKENDS, FUSION_BACKENDS, REFINEMENT_BACKENDS, TOPOLOGY_BACKENDS, VECTOR_BACKENDS
from map_digitizer.utils import (
    list_input_images, read_image, ensure_dir, generate_mock_maps, ProgressTracker,
)
from map_digitizer.alignment import ImageAligner
from map_digitizer.segmentation import build_segmenter
from map_digitizer.fusion import build_fuser
from map_digitizer.refinement import build_refiner
from map_digitizer.topology import label_map_to_polygons, build_topology, verify_coverage
from map_digitizer.svg_export import export_svg
from map_digitizer import visualization as viz


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args():
    p = argparse.ArgumentParser(
        description="Map Digitizer v2 — SOTA multi-image map → SVG pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--inputs", default=Config.INPUT_DIR, help="Input images directory")
    p.add_argument("--outputs", default=Config.OUTPUT_DIR, help="Output directory")
    p.add_argument("--generate-mock", action="store_true",
                   help="Generate synthetic test maps and exit")
    p.add_argument("--list-backends", action="store_true",
                   help="List available backends per stage and exit")
    p.add_argument("--align", default=None, choices=ALIGNMENT_BACKENDS,
                   help=f"Alignment backend (default: {Config.ALIGNMENT_BACKEND})")
    p.add_argument("--seg", default=None, choices=SEGMENTATION_BACKENDS,
                   help=f"Segmentation backend (default: {Config.SEGMENTATION_BACKEND})")
    p.add_argument("--fuse", default=None, choices=FUSION_BACKENDS,
                   help=f"Fusion backend (default: {Config.FUSION_BACKEND})")
    p.add_argument("--refine", default=None, choices=REFINEMENT_BACKENDS,
                   help=f"Refinement backend (default: {Config.REFINEMENT_BACKEND})")
    p.add_argument("--topo", default=None, choices=TOPOLOGY_BACKENDS,
                   help=f"Topology backend (default: {Config.TOPOLOGY_BACKEND})")
    p.add_argument("--vector", default=None, choices=VECTOR_BACKENDS,
                   help=f"Vector backend (default: rasterio)")
    p.add_argument("--regions", type=int, default=Config.TARGET_REGIONS,
                   help="Target number of regions (default: 69)")
    p.add_argument("--sam-checkpoint", default=None,
                   help="Path to SAM 2.1 .pt checkpoint (e.g. checkpoints/sam2.1_hiera_large.pt)")
    p.add_argument("--no-gpu", action="store_true", help="Force CPU")
    p.add_argument("--device", default=None, help="Device override (e.g. 'cuda:0')")
    p.add_argument("--log-level", default=Config.LOG_LEVEL, help="Logging level")
    return p.parse_args()


def list_backends():
    print("Available backends per pipeline stage:")
    print(f"  alignment     : {ALIGNMENT_BACKENDS}")
    print(f"  segmentation  : {SEGMENTATION_BACKENDS}")
    print(f"  fusion        : {FUSION_BACKENDS}")
    print(f"  refinement    : {REFINEMENT_BACKENDS}")
    print(f"  topology      : {TOPOLOGY_BACKENDS}")
    print(f"  vectorization : {VECTOR_BACKENDS}")


def apply_args_to_config(args):
    """Override Config fields from CLI args."""
    if args.align:
        Config.ALIGNMENT_BACKEND = args.align
    if args.seg:
        Config.SEGMENTATION_BACKEND = args.seg
    if args.fuse:
        Config.FUSION_BACKEND = args.fuse
    if args.refine:
        Config.REFINEMENT_BACKEND = args.refine
    if args.topo:
        Config.TOPOLOGY_BACKEND = args.topo
    if args.vector:
        Config.VECTOR_BACKEND = args.vector
    if args.regions:
        Config.TARGET_REGIONS = args.regions
    if args.sam_checkpoint:
        Config.SAM_CHECKPOINT_PATH = args.sam_checkpoint
    if args.no_gpu:
        Config.USE_GPU = False
        Config.DEVICE = "cpu"
    if args.device:
        Config.DEVICE = args.device
    Config.INPUT_DIR = args.inputs
    Config.OUTPUT_DIR = args.outputs
    Config.LOG_LEVEL = args.log_level


def run_pipeline(args) -> int:
    setup_logging(args.log_level)
    logger = logging.getLogger("map_digitizer.main")
    apply_args_to_config(args)
    Config.setup_directories()

    errors = Config.validate()
    if errors:
        for e in errors:
            logger.error(e)
        return 1

    logger.info("=" * 60)
    logger.info("Map Digitizer v2 — pipeline starting")
    logger.info("=" * 60)
    logger.info("Backends: align=%s | seg=%s | fuse=%s | refine=%s | topo=%s | vector=%s",
                Config.ALIGNMENT_BACKEND, Config.SEGMENTATION_BACKEND,
                Config.FUSION_BACKEND, Config.REFINEMENT_BACKEND,
                Config.TOPOLOGY_BACKEND, Config.VECTOR_BACKEND)
    logger.info("Device: %s", Config.resolve_device())
    logger.info("Target regions: %d", Config.TARGET_REGIONS)

    # 0. Discover input images
    input_files = list_input_images(Config.INPUT_DIR)
    if len(input_files) < 2:
        logger.info("Fewer than 2 input images; generating synthetic mock maps.")
        generate_mock_maps(Config.INPUT_DIR, n_images=3)
        input_files = list_input_images(Config.INPUT_DIR)

    if not input_files:
        logger.error("No input images found in %s", Config.INPUT_DIR)
        return 1

    logger.info("Found %d input images: %s", len(input_files), input_files)
    total_steps = 6
    progress = ProgressTracker(total_steps, name="pipeline")

    # 1. Alignment
    t0 = time.time()
    anchor_path = os.path.join(Config.INPUT_DIR, input_files[0])
    anchor_img = read_image(anchor_path)
    logger.info("Anchor image: %s (%dx%d)", input_files[0], anchor_img.shape[1], anchor_img.shape[0])
    aligner = ImageAligner(backend=Config.ALIGNMENT_BACKEND, device=Config.resolve_device())

    aligned_list = [anchor_img]
    for fname in input_files[1:]:
        target = read_image(os.path.join(Config.INPUT_DIR, fname))
        aligned = aligner.align(anchor_img, target, refine_ecc=True)
        aligned_list.append(aligned)
        # Save aligned intermediate
        aligned_path = os.path.join(Config.OUTPUT_DIR, f"aligned_{fname}")
        cv2.imwrite(aligned_path, aligned)
        viz_path = os.path.join(Config.OUTPUT_DIR, f"qa_align_{fname}")
        viz.plot_alignment_results(anchor_img, aligned, viz_path)
    logger.info("Alignment done in %.2fs", time.time() - t0)
    progress.step("alignment")

    # 2. Segmentation (per-image)
    t0 = time.time()
    seg_kwargs = dict(target_regions=Config.TARGET_REGIONS, device=Config.resolve_device())
    # Pass SAM 2 checkpoint if specified
    if Config.SEGMENTATION_BACKEND == "sam2" and Config.SAM_CHECKPOINT_PATH:
        ckpt = Config.SAM_CHECKPOINT_PATH
        if os.path.exists(ckpt):
            seg_kwargs["checkpoint_path"] = ckpt
            logger.info("Using SAM 2 checkpoint: %s", ckpt)
        else:
            logger.warning("SAM 2 checkpoint not found at %s; trying HF auto-download.", ckpt)
    segmenter = build_segmenter(Config.SEGMENTATION_BACKEND, **seg_kwargs)
    per_image_labels = []
    for i, img in enumerate(aligned_list):
        lbl_map = segmenter.segment([img])  # segmenter takes a list for consensus
        per_image_labels.append(lbl_map)
        viz.plot_label_map(
            lbl_map,
            os.path.join(Config.OUTPUT_DIR, f"label_map_{i:02d}.png"),
            legend=False,
        )
    logger.info("Per-image segmentation done in %.2fs", time.time() - t0)
    progress.step("segmentation")

    # 3. Fusion
    t0 = time.time()
    fuser = build_fuser(Config.FUSION_BACKEND)
    consensus_label_map = fuser.fuse(per_image_labels)
    viz.plot_label_map(
        consensus_label_map,
        os.path.join(Config.OUTPUT_DIR, "consensus_label_map.png"),
        legend=True,
    )
    viz.plot_segmentation_overlay(
        anchor_img, consensus_label_map,
        os.path.join(Config.OUTPUT_DIR, "segmentation_overlay.png"),
    )
    logger.info("Fusion done in %.2fs (unique labels: %d)",
                time.time() - t0, len(np.unique(consensus_label_map)) - 1)
    progress.step("fusion")

    # 4. Refinement
    t0 = time.time()
    refiner = build_refiner(Config.REFINEMENT_BACKEND,
                            device=Config.resolve_device())
    refined_label_map = refiner.refine(consensus_label_map, anchor_img)
    viz.plot_label_map(
        refined_label_map,
        os.path.join(Config.OUTPUT_DIR, "refined_label_map.png"),
        legend=False,
    )
    logger.info("Refinement done in %.2fs", time.time() - t0)
    progress.step("refinement")

    # 5. Topology
    t0 = time.time()
    regions = label_map_to_polygons(refined_label_map, backend=Config.VECTOR_BACKEND)
    topo = build_topology(Config.TOPOLOGY_BACKEND)
    regions = topo.clean(regions)
    report = verify_coverage(regions)
    logger.info("Topology verification: %s", report)
    h, w = refined_label_map.shape[:2]
    viz.plot_topology_check(regions, w, h,
                            os.path.join(Config.OUTPUT_DIR, "topology_check.png"))
    logger.info("Topology done in %.2fs", time.time() - t0)
    progress.step("topology")

    # 6. SVG export
    t0 = time.time()
    svg_path = os.path.join(Config.OUTPUT_DIR, "digitized_map.svg")
    svg_str = export_svg(regions, w, h, output_path=svg_path)

    # Also export a GeoJSON for GIS use
    try:
        import json
        from shapely.geometry import mapping
        features = []
        for lbl, plist in regions.items():
            for sub in plist:
                features.append({
                    "type": "Feature",
                    "properties": {"label": int(lbl)},
                    "geometry": mapping(sub),
                })
        geojson_path = os.path.join(Config.OUTPUT_DIR, "digitized_map.geojson")
        with open(geojson_path, "w") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)
        logger.info("GeoJSON saved -> %s", geojson_path)
    except Exception as e:
        logger.warning("GeoJSON export failed: %s", e)

    # Save final label raster (npz for downstream use)
    np.save(os.path.join(Config.OUTPUT_DIR, "consensus_label_map.npy"), refined_label_map)

    logger.info("SVG export done in %.2fs (%d bytes)", time.time() - t0, len(svg_str))
    progress.step("svg_export")

    logger.info("=" * 60)
    logger.info("Pipeline complete. Outputs in: %s", Config.OUTPUT_DIR)
    logger.info("=" * 60)
    return 0


def main():
    args = parse_args()
    if args.list_backends:
        list_backends()
        return 0
    if args.generate_mock:
        setup_logging(args.log_level)
        generate_mock_maps(args.inputs, n_images=3)
        print(f"Synthetic maps generated in {args.inputs}/")
        return 0
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())

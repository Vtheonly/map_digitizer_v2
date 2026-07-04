# Map Digitizer v2 — SOTA Administrative Map → SVG Pipeline

A production-grade, modular Python package that converts one or more images of
an administrative map (provinces, wilayas, states) into a clean, interactive,
**topologically-consistent** SVG where every region is its own vector path
with no gaps and no overlaps.

Built on top of the latest 2024–2026 state-of-the-art models.

---

## What's new in v2

| Stage         | v1 (original)            | v2 (this repo)                                                              |
|---------------|--------------------------|------------------------------------------------------------------------------|
| Alignment     | SIFT + FLANN             | + **LightGlue+ALIKED** (IMC 2024 winner), **XFeat** (CPU-friendly), **LoFTR** (dense) |
| RANSAC        | USAC_DEFAULT             | **USAC_MAGSAC** + ECC sub-pixel refinement                                  |
| Segmentation  | K-Means + watershed     | + **SAM 2.1** (Meta 2024), **SAM-HQ 2** (sharp boundaries)                  |
| Fusion        | (single image only)     | **STAPLE** probabilistic consensus, majority-vote, DINOv2 label-transfer    |
| Refinement    | (none)                  | **SegRefiner** (NeurIPS 2023 diffusion-based), morphological clean-up       |
| Vectorization | cv2.findContours        | **rasterio.features.shapes** (topology-preserving)                          |
| Topology      | pairwise `shapely.snap` | **shapely.coverage_simplify** (2.1+), **TopoJSON** shared arcs — guaranteed gap-free |
| SVG export    | Plain `<path>` list     | TopoJSON arc-based, `data-*` attrs, hover styles, per-region IDs             |
| Output        | SVG only                | SVG + GeoJSON + label raster (.npy) + QA images                              |

---

## Architecture

```
map_digitizer/
├── __init__.py          # package exports
├── config.py            # all hyperparameters + backend selection
├── models.py            # lazy model loaders (SAM2, LightGlue, SegRefiner, ...)
├── alignment.py         # 5 backends: sift, orb, xfeat, lightglue, loftr
├── segmentation.py      # 4 backends: watershed, kmeans, sam2, sam_hq
├── fusion.py            # 3 backends: majority_vote, staple, first_image
├── refinement.py        # 3 backends: none, morphological, segrefiner
├── topology.py          # 3 backends: coverage, topojson, snap
├── svg_export.py        # SVG generation (direct + TopoJSON arcs)
├── visualization.py     # QA diagnostics for every stage
└── utils.py             # mock data, IO, progress tracking

main.py                  # CLI entry point
setup_colab.py           # one-shot Colab dependency installer
requirements.txt         # core dependencies
requirements-extra.txt   # optional SOTA backends
README.md                # this file
```

---

## Quick start — Google Colab

```python
# 1. Clone the repo (or upload the files)
!git clone https://github.com/<your-user>/map_digitizer_v2.git
%cd map_digitizer_v2

# 2. Install dependencies (default = classical backends + torch/transformers)
!python setup_colab.py

# 3. Generate synthetic test maps (optional)
!python main.py --generate-mock

# 4. Run the pipeline
!python main.py

# 5. Inspect outputs
!ls outputs/
```

### Use the SOTA backends (GPU recommended)

```python
!python setup_colab.py --backends lightglue,sam2,segrefiner
!python main.py --align lightglue --seg sam2 --fuse staple --refine segrefiner --topo coverage
```

### CPU-only mode

```python
!python setup_colab.py --minimal
!python main.py --align sift --seg watershed --fuse majority_vote --refine morphological --no-gpu
```

---

## CLI reference

```bash
python main.py [OPTIONS]

Options:
  --inputs DIR           Input images directory (default: inputs/)
  --outputs DIR          Output directory (default: outputs/)
  --generate-mock        Generate synthetic test maps and exit
  --list-backends        List available backends per stage
  --align BACKEND        Alignment: sift, orb, xfeat, lightglue, loftr
  --seg BACKEND          Segmentation: watershed, kmeans, sam2, sam_hq
  --fuse BACKEND         Fusion: majority_vote, staple, first_image
  --refine BACKEND       Refinement: none, morphological, segrefiner
  --topo BACKEND         Topology: coverage, topojson, snap
  --vector BACKEND       Vectorization: rasterio, opencv
  --regions N            Target number of regions (default: 69)
  --no-gpu               Force CPU
  --device DEVICE        e.g. 'cuda:0' or 'cpu'
  --log-level LEVEL      Logging level (DEBUG/INFO/WARNING/ERROR)
```

---

## Outputs

After `python main.py` you will find in `outputs/`:

| File                                | Description                                             |
|-------------------------------------|---------------------------------------------------------|
| `digitized_map.svg`                 | Final interactive SVG — one `<path>` per region         |
| `digitized_map.geojson`             | GeoJSON FeatureCollection for GIS use                    |
| `consensus_label_map.png`           | Colour-coded label raster                               |
| `consensus_label_map.npy`           | Integer label raster (numpy)                            |
| `refined_label_map.png`             | Label raster after boundary refinement                  |
| `segmentation_overlay.png`          | Boundaries drawn on top of the anchor image             |
| `topology_check.png`                | Final cleaned polygons                                  |
| `aligned_*.png`                     | Each auxiliary map warped onto the anchor frame         |
| `qa_align_*.png`                    | Alignment QA (anchor + aligned + difference heatmap)    |
| `label_map_*.png`                   | Per-image segmentation before fusion                    |

---

## Topology guarantee — how it works

The pipeline mathematically guarantees that neighbouring regions share
**identical** boundary segments (no gaps, no overlaps) through three layers:

1. **Raster partition** — STAPLE / majority-vote fusion produces one integer
   label per pixel, so regions are disjoint by construction *before*
   vectorization.

2. **`rasterio.features.shapes`** — vectorizes the raster with 4-connectivity,
   producing polygons whose shared edges are pixel-aligned.

3. **`shapely.coverage_simplify` (Shapely 2.1+)** or **`topojson.toposimplify`** —
   simplifies polygon boundaries using the **Visvalingam-Whyatt** algorithm
   *with topology preservation*: shared edges are simplified once and stay
   byte-identical on both adjacent polygons.

You can verify this yourself — the pipeline calls `verify_coverage()` and logs
the result. A "valid" coverage has zero overlaps and zero gaps.

---

## Backend selection guide

| Backend         | Strength                                   | When to use                              |
|-----------------|--------------------------------------------|------------------------------------------|
| `--align sift`  | Always works, no extra deps                | CPU, quick test, low-res inputs          |
| `--align xfeat` | 5× faster than SIFT, CPU-friendly          | CPU-only environments                    |
| `--align lightglue` | 1st-place IMC 2024, best accuracy      | GPU available, want max quality          |
| `--align loftr` | Dense matching on low-texture regions      | Maps with few keypoints (solid colours)  |
| `--seg watershed` | Classical, no GPU deps                   | Quick test, color-coded maps             |
| `--seg kmeans`  | Good for colour-coded maps                 | When region count is unknown             |
| `--seg sam2`    | SOTA promptable segmentation               | Best accuracy, GPU available             |
| `--seg sam_hq`  | Sharper boundaries than SAM 2              | When border crispness matters            |
| `--fuse staple` | Probabilistic consensus, handles quality variance | Multiple images of varying quality |
| `--fuse majority_vote` | Trivial, fast                       | Same-quality images                      |
| `--refine segrefiner` | Diffusion-based boundary refinement | Maximum boundary quality                 |
| `--refine morphological` | Fast OpenCV cleanup              | Quick fix                                |
| `--topo coverage` | shapely 2.1+ coverage_simplify (best)    | Default — guaranteed no gaps/overlaps    |
| `--topo topojson` | Shared-arc TopoJSON simplification      | Smaller SVG file size                    |
| `--topo snap`     | Legacy v1 pairwise snap                 | Backward compatibility                   |

---

## Recommended configurations

### Best accuracy (GPU required)
```bash
python main.py \
  --align lightglue \
  --seg sam2 \
  --fuse staple \
  --refine segrefiner \
  --topo coverage \
  --vector rasterio
```

### Best CPU-only
```bash
python main.py \
  --align xfeat \
  --seg watershed \
  --fuse majority_vote \
  --refine morphological \
  --topo coverage \
  --no-gpu
```

### Quick smoke test
```bash
python main.py --generate-mock
python main.py --align sift --seg watershed --fuse majority_vote --no-gpu
```

---

## Extending the pipeline

Each stage is a pluggable backend implementing a tiny interface:

```python
# Alignment
class MyAligner:
    def align(self, reference_img, target_img) -> np.ndarray: ...

# Segmentation
class MySegmenter:
    def segment(self, aligned_images: list) -> np.ndarray: ...

# Fusion
class MyFuser:
    def fuse(self, per_image_labels: list) -> np.ndarray: ...

# Refinement
class MyRefiner:
    def refine(self, label_map, anchor_image) -> np.ndarray: ...

# Topology
class MyTopology:
    def clean(self, regions: dict) -> dict: ...
```

Add your class to the relevant module's `build_*()` factory and you can select
it via CLI.

---

## License & credits

The pipeline code is MIT-licensed. Underlying models have their own licenses:

- **LightGlue / ALIKED** — Apache-2.0 (Lindenberger et al., ICCV 2023)
- **XFeat** — Apache-2.0 (Potje et al., CVPR 2024)
- **LoFTR** — Apache-2.0 (Sun et al., CVPR 2021)
- **SAM 2 / SAM 2.1** — Apache-2.0 (Meta, 2024)
- **SAM-HQ** — Apache-2.0 (Ke et al., NeurIPS 2023)
- **SegRefiner** — research code (Wang et al., NeurIPS 2023)
- **STAPLE** — MIT (Warfield et al., IEEE TMI 2004)
- **shapely / topojson / rasterio** — BSD-3-Clause

If you use the SAM 2 / SAM-HQ backends in a commercial product, please review
the corresponding model licenses on HuggingFace.

---

## Citation

If this pipeline is useful in your research, please cite the relevant papers
above. The pipeline architecture itself is MIT-licensed and free to use.

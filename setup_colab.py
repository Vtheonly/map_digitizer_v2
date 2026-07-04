"""Google Colab setup script — installs dependencies and downloads checkpoints.

Usage in a Colab cell:
    !python setup_colab.py            # full setup
    !python setup_colab.py --minimal  # only classical backends (no GPU needed)
    !python setup_colab.py --backends lightglue,sam2,segrefiner

After running, you can immediately:
    !python main.py --generate-mock     # create synthetic test maps
    !python main.py                     # run the full pipeline
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import urllib.request


CHECKPOINTS = {
    "sam2.1-hiera-large": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    "sam2.1-hiera-base_plus": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
    "sam-hq-vit-huge": "https://huggingface.co/syscv-community/sam-hq-vit-huge/resolve/main/sam_hq_vit_h.pth",
    "segrefiner-large": "https://github.com/MengyuWang826/SegRefiner/releases/download/v1.0/segrefiner_large.pth",
}


def run(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}\n")
    rc = subprocess.call(cmd, shell=True)
    if check and rc != 0:
        print(f"Command failed with exit code {rc}: {cmd}")
        sys.exit(rc)
    return rc


def pip_install(packages: list[str]) -> None:
    if not packages:
        return
    run(f"pip install --quiet {' '.join(packages)}")


def install_minimal():
    """Install only the classical backends — works on CPU, no model downloads."""
    pip_install([
        "numpy>=1.24", "opencv-contrib-python-headless>=4.8",
        "scipy>=1.10", "scikit-learn>=1.3",
        "shapely>=2.1", "geopandas>=0.14", "topojson>=1.7",
        "rasterio>=1.3", "matplotlib>=3.7", "pillow>=10.0",
        "tqdm>=4.65",
    ])


def install_full():
    """Install everything (GPU recommended)."""
    install_minimal()
    pip_install(["torch>=2.1", "torchvision>=0.16", "transformers>=4.45"])
    # LightGlue from git (needs torch installed first)
    run("pip install --quiet git+https://github.com/cvg/LightGlue.git", check=False)
    # SAM 2 from Facebook's GitHub (NOT a pip package called "sam-2")
    run("pip install --quiet git+https://github.com/facebookresearch/sam2.git", check=False)
    # SAM-HQ
    pip_install(["segment-anything-hq>=0.0.5"])
    # VTracer for smooth SVG
    pip_install(["vtracer>=0.6"])


def install_backends(backends: list[str]):
    """Install only the deps needed for the requested backends."""
    install_minimal()
    needs_torch = any(b in backends for b in ["lightglue", "xfeat", "loftr", "sam2", "sam_hq", "segrefiner"])
    if needs_torch:
        pip_install(["torch>=2.1", "torchvision>=0.16", "transformers>=4.45"])
    if "lightglue" in backends:
        run("pip install --quiet git+https://github.com/cvg/LightGlue.git", check=False)
    if "sam2" in backends:
        # SAM 2 from Facebook's GitHub (NOT a pip package called "sam-2")
        run("pip install --quiet git+https://github.com/facebookresearch/sam2.git", check=False)
    if "sam_hq" in backends:
        pip_install(["segment-anything-hq>=0.0.5"])
    if "loftr" in backends:
        pip_install(["kornia>=0.7"])


def download_checkpoint(name: str, out_dir: str = "checkpoints") -> str:
    url = CHECKPOINTS.get(name)
    if not url:
        print(f"Unknown checkpoint: {name}. Available: {list(CHECKPOINTS)}")
        return ""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.basename(url))
    if os.path.exists(out_path):
        print(f"Already downloaded: {out_path}")
        return out_path
    print(f"Downloading {url} -> {out_path}")
    urllib.request.urlretrieve(url, out_path)
    print(f"  done ({os.path.getsize(out_path)} bytes)")
    return out_path


def main():
    p = argparse.ArgumentParser(description="Map Digitizer v2 — Colab setup helper")
    p.add_argument("--minimal", action="store_true",
                   help="Install only classical backends (no torch, no GPU)")
    p.add_argument("--full", action="store_true",
                   help="Install all SOTA backends + checkpoints")
    p.add_argument("--backends", default="",
                   help="Comma-separated list: lightglue,xfeat,loftr,sam2,sam_hq,segrefiner")
    p.add_argument("--download", default="",
                   help="Comma-separated checkpoint names to download")
    args = p.parse_args()

    print("=" * 60)
    print("Map Digitizer v2 — Setup")
    print("=" * 60)

    if args.full:
        install_full()
        for ckpt in CHECKPOINTS:
            download_checkpoint(ckpt)
    elif args.minimal:
        install_minimal()
        print("Minimal install done. Use --align sift --seg watershed --refine morphological")
    elif args.backends:
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
        install_backends(backends)
        if "sam2" in backends:
            download_checkpoint("sam2.1-hiera-large")
        if "sam_hq" in backends:
            download_checkpoint("sam-hq-vit-huge")
        if "segrefiner" in backends:
            download_checkpoint("segrefiner-large")
    else:
        # Default: minimal + torch + transformers (works on Colab free T4)
        install_minimal()
        pip_install(["torch>=2.1", "torchvision>=0.16", "transformers>=4.45"])

    if args.download:
        for ckpt in args.download.split(","):
            download_checkpoint(ckpt.strip())

    print("\n" + "=" * 60)
    print("Setup complete. Verify with:")
    print("  python main.py --list-backends")
    print("  python main.py --generate-mock   # create test inputs")
    print("  python main.py                   # run the pipeline")
    print("=" * 60)


if __name__ == "__main__":
    main()

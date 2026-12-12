"""Exploratory statistics for SDNET2018.

Computes one row of cheap, interpretable features per 256x256 sub-image
(intensity, contrast, sharpness, edges, texture) plus metadata recovered from
the file name (<parent_image_id>-<tile_index>[_2].jpg).

Usage:
    python eda/sdnet_features.py --data dataset --out eda/outputs
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SURFACES = {"D": "deck", "P": "pavement", "W": "wall"}
FIELDS = [
    "path", "surface", "label", "parent", "tile", "height", "width", "channels",
    "is_grayscale", "mean", "std", "p01", "p99", "entropy", "lap_var",
    "edge_density", "otsu_thr", "dark_frac", "blackhat_mean", "sat_mean",
    "r_mean", "g_mean", "b_mean",
]


def parse_name(path: Path) -> tuple[str, str]:
    stem = path.stem  # e.g. 7140-47_2
    parent, _, tile = stem.partition("-")
    return parent, tile


def describe(path_str: str) -> dict | None:
    path = Path(path_str)
    # cv2.imread fails on non-ASCII Windows paths; decode from bytes instead.
    img = cv2.imdecode(np.fromfile(path_str, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    bgr = img if ch == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    b, g, r = cv2.split(bgr.astype(np.int16))
    is_gray = int(max(np.abs(r - g).max(), np.abs(g - b).max()) <= 2)

    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    prob = hist / hist.sum()
    nz = prob[prob > 0]
    entropy = float(-(nz * np.log2(nz)).sum())

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred, 50, 150)
    otsu_thr, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Black-hat highlights thin dark structures (crack-like) smaller than the kernel.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    parent, tile = parse_name(path)
    return {
        "path": path.as_posix(),
        "surface": SURFACES[path.parent.parent.name],
        "label": "crack" if path.parent.name.startswith("C") else "no_crack",
        "parent": f"{path.parent.parent.name}{parent}",
        "tile": tile,
        "height": h, "width": w, "channels": ch, "is_grayscale": is_gray,
        "mean": float(gray.mean()), "std": float(gray.std()),
        "p01": float(np.percentile(gray, 1)), "p99": float(np.percentile(gray, 99)),
        "entropy": entropy, "lap_var": lap_var,
        "edge_density": float((edges > 0).mean()),
        "otsu_thr": float(otsu_thr), "dark_frac": float((binary == 0).mean()),
        "blackhat_mean": float(blackhat.mean()),
        "sat_mean": float(hsv[..., 1].mean()),
        "r_mean": float(r.mean()), "g_mean": float(g.mean()), "b_mean": float(b.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("eda/outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = sorted(str(p) for p in args.data.glob("*/*/*.jpg"))
    print(f"Found {len(paths)} images")

    rows, failed = [], []
    with ProcessPoolExecutor() as pool:
        for p, row in zip(paths, pool.map(describe, paths, chunksize=256)):
            (rows.append(row) if row else failed.append(p))

    out_csv = args.out / "features.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_csv}; unreadable: {len(failed)}")
    for p in failed:
        print("  unreadable:", p)


if __name__ == "__main__":
    main()

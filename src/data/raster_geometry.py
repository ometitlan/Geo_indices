"""Small raster-footprint helpers shared by the data pipelines."""

from __future__ import annotations

from typing import Tuple

from rasterio.coords import BoundingBox


def chip_bounds(src, row: int, col: int, size: int) -> Tuple[float, float, float, float]:
    """Return the spatial bounds of a square raster window."""
    x0, y0 = src.transform * (col, row)
    x1, y1 = src.transform * (col + size, row + size)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def bounds_area(bounds: BoundingBox) -> float:
    """Return the non-negative area of an axis-aligned bounding box."""
    return max(0.0, bounds.right - bounds.left) * max(0.0, bounds.top - bounds.bottom)


def bounds_intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    """Return the intersection area of two axis-aligned bounding boxes."""
    left = max(a.left, b.left)
    right = min(a.right, b.right)
    bottom = max(a.bottom, b.bottom)
    top = min(a.top, b.top)
    return max(0.0, right - left) * max(0.0, top - bottom)

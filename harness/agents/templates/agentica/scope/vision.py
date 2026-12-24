from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
from PIL import Image

from ...multimodal import grid_to_image

if TYPE_CHECKING:
    from .frame import Frame

ARC3_IMG_START = "<arc3_img_start>"
ARC3_IMG_END = "<arc3_img_end>"
_ARC3_IMG_PAYLOAD_PREFIX = "b64:"
_ALLOWED_DETAILS = {"auto", "low", "high"}


def _coerce_grid(obj: object) -> tuple[tuple[int, ...], ...] | None:
    if hasattr(obj, "grid") and hasattr(obj, "grid_np"):
        frame = obj
        grid = getattr(frame, "grid")
        if isinstance(grid, tuple):
            return grid

    if isinstance(obj, np.ndarray):
        if obj.ndim != 2:
            raise ValueError("Palette-grid numpy input must be 2-dimensional.")
        if not np.issubdtype(obj.dtype, np.integer):
            raise ValueError("Palette-grid numpy input must contain integers in the range 0..15.")
        return tuple(tuple(int(v) for v in row.tolist()) for row in obj)

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        rows = list(obj)
        if not rows:
            raise ValueError("Palette-grid input cannot be empty.")
        normalized: list[tuple[int, ...]] = []
        width: int | None = None
        for row in rows:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
                raise ValueError("Palette-grid input must be a 2D sequence of integer rows.")
            out_row = tuple(int(v) for v in row)
            if width is None:
                width = len(out_row)
                if width == 0:
                    raise ValueError("Palette-grid rows cannot be empty.")
            elif len(out_row) != width:
                raise ValueError("Palette-grid rows must all have the same width.")
            normalized.append(out_row)
        return tuple(normalized)

    return None


def _validate_palette_grid(grid: tuple[tuple[int, ...], ...]) -> None:
    if not grid:
        raise ValueError("Palette-grid input cannot be empty.")
    width = len(grid[0])
    if width == 0:
        raise ValueError("Palette-grid rows cannot be empty.")
    for row in grid:
        if len(row) != width:
            raise ValueError("Palette-grid rows must all have the same width.")
        for value in row:
            if value < 0 or value > 15:
                raise ValueError(
                    f"Palette-grid values must be integers in the range 0..15; got {value!r}."
                )


def get_pil(obj: object, cell_size: int = 4) -> Image.Image:
    """Convert a palette grid or Frame into a Pillow image for further processing.

    This is a processing helper, not a display primitive. Use it when you want to
    manipulate an ARC-style grid as an image in Python before deciding whether to
    show it to the model.

    Supported inputs:
    - Frame: uses the Frame's main grid
    - numpy.ndarray: must be a 2D integer palette grid
    - Sequence[Sequence[int]]: must be a rectangular 2D palette grid
    - PIL.Image.Image: returned as-is

    Palette-grid requirements:
    - must be 2-dimensional
    - values must be integers in the range 0..15
    - rows must all have the same width
    - the grid can be any size; it is not restricted to 64x64

    Rendering size:
    - each palette cell is rendered as a square of `cell_size` pixels
    - default `cell_size=4`
    - for a 64x64 grid, the default output size is 256x256 pixels
    - final output size is `(grid_width * cell_size, grid_height * cell_size)`
    """
    if cell_size <= 0:
        raise ValueError(f"cell_size must be positive; got {cell_size}")

    if isinstance(obj, Image.Image):
        return obj

    grid = _coerce_grid(obj)
    if grid is None:
        raise TypeError(
            "get_pil expected a Frame, PIL.Image.Image, numpy.ndarray, or 2D sequence of palette indices."
        )
    _validate_palette_grid(grid)
    return grid_to_image(grid, cell_size=cell_size)


def _images_dir() -> Path:
    configured = os.environ.get("COMATE_IMAGES_DIR")
    if configured:
        root = Path(configured)
    elif run_dir := os.environ.get("COMATE_RUN_DIR"):
        root = Path(run_dir) / "arc" / "images"
    else:
        root = Path(os.environ.get("COMATE_VISUALIZER_DIR", "visualizer_logs")).resolve().parent / "images"
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _next_image_path() -> Path:
    root = _images_dir()
    game_id = os.environ.get("COMATE_GAME_ID", "arc")
    counter = len(list(root.glob(f"{game_id}_*.png"))) + 1
    return root / f"{game_id}_{counter:04d}.png"


def _emit_arc3_image_marker(path: Path, *, detail: str = "auto") -> str:
    if detail not in _ALLOWED_DETAILS:
        raise ValueError(f"detail must be one of {_ALLOWED_DETAILS}; got {detail!r}")
    payload = json.dumps(
        {"path": str(path.resolve()), "mime": "image/png", "detail": detail},
        separators=(",", ":"),
    )
    encoded = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    return f"{ARC3_IMG_START}{_ARC3_IMG_PAYLOAD_PREFIX}{encoded}{ARC3_IMG_END}"


def show_png(obj: object, cell_size: int = 4, *, detail: str = "auto") -> str:
    """Show a PNG to the model by saving it and emitting an internal image marker.

    This is the only display primitive the model needs to know about.
    Calling `show_png(...)` means: “make this image visible to me in the next model turn.”

    Supported inputs:
    - Frame
    - numpy.ndarray (2D integer palette grid)
    - Sequence[Sequence[int]] (2D integer palette grid)
    - PIL.Image.Image

    Palette-grid requirements:
    - must be 2-dimensional
    - values must be integers in the range 0..15
    - rows must all have the same width
    - the grid can be any size; it is not restricted to 64x64

    Rendering size for palette grids:
    - each palette cell is rendered as a square of `cell_size` pixels
    - default `cell_size=4`
    - for a 64x64 grid, the default output size is 256x256 pixels
    - final output size is `(grid_width * cell_size, grid_height * cell_size)`

    Notes:
    - Use `get_pil(...)` if you want to process an image in Python before showing it.
    - `show_png(...)` is a display request, not just a conversion helper.
    - The returned marker is an internal protocol string; the server replaces it with
      a true multimodal image input before the next provider call, so the model does
      not need to understand the marker format.
    """
    img = get_pil(obj, cell_size=cell_size)
    path = _next_image_path()
    img.save(path, format="PNG", optimize=True)
    marker = _emit_arc3_image_marker(path, detail=detail)
    print(marker)
    return marker


def image_to_data_url(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"

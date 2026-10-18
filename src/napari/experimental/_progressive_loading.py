"""Progressive (chunk-wise) loading for multiscale images.

This module implements progressive loading on top of napari's standard
multiscale ``Image`` layer. A single layer is added to the viewer; its
per-level data objects are :class:`~napari.experimental._virtual_data.VirtualData`
instances that present the full array shape while only keeping the visible,
chunk-aligned region in memory.

A :class:`ProgressiveLoader` watches the camera and dims, and on every view
change it:

1. reads the data level napari selected (respecting
   ``layer.locked_data_level``) and the visible ``corner_pixels``,
2. moves the level's resident interval to cover the view, initializing
   newly exposed regions from a coarser resident level (so the canvas is
   never empty),
3. fetches the missing chunks on a background thread in priority order
   (view-center first in 2D; camera depth/center-line in 3D) — first a
   coarse-to-fine ladder over the levels between the resident coarsest
   and the target, each upsampled into the target's unloaded regions as
   it arrives so the view sharpens progressively, then the target level
   itself — writing each chunk into the virtual data and refreshing the
   layer through napari's normal slicing pipeline.

The lowest-resolution level is kept fully resident (up to a size limit),
which provides instant low-resolution context everywhere, powers layer
thumbnails, and serves as the backdrop source for finer levels.

Use :func:`add_progressive_loading_image` to add a progressively loading
image to a viewer, or :func:`add_progressive_loading_labels` for a labels
layer.

This is experimental: expect breaking changes and rough edges, and please
report issues to https://github.com/napari/napari/issues.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import os
import threading
import time
import weakref
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

# imported at module load: a lazy first-use import inside a fetch pass
# costs seconds of main-thread time under fetch-thread GIL pressure
from napari.experimental._texture_swap import (
    DoubleBufferedImageTexture,
    DoubleBufferedVolumeTexture,
)
from napari.experimental._virtual_data import (
    MultiScaleVirtualData,
    VirtualData,
    chunk_boundaries,
    chunk_shape_for,
)
from napari.layers._scalar_field.scalar_field import (
    _texture_dtype_itemsize_3d,
)
from napari.utils import progress

# Qt imports are deferred so the module can be imported in headless
# environments (no Qt backend) — the tests and pure-data helpers
# (chunk_slices, chunk_priority_*, VirtualData) remain usable.
try:
    from qtpy.QtCore import QCoreApplication, QEvent, QTimer

    # the implementation module, not the public ``napari.qt.threading``
    # re-export: import-linter forbids ``napari.qt`` in import chains
    # reachable from ``napari.components``
    from napari._qt.qthreading import thread_worker
except ImportError:
    QCoreApplication = None  # type: ignore[assignment,misc]
    QEvent = None  # type: ignore[assignment,misc]
    QTimer = None  # type: ignore[assignment,misc]

    def thread_worker(func=None, **kwargs):  # type: ignore[misc]
        """No-op stand-in so ``@thread_worker`` doesn't crash at import."""
        return func if func is not None else lambda f: f


if TYPE_CHECKING:
    import napari

LOGGER = logging.getLogger(__name__)

_LEVEL_SWITCH_OWNER_ATTR = '_napari_progressive_level_switch_owner'
_UPLOAD_BACKPRESSURE_ATTR = '_napari_progressive_upload_backpressure'
_UPLOAD_REPLAY_CURSOR_ATTR = '_napari_progressive_upload_replay_cursor'
_UPLOAD_REPLAY_SCHEDULED_ATTR = '_napari_progressive_upload_replay_scheduled'
_UPLOAD_RECONCILE_SCHEDULED_ATTR = (
    '_napari_progressive_upload_reconcile_scheduled'
)

#: Maximum size of the always-resident coarsest level, in bytes.
DEFAULT_RESIDENT_MAX_BYTES = 256 * 1024**2
#: Maximum size of a single level's resident interval, in bytes.
DEFAULT_INTERVAL_MAX_BYTES = 512 * 1024**2
#: Show a progress bar (activity dock) for fetch passes with at least this
#: many chunks; short interactive passes stay silent.
PROGRESS_MIN_CHUNKS = 16
#: 3D auto level selection coarsens until the viewport tile needs at most
#: this many chunks, so a pass completes in seconds rather than minutes.
#: Sized so the BYTE cap (TILE_MAX_BYTES_3D) is the binding constraint
#: for ordinary chunkings: a 16e6 tile (251^3) of 32^3 chunks is 512
#: chunks; a 33e6 tile (320^3) is 1000. The old default (384) silently
#: vetoed the level the byte cap was tuned to allow — resolution arrived
#: a full level late. The guard still protects against pathological
#: chunkings (deep pyramids with tiny chunks).
DEFAULT_MAX_CHUNKS_PER_PASS = 1024
#: Largest contiguous region prepared for one texture-patch callback. The
#: batch timer alone is not a memory bound: a fast RAM-backed source can
#: collect spatially distant chunks whose union spans a multi-GiB tile.
DEFAULT_PACKED_BATCH_MAX_BYTES = 256 * 1024**2
#: Maximum ratio between a batch's upload box and its completed chunks.
#: This preserves useful GL-call coalescing without re-uploading large gaps.
DEFAULT_PACKED_BATCH_MAX_AMPLIFICATION = 2.0
#: Maximum texture-patch data admitted after one upload-drain notification.
#: One-batch-at-a-time replay is safe but ties throughput to the canvas frame
#: rate (about 8 batches/s through Xpra in the large-volume viewer).  A bounded
#: byte window keeps the queue small while amortizing each Qt/GLIR drain round.
DEFAULT_UPLOAD_REPLAY_WINDOW_BYTES = 256 * 1024**2
#: Screen-space LOD hysteresis.  A coarser level must be comfortably below
#: the pixel-size limit before replacing the current level; zooming in still
#: switches as soon as the current level exceeds the configured limit.
DEFAULT_LOD_HYSTERESIS_FRACTION = 0.2
#: Maximum size of a 3D sub-volume tile, in bytes. Full-tile GPU uploads
#: (pass start/end) block the GUI for roughly size / 125 MB/s on slow GL
#: drivers, so this is deliberately much smaller than the memory budget.
#: Swept on macOS GL-over-Metal: 16e6 (251^3 tiles) vs 33e6 (322^3) gave
#: 2.8x cheaper raycast draws (21.9 vs 61.5 ms/DRAW) and ~400ms vs
#: ~700ms typical interaction stalls, at the cost of a wider tile-shape
#: vocabulary (covered by the texture pool).
DEFAULT_TILE_MAX_BYTES_3D = int(16e6)
#: Largest world extent (per axis) that vispy's float32 render path keeps
#: pixel-accurate; measured — vanilla 3D rendering goes blank at/beyond
#: 2**22, so deep pyramids without an explicit scale are downscaled to
#: keep the largest axis under this.
FLOAT32_EXTENT_LIMIT = 2**21


# ---------- chunk geometry ----------


def chunk_slices(data, interval: tuple | None = None) -> list[list[slice]]:
    """Per-dimension lists of chunk slices, optionally clipped to a region.

    Parameters
    ----------
    data : VirtualData or array-like
        Object whose chunk grid should be enumerated.
    interval : tuple of (min_coord, max_coord), optional
        Half-open bounds per dimension. Only chunks intersecting the
        interval are returned.

    Returns
    -------
    list of list of slice
        For each dimension, the slices of every chunk along it. The full
        set of chunk keys is the cartesian product across dimensions.

    """
    if isinstance(data, VirtualData):
        boundaries = data._boundaries
    else:
        boundaries = chunk_boundaries(data)

    result: list[list[slice]] = []
    for dim, bounds in enumerate(boundaries):
        starts, stops = bounds[:-1], bounds[1:]
        if interval is not None:
            min_c = int(interval[0][dim])
            max_c = int(interval[1][dim])
            first = int(np.searchsorted(stops, min_c, side='right'))
            last = int(np.searchsorted(starts, max_c, side='left'))
            starts, stops = starts[first:last], stops[first:last]
        result.append(
            [
                slice(int(start), int(stop))
                for start, stop in zip(starts, stops, strict=True)
            ],
        )
    return result


def get_chunk_center(chunk_key: tuple[slice, ...]) -> np.ndarray:
    """Return the center coordinate of a tuple-of-slices chunk key."""
    return np.array([(sl.start + sl.stop) * 0.5 for sl in chunk_key])


def visual_depth(points, camera) -> np.ndarray:
    """Compute visual depth from camera position to a(n array of) point(s).

    Parameters
    ----------
    points : (N, D) array of float
        An array of N points. This can be one point or many thanks to NumPy
        broadcasting.
    camera : napari.components.Camera
        A camera model specifying a view direction and a center or focus
        point.

    Returns
    -------
    projected_length : (N,) array of float
        Position of the points along the view vector of the camera. These
        can be negative (in front of the center) or positive (behind the
        center).

    """
    view_direction = camera.view_direction
    points_relative_to_camera = points - camera.center
    projected_length = points_relative_to_camera @ view_direction
    return projected_length


def distance_from_camera_center_line(points, camera) -> np.ndarray:
    """Compute distance from a point or array of points to camera center line.

    This is the line aligned to the camera view direction and passing
    through the camera's center point.

    Parameters
    ----------
    points : (N, D) array of float
        An array of N points. This can be one point or many thanks to NumPy
        broadcasting.
    camera : napari.components.Camera
        A camera model specifying a view direction and a center or focus
        point.

    Returns
    -------
    distances : (N,) array of float
        Distances from points to the center line of the camera.

    """
    view_direction = camera.view_direction
    projected_length = visual_depth(points, camera)
    projected = view_direction * np.reshape(projected_length, (-1, 1))
    points_relative_to_camera = points - camera.center
    distances = np.linalg.norm(projected - points_relative_to_camera, axis=-1)
    return distances


def _chunk_keys_product(
    chunk_keys: list[list[slice]],
) -> list[tuple[slice, ...]]:
    return list(itertools.product(*chunk_keys))


def chunk_priority_2D(
    chunk_keys: list[list[slice]],
    min_coord,
    max_coord,
) -> list[tuple[slice, ...]]:
    """Order chunk keys by distance from the center of the view.

    Parameters
    ----------
    chunk_keys : list of list of slice
        Per-dimension chunk slices (see :func:`chunk_slices`).
    min_coord, max_coord : sequence of int
        The visible interval in this level's coordinates.

    Returns
    -------
    list of tuple of slice
        Chunk keys sorted with the most central chunks first.

    """
    view_center = (np.asarray(min_coord) + np.asarray(max_coord)) / 2
    keys = _chunk_keys_product(chunk_keys)
    centers = np.array([get_chunk_center(key) for key in keys])
    if centers.size == 0:
        return []
    distances = np.linalg.norm(centers - view_center, axis=1)
    return [keys[i] for i in np.argsort(distances, kind='stable')]


def chunk_priority_3D(
    chunk_keys: list[list[slice]],
    min_coord,
    max_coord,
    camera_center,
    view_direction,
    center_line_weight: float = 0.5,
) -> list[tuple[slice, ...]]:
    """Order chunk keys front-to-back for 3D rendering.

    Chunks are ordered primarily by depth along the camera's view
    direction — with napari's orthographic camera, the chunk closest to
    the viewer loads first — with the distance from the camera's center
    line as a (down-weighted) secondary term so on-axis chunks lead at
    equal depth.

    Parameters
    ----------
    chunk_keys : list of list of slice
        Per-dimension chunk slices (see :func:`chunk_slices`).
    min_coord, max_coord : sequence of int
        The visible interval in this level's coordinates.
    camera_center : sequence of float
        Camera center in this level's coordinates (displayed dimensions,
        i.e. the last 3 dimensions of the chunk keys).
    view_direction : sequence of float
        Camera view direction (3-vector over the displayed dimensions).
    center_line_weight : float
        Weight of the center-line distance term relative to depth (both
        are in this level's data units).

    Returns
    -------
    list of tuple of slice
        Chunk keys sorted from highest to lowest priority.

    Notes
    -----
    The camera state is sanitized: a degenerate (zero/non-finite) view
    direction, a non-finite camera center/zoom, or values so large that
    the arithmetic overflows — all of which can occur before the 3D
    camera is fully initialized — fall back to plain
    view-center-distance ordering instead of producing NaN priorities.

    """
    keys = _chunk_keys_product(chunk_keys)
    if not keys:
        return []
    centers = np.array([get_chunk_center(key)[-3:] for key in keys])

    view_center = (
        (np.asarray(min_coord, dtype=float) + np.asarray(max_coord)) / 2
    )[-3:]
    center_view_dist = np.linalg.norm(centers - view_center, axis=-1)

    camera_center = np.asarray(camera_center, dtype=float)[-3:]
    view_direction = np.asarray(view_direction, dtype=float)[-3:]
    direction_norm = (
        float(np.linalg.norm(view_direction))
        if np.all(np.isfinite(view_direction))
        else 0.0
    )
    priority = None
    if (
        camera_center.shape == (3,)
        and np.all(np.isfinite(camera_center))
        and direction_norm >= 1e-12
    ):
        view_direction = view_direction / direction_norm
        # Large-magnitude (but finite) camera coordinates can overflow
        # the arithmetic below; compute silently and validate the result.
        with np.errstate(all='ignore'):
            relative = centers - camera_center
            depth = relative @ view_direction
            projected = view_direction * depth[:, np.newaxis]
            center_line_dist = np.linalg.norm(projected - relative, axis=-1)
            candidate = depth + center_line_weight * center_line_dist
        if np.all(np.isfinite(candidate)):
            priority = candidate
    if priority is None:
        # Camera not (yet) in a usable 3D state: order by view center only.
        priority = center_view_dist
    return [keys[i] for i in np.argsort(priority, kind='stable')]


def _chunk_id(chunk_key: tuple[slice, ...]) -> tuple[tuple[int, int], ...]:
    """Hashable identifier for a chunk key."""
    return tuple((int(sl.start), int(sl.stop)) for sl in chunk_key)


def _apply_chunk(vdata: VirtualData, chunk_key, chunk) -> None:
    """Write a fetched chunk into *vdata* and record its provenance."""
    chunk = np.asarray(chunk)
    with vdata.lock:
        # Keep set_offset's general clipping semantics, but never publish a
        # clipped/failed write as a complete resident chunk. The outer RLock
        # prevents retile from separating this write from its bookkeeping.
        vdata.set_offset(chunk_key, chunk)
        cid = _chunk_id(chunk_key)
        if (
            vdata._min_coord is None
            or len(cid) != vdata.ndim
            or chunk.shape != tuple(stop - start for start, stop in cid)
        ):
            return
        for axis, (start, stop) in enumerate(cid):
            if not vdata._min_coord[axis] <= start < stop <= vdata._max_coord[axis]:
                return
            bounds = vdata._boundaries[axis]
            index = int(np.searchsorted(bounds, start))
            if (
                index >= len(bounds) - 1
                or bounds[index] != start
                or bounds[index + 1] != stop
            ):
                return
        vdata.loaded_chunks.add(cid)
        vdata.chunk_source[cid] = vdata.scale_level


def _pack_upload_block(vdata: VirtualData, keys) -> tuple | None:
    """Contiguous copy of the union region of ``keys`` (worker thread).

    Returns ``(low, high, block)`` in absolute coordinates, or ``None``
    when the region is outside the resident interval.
    """
    ndim = vdata.ndim
    low = [min(int(k[d].start) for k in keys) for d in range(ndim)]
    high = [max(int(k[d].stop) for k in keys) for d in range(ndim)]
    with vdata.lock:
        if vdata._min_coord is None:
            return None
        low = [
            max(lo, mn) for lo, mn in zip(low, vdata._min_coord, strict=True)
        ]
        high = [
            min(hi, mx) for hi, mx in zip(high, vdata._max_coord, strict=True)
        ]
        if any(hi <= lo for lo, hi in zip(low, high, strict=True)):
            return None
        source = tuple(
            slice(lo - mn, hi - mn)
            for lo, hi, mn in zip(low, high, vdata._min_coord, strict=True)
        )
        block = np.ascontiguousarray(vdata.hyperslice[source])
    return low, high, block


def _tile_extent_3d_for(dtype: np.dtype, interval_max_bytes: int) -> int:
    """Per-axis extent of 3D sub-volume tiles (isotropic fallback).

    The largest cube that fits the interval memory budget, further
    bounded by the GL 3D texture size limit when available.
    Used as the cap when no per-level shape is known.
    """
    extent = int((interval_max_bytes / np.dtype(dtype).itemsize) ** (1 / 3))
    try:
        from napari._vispy.utils.gl import get_max_texture_sizes

        _, max_3d = get_max_texture_sizes()
        if max_3d is not None:
            extent = min(extent, int(max_3d))
    except Exception:  # pragma: no cover - no GL context  # noqa: BLE001
        pass
    return max(extent, 32)


def _anisotropic_tile_extent(
    shape: np.ndarray,
    max_bytes: int,
    itemsize: int,
    gl_max: int | None = None,
) -> np.ndarray:
    """Compute a per-axis tile extent that fits the byte budget.

    Axes whose full size already fits are kept whole; the remaining
    budget is distributed to the larger axes so anisotropic data
    (e.g. Z=42, Y=304, X=657) uses the budget efficiently instead
    of being capped to a uniform cube.
    """
    shape = np.asarray(shape, dtype=np.int64)
    tile = shape.copy()
    if gl_max is not None:
        tile = np.minimum(tile, gl_max)
    max_elements = max(max_bytes // max(itemsize, 1), 1)
    if int(np.prod(tile, dtype=np.int64)) <= max_elements:
        return np.maximum(tile, 1)

    # Water-fill the large axes: find the largest shared cap such that
    # product(min(shape, cap)) fits.  This keeps genuinely small axes
    # whole (for 0813c, Z=109) and spends the remaining budget on XY.
    # The previous proportional shrink reduced Z together with XY, so
    # automatic level selection rejected a tile that the anisotropic
    # renderer could in fact cover and switched resolution about 2-4x
    # too late.
    low, high = 1, int(np.max(tile))
    best = np.ones_like(tile)
    while low <= high:
        cap = (low + high) // 2
        candidate = np.minimum(tile, cap)
        if int(np.prod(candidate, dtype=np.int64)) <= max_elements:
            best = candidate
            low = cap + 1
        else:
            high = cap - 1
    return np.maximum(best, 1)


# ---------- background fetching ----------


def _key_nbytes(chunk_key: tuple[slice, ...], itemsize: int) -> int:
    """Size in bytes of the data selected by a concrete chunk key."""
    n = int(itemsize)
    for s in chunk_key:
        n *= max(0, int(s.stop) - int(s.start))
    return n


def _batch_union_nbytes(keys, itemsize: int) -> int:
    """Bytes in the axis-aligned union box of chunk *keys*."""
    if not keys:
        return 0
    ndim = len(keys[0])
    extent = [
        max(int(key[d].stop) for key in keys)
        - min(int(key[d].start) for key in keys)
        for d in range(ndim)
    ]
    return int(np.prod(extent, dtype=np.int64)) * int(itemsize)


def _batch_would_overpack(
    batch,
    chunk_key,
    itemsize: int,
    max_bytes: int,
    max_amplification: float,
) -> bool:
    """Whether adding *chunk_key* would make one upload block wasteful."""
    if not batch:
        return False
    candidate = [*batch, chunk_key]
    union_bytes = _batch_union_nbytes(candidate, itemsize)
    useful_bytes = sum(_key_nbytes(key, itemsize) for key in candidate)
    return union_bytes > max_bytes or union_bytes > (
        max_amplification * useful_bytes
    )


def _batch_upload_nbytes(vdata: VirtualData, batch) -> int:
    """Estimate texture bytes produced by a fetched chunk batch."""
    block = None
    if isinstance(batch, tuple):
        batch, block = batch
    if block is not None:
        # ``_pack_upload_block`` returns ``(low, high, ndarray)`` so the
        # absolute texture offset travels with the contiguous pixel data.
        return int(block[2].nbytes)
    itemsize = int(np.dtype(vdata.dtype).itemsize)
    return sum(_key_nbytes(key, itemsize) for key in batch)


def _oriented_camera_half_extent(
    view_direction,
    up_direction,
    half_screen_world,
    layer_scale,
    depth_fraction: float = 0.3,
) -> np.ndarray:
    """Axis-aligned data extent of an orthographic camera box.

    The screen square is spanned by the camera's right and up vectors; a
    smaller depth component keeps the streamed volume bounded.  Taking the
    absolute vector sum gives the exact AABB of that oriented box for layers
    whose world transform is scale-only (the common large-TIFF case).
    """
    view = np.asarray(view_direction, dtype=float)[-3:]
    up = np.asarray(up_direction, dtype=float)[-3:]
    scale = np.asarray(layer_scale, dtype=float)[-3:]
    screen = np.asarray(half_screen_world, dtype=float)
    if screen.ndim == 0:
        half_height = half_width = float(screen)
    else:
        half_height, half_width = (float(v) for v in screen[-2:])
    fallback = np.full(3, max(half_height, half_width)) / np.maximum(
        scale, 1e-12
    )
    if (
        view.shape != (3,)
        or up.shape != (3,)
        or not np.all(np.isfinite(view))
        or not np.all(np.isfinite(up))
    ):
        return fallback
    view_norm = np.linalg.norm(view)
    if view_norm < 1e-12:
        return fallback
    view = view / view_norm
    right = np.cross(view, up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-12:
        return fallback
    right = right / right_norm
    up = np.cross(right, view)
    up /= np.maximum(np.linalg.norm(up), 1e-12)
    half_world = (
        half_width * np.abs(right)
        + half_height * np.abs(up)
        + float(depth_fraction)
        * max(half_height, half_width)
        * np.abs(view)
    )
    return half_world / np.maximum(scale, 1e-12)


def _canvas_pixel_metrics(viewer) -> tuple[np.ndarray, np.ndarray, float]:
    """Return logical ``(h, w)``, physical ``(h, w)`` and pixel ratio."""
    logical = np.asarray(viewer.canvas.size, dtype=float)[-2:]
    physical = np.array(logical, copy=True)
    with contextlib.suppress(AttributeError, RuntimeError, TypeError):
        canvas = viewer.window._qt_viewer.canvas._scene_canvas
        # Vispy follows width, height; napari's model follows NumPy h, w.
        candidate = np.asarray(canvas.physical_size, dtype=float)[-2:][::-1]
        if np.all(np.isfinite(candidate)) and np.all(candidate > 0):
            physical = candidate
    ratio = physical / np.maximum(logical, 1.0)
    finite = ratio[np.isfinite(ratio) & (ratio > 0)]
    pixel_ratio = float(np.max(finite)) if finite.size else 1.0
    return logical, physical, pixel_ratio


def _camera_screen_basis(view_direction, up_direction):
    """Return normalized ``(right, up, view)`` vectors, or ``None``."""
    view = np.asarray(view_direction, dtype=float)[-3:]
    up = np.asarray(up_direction, dtype=float)[-3:]
    if view.shape != (3,) or up.shape != (3,):
        return None
    if not np.all(np.isfinite(view)) or not np.all(np.isfinite(up)):
        return None
    view_norm = np.linalg.norm(view)
    if view_norm < 1e-12:
        return None
    view = view / view_norm
    right = np.cross(view, up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-12:
        return None
    right = right / right_norm
    up = np.cross(right, view)
    up /= np.maximum(np.linalg.norm(up), 1e-12)
    return right, up, view


class _FetchRateLimiter:
    """Gate and pace fetch throughput across all fetch workers.

    ``acquire(nbytes)`` blocks the calling *worker* thread, first while
    the limiter is paused (interaction hold), then — when a
    bytes-per-second rate is configured — until issuing a fetch of that
    size keeps the average rate within budget (leaky bucket). Pacing on
    the worker side bounds every downstream cost of chunk delivery:
    GIL pressure from fetch compute, slice/refresh event cascades, and
    GPU upload traffic.

    ``pause()``/``resume()`` suspend fetching entirely while the user
    interacts. ``cancel()`` wakes all sleeping workers immediately so a
    cancelled pass can wind down without waiting out its delays.
    """

    def __init__(self, bytes_per_second: float | None = None):
        self.bytes_per_second = (
            float(bytes_per_second) if bytes_per_second else None
        )
        self._lock = threading.Lock()
        self._next_free = time.monotonic()
        self._cancelled = threading.Event()
        self._go = threading.Event()
        self._go.set()

    def acquire(self, nbytes: int) -> None:
        while not self._go.wait(timeout=1.0):  # paused
            if self._cancelled.is_set():
                return
        if self.bytes_per_second is None or self._cancelled.is_set():
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_free)
            self._next_free = start + nbytes / self.bytes_per_second
        delay = start - time.monotonic()
        if delay > 0:
            self._cancelled.wait(delay)

    def pause(self) -> None:
        self._go.clear()

    def resume(self) -> None:
        self._go.set()

    def cancel(self) -> None:
        self._cancelled.set()
        self._go.set()  # wake paused workers; cancelled passes must exit


@thread_worker
def _fetch_chunks(
    array,
    chunk_queue: list[tuple[slice, ...]],
    num_workers: int = 1,
    apply=None,
    batch_seconds: float = 0.05,
    batch_max_bytes: int = DEFAULT_PACKED_BATCH_MAX_BYTES,
    batch_max_amplification: float = DEFAULT_PACKED_BATCH_MAX_AMPLIFICATION,
    pack=None,
    limiter: _FetchRateLimiter | None = None,
    is_loaded=None,
):
    """Fetch chunks from ``array``, yielding batches of completed keys.

    ``apply(chunk_key, ndarray)`` is called on the *worker* thread for
    every fetched chunk — typically ``VirtualData.set_offset``, which is
    lock-guarded numpy work that has no reason to occupy the GUI thread.
    Completed chunk keys are then yielded to the main thread in batches
    (at most one signal per ``batch_seconds``), so chunk bursts do not
    flood the Qt event loop with per-chunk signal dispatches.

    Yields lists of chunk keys (or ``pack(keys)`` when ``pack`` is
    given — e.g. to precompute a contiguous upload block on the worker
    rather than the GUI thread). With ``num_workers > 1``, chunks are
    fetched by a small thread pool (useful for GIL-releasing compute
    like numba and for remote IO); a bounded in-flight window keeps
    completion order close to the priority order of ``chunk_queue``.
    ``is_loaded(key)`` can skip the source read and ``apply`` for a cached
    CPU chunk; it still passes through pacing, packing, and delivery.
    """
    itemsize = np.dtype(array.dtype).itemsize

    def fetch(chunk_key):
        if limiter is not None:
            # paces the worker BEFORE the fetch, so compute, delivery
            # and GPU upload all follow the configured byte rate
            limiter.acquire(_key_nbytes(chunk_key, itemsize))
        start = time.monotonic()
        # CPU residency does not imply residency in a newly allocated GPU
        # target. Cached chunks still need packing/upload, but not another
        # source read or copy into the VirtualData interval.
        if is_loaded is None or not is_loaded(chunk_key):
            chunk = np.asarray(array[chunk_key])
            if apply is not None:
                apply(chunk_key, chunk)
        LOGGER.debug(
            'fetched chunk %s in %.3fs',
            chunk_key,
            time.monotonic() - start,
        )
        return chunk_key

    def emit(batch):
        return pack(batch) if pack is not None else batch

    def split_before(batch, chunk_key) -> bool:
        return pack is not None and _batch_would_overpack(
            batch,
            chunk_key,
            itemsize,
            batch_max_bytes,
            batch_max_amplification,
        )

    if num_workers <= 1 or len(chunk_queue) <= 1:
        batch: list = []
        last_yield = time.monotonic()
        for chunk_key in chunk_queue:
            fetched = fetch(chunk_key)
            if split_before(batch, fetched):
                yield emit(batch)
                batch = []
                last_yield = time.monotonic()
            batch.append(fetched)
            now = time.monotonic()
            if now - last_yield >= batch_seconds:
                last_yield = now
                yield emit(batch)
                batch = []
        if batch:
            yield emit(batch)
        return

    pool = ThreadPoolExecutor(max_workers=num_workers)
    pending = iter(chunk_queue)
    in_flight = {
        pool.submit(fetch, chunk_key): chunk_key
        for chunk_key in itertools.islice(pending, num_workers)
    }
    batch = []
    last_yield = time.monotonic()
    try:
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                in_flight.pop(future)
                next_key = next(pending, None)
                if next_key is not None:
                    try:
                        in_flight[pool.submit(fetch, next_key)] = next_key
                    except RuntimeError:  # pool/interpreter shutting down
                        pending = iter(())
                fetched = future.result()
                if split_before(batch, fetched):
                    yield emit(batch)
                    batch = []
                    last_yield = time.monotonic()
                batch.append(fetched)
            now = time.monotonic()
            if batch and (now - last_yield >= batch_seconds):
                last_yield = now
                yield emit(batch)
                batch = []
        if batch:
            yield emit(batch)
    finally:
        # don't block cancellation on fetches that haven't started
        pool.shutdown(wait=False, cancel_futures=True)


class ProgressiveLoader:
    """Stream visible chunks into a multiscale image layer.

    Connects to the viewer's camera and dims events and keeps the layer's
    per-level :class:`VirtualData` intervals in sync with the visible
    region, fetching missing chunks on a background thread in priority
    order. Respects ``layer.locked_data_level`` (the resolution selector in
    the layer controls) because it always loads the level napari selected
    for rendering.

    Normally constructed by :func:`add_progressive_loading_image`; the
    instance is stored in ``layer.metadata['progressive_loader']``.

    Parameters
    ----------
    viewer : napari.Viewer
        The viewer the layer belongs to.
    layer : napari.layers.Image
        A multiscale image layer whose levels are ``VirtualData`` objects.
    data : MultiScaleVirtualData
        The coordinating multiscale wrapper for the layer's levels.
    debounce_ms : int
        Debounce interval for camera/dims events.
    refresh_interval_s : float
        Minimum time between layer refreshes while chunks stream in. The
        effective interval adapts upward when refreshes are expensive
        (e.g. full 3D texture uploads).
    resident_max_bytes : int
        Keep the coarsest level fully in memory if it is at most this big.
    interval_max_bytes : int
        Upper bound for a single level's resident interval.
    auto_level_3d : bool
        In 3D, automatically select the data level from the camera zoom
        (napari itself always renders the coarsest level in 3D). The level
        is driven through the layer's internal level lock without emitting
        events, so the resolution selector still reads "Auto"; choosing an
        explicit level in the selector suspends automatic selection until
        it is set back to "Auto". Levels too large for
        ``interval_max_bytes`` are skipped in favor of coarser ones.
    max_pixel_size_3d : float
        In 3D auto mode, target the coarsest level whose voxels project
        to at most this many screen pixels. Lower values choose finer
        (more expensive) levels sooner when zooming in.
    fetch_workers : int, optional
        Number of threads fetching chunks concurrently within a pass
        (default: up to 4, leaving at least two cores for the GUI).
        Completion order stays close to priority order. Raise this for
        high-latency remote data; lower it (or pace the store, see
        ``GenerativeZarrStore.cpu_relief``) for compute-bound sources.
    max_chunks_per_pass : int
        3D auto level selection coarsens until the viewport tile needs
        at most this many chunks, keeping pass duration reasonable.
    texture_patching : bool
        In 3D, write arriving chunks directly into the existing GPU
        texture (a partial glTexSubImage3D upload) instead of re-slicing
        and re-uploading the whole tile per refresh. The normal slicing
        pipeline still reconciles periodically and at the end of each
        pass. Greatly reduces main-thread blocking for large tiles.
    tile_max_bytes_3d : int
        Upper bound for a 3D sub-volume tile. Each pass performs a full
        tile GPU upload at its boundaries, which blocks the GUI roughly
        in proportion to this size; raise it on fast GPUs for larger
        high-resolution tiles.
    max_bytes_per_second : float, optional
        Rate-limit chunk loading to this many bytes per second (shared
        across all fetch workers). Pacing happens on the worker threads
        before each fetch, so it bounds every per-chunk cost in one
        knob: fetch compute (GIL pressure), slice/refresh event
        cascades, and GPU upload traffic. Loading takes proportionally
        longer; interaction stays smooth. ``None`` (default) is
        unlimited.
    interaction_hold : bool
        Suspend all streaming work while the user interacts (camera
        motion, slider scrubbing): fetch workers pause, arriving chunk
        batches are buffered instead of patched, throttled refreshes
        are deferred, and metered GLIR texture uploads hold. Everything
        resumes when interaction settles (the debounced check). This
        keeps interaction frames free of upload work, slice-completion
        event cascades, and fetch-thread GIL pressure.
    coarse_first : bool
        Resolve a fresh view coarse-to-fine: before fetching the target
        level, fetch the (few, cheap) missing chunks of every level
        between the resident coarsest and the target, coarsest first,
        upsampling each into the target's unloaded regions as it
        arrives. The view sharpens through the intermediate resolutions
        while the (possibly slow, e.g. remote) target level streams,
        instead of jumping straight from the coarsest backdrop to the
        target. Chunk counts shrink geometrically with coarseness, so
        the ladder adds roughly 1/3 extra fetch volume in 2D and 1/7
        in 3D.
    interactive_step_rate : float
        Multiply the volume raycast step size by this factor while the
        user interacts, restoring full quality when interaction
        settles (interactive level-of-detail, as in ParaView/Slicer).
        Raycast cost scales inversely with step size, so 2.0 means
        roughly 2x cheaper GPU frames during drags. 1.0 (or 0)
        disables.

    """

    def __init__(
        self,
        viewer: napari.Viewer,
        layer,
        data: MultiScaleVirtualData,
        *,
        debounce_ms: int = 100,
        refresh_interval_s: float = 0.03,
        resident_max_bytes: int = DEFAULT_RESIDENT_MAX_BYTES,
        interval_max_bytes: int = DEFAULT_INTERVAL_MAX_BYTES,
        auto_level_3d: bool = True,
        max_pixel_size_3d: float = 2.0,
        fetch_workers: int | None = None,
        max_chunks_per_pass: int = DEFAULT_MAX_CHUNKS_PER_PASS,
        texture_patching: bool = True,
        tile_max_bytes_3d: int = DEFAULT_TILE_MAX_BYTES_3D,
        max_bytes_per_second: float | None = None,
        interaction_hold: bool = True,
        interactive_step_rate: float = 4.0,
        coarse_first: bool = True,
        synchronize_z: bool = True,
    ):
        self._viewer = viewer
        self._layer = layer
        self._data = data
        self._coarse_first = bool(coarse_first)
        self._synchronize_z = bool(synchronize_z)
        layer._progressive_full_depth_axis = (
            layer.ndim - 3 if synchronize_z and layer.ndim >= 3 else None
        )
        # (level, chunk queue) fetch stages of the active pass, coarse
        # to fine, the target level last; _stage_index is the running one
        self._stages: list[tuple[int, list]] = []
        self._stage_index = 0
        self._refresh_interval_s = refresh_interval_s
        self._interval_max_bytes = interval_max_bytes
        self._auto_level_3d = auto_level_3d
        self._max_pixel_size_3d = float(max_pixel_size_3d)
        self._lod_hysteresis_fraction = DEFAULT_LOD_HYSTERESIS_FRACTION
        self._last_lod_diagnostic: dict[str, object] = {}
        self._max_chunks_per_pass = max(int(max_chunks_per_pass), 1)
        self._texture_patching = texture_patching
        self._texture_patches = 0
        self._pass_all_patched = False
        self._needs_final_reconcile = False
        self._last_node_update = 0.0
        env_workers = os.environ.get('NAPARI_PROGRESSIVE_FETCH_WORKERS')
        if env_workers:
            fetch_workers = int(env_workers)
        if fetch_workers is None:
            # leave cores for the GUI event loop: saturating every core
            # with chunk fetches makes the UI unresponsive on CPU-bound
            # (e.g. generative) stores
            try:
                n_cpus = len(os.sched_getaffinity(0))
            except AttributeError:  # pragma: no cover - macOS/Windows
                n_cpus = os.cpu_count() or 3
            fetch_workers = min(4, n_cpus - 2)
        self._fetch_workers = max(int(fetch_workers), 1)
        self._max_bytes_per_second = (
            float(max_bytes_per_second) if max_bytes_per_second else None
        )
        self._limiter: _FetchRateLimiter | None = None
        self._resident_limiter: _FetchRateLimiter | None = None
        self._interaction_hold = bool(interaction_hold)
        self._double_buffer = True
        self._dbuf = None
        self._interactive_step_rate = (
            float(interactive_step_rate)
            if interactive_step_rate and float(interactive_step_rate) > 1.0
            else None
        )
        # (weakref to volume node, saved relative_step_size) while the
        # interactive quality reduction is applied
        self._saved_step: tuple | None = None
        # interaction hold: extended by every camera/scrub event, ended
        # by the debounced _check once interaction settles
        self._hold_until = 0.0
        self._hold_s = max(0.15, 1.5 * debounce_ms / 1000.0)
        # A large 3D level switch can synchronously prepare several GiB of
        # interval data before Qt can process the next wheel event. Require a
        # longer quiet period than the ordinary fetch debounce so a gesture
        # selects one final level instead of committing an intermediate one.
        self._level_switch_quiet_s = max(0.5, 4 * debounce_ms / 1000.0)
        self._level_switch_quiet_until = 0.0
        self._held_batches: list[tuple] = []
        self._last_step_change_time = 0.0
        self._step_change_min_interval = 0.2
        self._held_refresh = False
        # Level we set through layer._locked_data_level for 3D auto mode
        # (None when we are not driving the level).
        self._auto_locked: int | None = None
        # Auto-level requests are serialized across the viewer. A request
        # arriving while another large 3D texture is still staging only
        # replaces this latest-wins target; it never starts another upload.
        self._pending_auto_level: int | None = None
        self._level_switch_claimed = False
        self._level_switch_staged = False
        self._upload_held_batches: list[tuple] = []
        self._progressive_present_retry_scheduled = False
        self._resize_pending = False
        self._camera_retile_pending = False
        # True while the user has pinned an explicit level in the
        # resolution selector; suspends 3D auto level selection.
        self._user_locked = layer.locked_data_level is not None
        self._closed = False
        self._layer_bbox_provider_3d = weakref.WeakMethod(
            self._draw_bbox_level0
        )

        self._worker = None
        self._generation = 0
        self._active: tuple | None = None
        self._active_progressive_texture = None
        self._chunks_done = 0
        self._chunks_total = 0
        self._last_refresh = 0.0
        self._last_refresh_duration = 0.0
        self._pbar = None
        self._resident_pbar = None
        # (experimental.async_, slicer._force_sync) as they were before
        # this layer switched the viewer to async slicing; restored by
        # close(). Set by _attach_progressive_loader.
        self._slicing_restore: tuple[bool, bool] | None = None
        # napari's Qt progress bar calls QApplication.processEvents() on
        # every update, which re-enters event handling *inside* the
        # caller; chunk handlers therefore only accumulate counts here
        # and a timer flushes them from the top of the event loop
        # (see _advance_progress/_flush_progress)
        self._pbar_pending = 0
        self._resident_pbar_pending = 0
        self._pbar_flushing = False
        self._pbar_scheduled = False
        self._pbar_last_flush = 0.0
        self._backdrop_pending = False
        # (level, min, max) of the last synchronous 2D backdrop, whose
        # patches left the GPU texture equal to the hyperslice; lets the
        # matching fetch pass skip its pass-start full-tile upload
        self._synced_backdrop_key: tuple | None = None

        self._resident_worker = None
        self._repair_worker = None
        # a repair was requested while one was running: chain a
        # follow-up over the (possibly moved) region when it finishes
        self._repair_again = False
        self._debug_overlay = None
        self._chunk_warned = False
        self._resident_level = len(data) - 1
        self._resident_max_bytes = resident_max_bytes
        self._resident_disabled = False
        self._last_clamp_message: str | None = None

        # QTimer-based debounce: continuous camera motion only triggers a
        # fetch pass once interaction settles.  Using QTimer keeps the
        # callback on the main thread (psygnal's debounced fires from a
        # threading.Timer, which crashes PySide6 when it touches Qt
        # objects).
        self._debounce_timer = QTimer()
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(debounce_ms)
        self._debounce_timer.timeout.connect(self._check)
        self._level_retry_timer = QTimer()
        self._level_retry_timer.setSingleShot(True)
        self._level_retry_timer.setInterval(0)
        self._level_retry_timer.timeout.connect(self._check)
        self._progressive_present_timer = QTimer()
        self._progressive_present_timer.setSingleShot(True)
        self._progressive_present_timer.setInterval(16)
        self._progressive_present_timer.timeout.connect(
            self._retry_progressive_present
        )

        def _debounced_check(event=None):
            self._debounce_timer.start()

        _debounced_check.cancel = self._debounce_timer.stop
        self._debounced_check = _debounced_check
        self._connections = [
            # fast (non-debounced) path: suspend streaming work the
            # moment interaction starts, so drag frames stay free of
            # uploads, slice cascades and fetch GIL pressure
            (viewer.scene.camera.events, self._on_interaction),
            (viewer.dims.events.current_step, self._on_dims_step_change),
            (viewer.scene.camera.events, self._debounced_check),
            (viewer.dims.events.current_step, self._debounced_check),
            # fast path first: cap the crop to the driver's 3D texture
            # limit before anything re-slices for the new display mode,
            # so no oversized volume upload is ever attempted
            (viewer.dims.events.ndisplay, self._on_ndisplay_change),
            (viewer.dims.events.ndisplay, self._debounced_check),
            (layer.events.locked_data_level, self._debounced_check),
            # the locked_data_level event only fires for user/API writes
            # (3D auto mode bypasses the setter), so it reliably tells us
            # whether the user has pinned a level
            (layer.events.locked_data_level, self._on_user_locked_change),
            # Stop hidden layers immediately: their unbound back-buffer
            # uploads cannot improve the canvas and otherwise compete with
            # visible layers for the global per-frame GLIR budget.
            (layer.events.visible, self._on_visibility_change),
            (layer.events.visible, self._debounced_check),
            # set_data fires after every (re-)slice, including the ones
            # napari runs when the data level or corners change; _check is
            # a cheap no-op when the view is already covered.
            (layer.events.set_data, self._debounced_check),
            # fast (non-debounced) path: the instant napari slices a level
            # whose interval does not cover the view (i.e. the canvas just
            # went blank), put a backdrop up rather than waiting for the
            # debounced fetch pass
            (layer.events.set_data, self._on_set_data),
        ]
        for emitter, callback in self._connections:
            if callback is self._on_dims_step_change:
                emitter.connect(callback, position='first')
            else:
                emitter.connect(callback)
        viewer.layers.events.removed.connect(self._on_layer_removed)
        # engage the interaction hold on the raw pointer events too:
        # a press/wheel precedes the first camera event by one event,
        # so the fetch workers pause before the gesture needs the GIL
        self._canvas_events = []
        self._canvas_resize_event = None
        with contextlib.suppress(AttributeError):  # headless ViewerModel
            canvas_events = viewer.window._qt_viewer.canvas.events
            for name in ('mouse_press', 'mouse_wheel'):
                emitter = getattr(canvas_events, name, None)
                if emitter is not None:
                    emitter.connect(self._on_interaction)
                    # a click without camera motion must still resume
                    # the paused workers once it settles
                    emitter.connect(self._debounced_check)
                    self._canvas_events.append(emitter)
            resize = getattr(canvas_events, 'resize', None)
            if resize is not None:
                resize.connect(self._on_canvas_resize)
                self._canvas_resize_event = resize

        # 2D multiscale slicing caches a one-time materialization of the
        # thumbnail (coarsest) level, which would freeze this layer's
        # pre-load (all-zero) content. Disable it: materializing a resident
        # VirtualData is a plain memory copy.
        layer._level_materializer = None

        # GL texture size limits: clamp intervals so no axis exceeds
        # what the driver can allocate in glTexImage2D / glTexImage3D.
        try:
            from napari._vispy.utils.gl import get_max_texture_sizes

            max_2d, max_3d = get_max_texture_sizes()
        except Exception:  # noqa: BLE001
            max_2d = None
            max_3d = None
        self._gl_max_texture_size_2d = max_2d
        self._gl_max_texture_size_3d = max_3d

        # Enable 3D sub-volume tiles: locking (or auto-selecting) a level
        # larger than this extent renders a view-centered tile of at most
        # this size, so even the finest levels of huge volumes are usable
        # in 3D. Bounded by the memory budget and the GL 3D texture limit.
        self._tile_max_bytes_3d = min(
            interval_max_bytes,
            tile_max_bytes_3d,
        )
        self._tile_extent_3d = _tile_extent_3d_for(
            data.dtype,
            self._tile_max_bytes_3d,
        )
        layer._max_tile_extent_3d = self._tile_extent_3d
        layer._tile_max_bytes_3d = self._tile_max_bytes_3d
        layer._interval_max_bytes_3d = interval_max_bytes

        layer._render_margin_2d = 2.0
        self._tile_margin_3d = 1.25
        layer._tile_margin_3d = self._tile_margin_3d

        self._check()

    # -- lifecycle --

    def _on_layer_removed(self, event) -> None:
        if event.value is self._layer:
            self.close()

    def enable_debug_overlay(self):
        """Show chunk wireframes and a resolution HUD for this layer.

        Draws one rectangle per chunk of the rendered level's resident
        interval, colored by content state (real data, backdrop source
        distance, or unfilled), and reports the rendered/target levels
        and fetch-ladder progress in the viewer's text overlay. Also
        enabled by ``NAPARI_PROGRESSIVE_DEBUG=1`` or
        ``add_progressive_loading_image(..., debug_overlay=True)``.

        Returns the :class:`~napari.experimental._debug_overlay.ChunkDebugOverlay`.
        """
        if self._closed:
            return None
        if self._debug_overlay is None:
            from napari.experimental._debug_overlay import ChunkDebugOverlay

            self._debug_overlay = ChunkDebugOverlay(self)
        return self._debug_overlay

    def disable_debug_overlay(self) -> None:
        """Remove the chunk debug overlay (no-op when not enabled)."""
        overlay, self._debug_overlay = self._debug_overlay, None
        if overlay is not None:
            with contextlib.suppress(Exception):
                overlay.close()

    def diagnostic_snapshot(self) -> dict[str, object]:
        """Return JSON-compatible state for debugging progressive loading.

        This method is intentionally read-only. It exposes the camera input,
        computed 3D target, actual layer level, fetch progress, and texture
        state needed to distinguish level-selection failures from fetch or
        rendering failures without enabling noisy logging in hot paths.
        """
        if self._closed or self._viewer is None or self._layer is None:
            return {'closed': True}

        viewer = self._viewer
        layer = self._layer
        displayed = list(layer._slice_input.displayed)
        level = int(layer.data_level)

        snapshot: dict[str, object] = {
            'closed': False,
            'layer': str(layer.name),
            'visible': bool(layer.visible),
            'ndisplay': int(viewer.dims.ndisplay),
            'displayed_axes': [int(axis) for axis in displayed],
            'camera_zoom': float(viewer.scene.camera.zoom),
            'camera_center': np.asarray(viewer.scene.camera.center).tolist(),
            'camera_angles': np.asarray(viewer.scene.camera.angles).tolist(),
            'camera_view_direction': np.asarray(
                viewer.scene.camera.view_direction
            ).tolist(),
            'camera_up_direction': np.asarray(
                viewer.scene.camera.up_direction
            ).tolist(),
            'canvas_size': [int(size) for size in viewer.canvas.size],
            'layer_scale': np.asarray(layer.scale).tolist(),
            'scale_factors': [
                [float(value) for value in factors]
                for factors in self._data._scale_factors
            ],
            'data_level': level,
            'locked_data_level': (
                None
                if layer.locked_data_level is None
                else int(layer.locked_data_level)
            ),
            'auto_locked': (
                None if self._auto_locked is None else int(self._auto_locked)
            ),
            'pending_auto_level': (
                None
                if self._pending_auto_level is None
                else int(self._pending_auto_level)
            ),
            'level_switch_claimed': bool(self._level_switch_claimed),
            'level_switch_staged': bool(self._level_switch_staged),
            'level_switch_shape_ready': self._level_switch_shape_ready(),
            'level_switch_serialized': self._serialize_level_switches(),
            'upload_backpressure': self._upload_backpressure_active(),
            'upload_held_batches': len(self._upload_held_batches),
            'level_switch_quiet_remaining_s': max(
                0.0,
                self._level_switch_quiet_until - time.monotonic(),
            ),
            'user_locked': bool(self._user_locked),
            'auto_level_3d': bool(self._auto_level_3d),
            'max_pixel_size_3d': float(self._max_pixel_size_3d),
            'max_chunks_per_pass': int(self._max_chunks_per_pass),
            'tile_extent_3d': int(self._tile_extent_3d),
            'tile_max_bytes_3d': int(self._tile_max_bytes_3d),
            'interval_max_bytes': int(self._interval_max_bytes),
            'corner_pixels': np.asarray(layer.corner_pixels).tolist(),
            'active': (
                None
                if self._active is None
                else [
                    int(self._active[0]),
                    [int(value) for value in self._active[1]],
                    [int(value) for value in self._active[2]],
                ]
            ),
            'stages': [
                {'level': int(stage_level), 'chunks': len(queue)}
                for stage_level, queue in self._stages
            ],
            'stage_index': int(self._stage_index),
            'chunks_done': int(self._chunks_done),
            'chunks_total': int(self._chunks_total),
            'fetch_worker_active': self._worker is not None,
            'resident_worker_active': self._resident_worker is not None,
            'repair_worker_active': self._repair_worker is not None,
            'repair_again': bool(self._repair_again),
            'camera_retile_pending': bool(self._camera_retile_pending),
            'resize_pending': bool(self._resize_pending),
            'tile_updates_deferred_3d': bool(
                layer._defer_locked_tile_updates_3d
            ),
            'holding': bool(self._holding),
            'held_batches': len(self._held_batches),
            'texture_patches': int(self._texture_patches),
        }

        with contextlib.suppress(Exception):
            snapshot['computed_target_level_3d'] = (
                int(self._zoom_target_level_3d())
                if viewer.dims.ndisplay == 3
                else None
            )
            snapshot['lod_screen_space'] = dict(self._last_lod_diagnostic)
        with contextlib.suppress(Exception):
            bbox = self._camera_bbox_level0(displayed)
            snapshot['camera_bbox_level0'] = (
                None if bbox is None else np.asarray(bbox).tolist()
            )
        with contextlib.suppress(Exception):
            interval = self._level_interval(level)
            snapshot['level_interval'] = [
                np.asarray(bound, dtype=np.int64).tolist()
                for bound in interval
            ]
        with contextlib.suppress(Exception):
            snapshot['level_tile_extent_3d'] = self._level_tile_extent_3d(
                level,
                displayed,
            ).tolist()
        with contextlib.suppress(Exception):
            resident_interval = self._data[self._resident_level].interval
            snapshot['resident_interval'] = (
                None
                if resident_interval is None
                else [list(bound) for bound in resident_interval]
            )
        with contextlib.suppress(Exception):
            snapshot['loaded_chunks'] = len(self._data[level].loaded_chunks)
        with contextlib.suppress(Exception):
            snapshot['upload_backlog_bytes'] = int(
                self._upload_backlog_bytes(),
            )
        with contextlib.suppress(Exception):
            dbuf = self._dbuf
            snapshot['discarded_upload_commands'] = (
                0 if dbuf is None else int(dbuf._discarded_upload_commands)
            )
            snapshot['discarded_upload_bytes'] = (
                0 if dbuf is None else int(dbuf._discarded_upload_bytes)
            )
            snapshot['progressive_texture_active'] = bool(
                dbuf is not None
                and getattr(dbuf, 'progressive_active', False)
            )
            snapshot['progressive_texture_ready'] = bool(
                dbuf is not None
                and getattr(dbuf, 'progressive_ready', False)
            )
            snapshot['progressive_texture_pending'] = bool(
                dbuf is not None and dbuf._progressive_pending is not None
            )
            snapshot['texture_reshape_pending'] = bool(
                dbuf is not None and dbuf._reshape_pending
            )
            snapshot['progressive_complete_requested'] = bool(
                dbuf is not None and dbuf._progressive_complete_requested
            )
            snapshot['progressive_residency_fraction'] = (
                None
                if dbuf is None
                else getattr(dbuf, 'progressive_residency_fraction', None)
            )
            snapshot['progressive_fully_resident'] = bool(
                dbuf is not None
                and getattr(dbuf, 'progressive_fully_resident', False)
            )
            snapshot['progressive_prepare_count'] = (
                0 if dbuf is None else int(dbuf._progressive_prepare_count)
            )
            snapshot['progressive_activation_count'] = (
                0 if dbuf is None else int(dbuf._progressive_activation_count)
            )
            snapshot['progressive_resident_chunks'] = (
                0 if dbuf is None else int(dbuf._progressive_resident_chunks)
            )
        with contextlib.suppress(Exception):
            node = self._get_display_node()
            texture = None if node is None else getattr(node, '_texture', None)
            texture_shape = getattr(texture, 'shape', None)
            snapshot['texture_shape'] = (
                None
                if texture_shape is None
                else [int(size) for size in texture_shape]
            )
        return snapshot

    def close(self) -> None:
        """Disconnect from the viewer and stop all background fetching."""
        if self._closed:
            return
        self.disable_debug_overlay()
        self._closed = True
        self._remove_layer_bbox_provider_3d()
        with contextlib.suppress(Exception):
            # kill any pending debounced trigger so no fetch pass can
            # start after close
            self._debounced_check.cancel()
        with contextlib.suppress(Exception):
            self._debounce_timer.timeout.disconnect(self._check)
        with contextlib.suppress(Exception):
            self._level_retry_timer.timeout.disconnect(self._check)
        self._release_auto_level()
        self._cancel_active()
        from napari.experimental import _glir_metering

        _glir_metering.remove_drain_callback(self._on_uploads_drained)
        self._restore_render_quality()
        if self._dbuf is not None:
            with contextlib.suppress(Exception):
                self._dbuf.close()
            self._dbuf = None
        if self._resident_limiter is not None:
            self._resident_limiter.cancel()
            self._resident_limiter = None
        self._upload_held_batches.clear()
        if self._resident_worker is not None:
            self._resident_worker.quit()
            self._resident_worker = None
        if self._repair_worker is not None:
            # quit() only requests abort, and nothing polls it for a
            # non-generator worker: an in-flight gather runs to
            # completion. It is safe because it holds its own reference
            # to the pyramid (see _repair_backdrop) rather than reading
            # self._data, which is dropped below.
            with contextlib.suppress(Exception):
                self._repair_worker.quit()
            self._repair_worker = None
        self._close_progress(self._resident_pbar)
        self._resident_pbar = None
        self._resident_pbar_pending = 0
        for emitter, callback in self._connections:
            # RuntimeError: napari emitters can fail to normalize a
            # callback while its owner is mid-teardown
            with contextlib.suppress(ValueError, TypeError, RuntimeError):
                emitter.disconnect(callback)
        self._connections = []
        for emitter in self._canvas_events:
            with contextlib.suppress(Exception):
                emitter.disconnect(self._on_interaction)
            with contextlib.suppress(Exception):
                emitter.disconnect(self._debounced_check)
        self._canvas_events = []
        if self._canvas_resize_event is not None:
            with contextlib.suppress(Exception):
                self._canvas_resize_event.disconnect(self._on_canvas_resize)
        self._canvas_resize_event = None
        with contextlib.suppress(AttributeError):
            self._layer._defer_locked_tile_updates_3d = False
        with contextlib.suppress(ValueError, TypeError, RuntimeError):
            self._viewer.layers.events.removed.disconnect(
                self._on_layer_removed,
            )
        with contextlib.suppress(Exception):
            self._debounce_timer.stop()
        with contextlib.suppress(Exception):
            self._level_retry_timer.stop()
        self._progressive_present_timer.stop()
        self._progressive_present_retry_scheduled = False
        self._restore_slicing()
        self._data = []
        self._viewer = None  # type: ignore[assignment]
        self._layer = None  # type: ignore[assignment]

    def _restore_slicing(self) -> None:
        """Put async slicing back the way this layer found it.

        Progressive loading switches the whole viewer to async slicing;
        leaving it on once the last progressive layer is gone changes
        behavior for unrelated layers. It also keeps slice responses
        coming from the slicing thread while the viewer is being torn
        down, and ``QtViewer._on_slice_ready`` is ``@ensure_main_thread``:
        superqt wraps such a call in a ``CallCallable`` held by a global
        list until the main thread runs it. One posted during teardown is
        never run, so the list keeps the whole ``QtViewer`` alive.
        """
        restore, self._slicing_restore = self._slicing_restore, None
        if restore is None or self._viewer is None:
            return
        if any(
            other is not self for other in _progressive_loaders(self._viewer)
        ):
            # another progressive layer still needs async slicing
            return
        async_, force_sync = restore
        from napari.settings import get_settings

        # the settings event drives every viewer's _force_sync, so put
        # the setting back first and this viewer's flag back after
        get_settings().experimental.async_ = async_
        with contextlib.suppress(AttributeError):
            self._viewer._layer_slicer._force_sync = force_sync
        # A slice that finished on the worker thread just before the switch
        # above may have queued QtViewer._on_slice_ready through superqt's
        # ensure_main_thread wrapper.  The queued CallCallable owns the
        # QtViewer until its MetaCall runs, which leaks the whole viewer when
        # close() is immediately followed by viewer teardown.  Wait for all
        # slice workers, then deliver those already-posted callbacks while the
        # viewer is still alive.
        with contextlib.suppress(AttributeError, TimeoutError):
            self._viewer._layer_slicer.wait_until_idle(timeout=5)
        if QCoreApplication is not None and QEvent is not None:
            with contextlib.suppress(
                ImportError, AttributeError, RuntimeError
            ):
                from superqt.utils._ensure_thread import CallCallable

                qt_viewer = self._viewer.window._qt_viewer
                for call in tuple(CallCallable.instances):
                    if qt_viewer in call._args:
                        QCoreApplication.sendPostedEvents(
                            call, QEvent.Type.MetaCall
                        )

    # -- view tracking --

    def _level_interval(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Visible half-open interval for ``level``, in level coordinates.

        Displayed dimensions come from the layer's ``corner_pixels`` (which
        napari maintains in the coordinates of the current data level);
        non-displayed dimensions cover only the current dims step.
        """
        layer = self._layer
        vdata = self._data[level]
        ndim = vdata.ndim
        shape = np.asarray(vdata.shape, dtype=np.int64)

        min_coord = np.zeros(ndim, dtype=np.int64)
        max_coord = shape.copy()

        # corner_pixels bound the displayed dimensions in both 2D (the
        # visible canvas region) and 3D (the full level or a sub-volume
        # tile when _max_tile_extent_3d applies)
        displayed = set(layer._slice_input.displayed)
        corners = layer.corner_pixels
        for d in displayed:
            min_coord[d] = corners[0, d]
            max_coord[d] = corners[1, d] + 1

        self._restrict_to_current_step(level, displayed, min_coord, max_coord)

        min_coord = np.clip(min_coord, 0, shape)
        max_coord = np.clip(max_coord, 0, shape)
        return self._clamp_interval(vdata, min_coord, max_coord)

    def _restrict_to_current_step(
        self,
        level: int,
        displayed: set,
        min_coord,
        max_coord,
    ) -> None:
        """Restrict non-displayed dims to the current dims step (in place)."""
        layer = self._layer
        vdata = self._data[level]
        ndim = vdata.ndim
        factors = np.asarray(self._data._scale_factors[level])
        try:
            data_point = np.asarray(
                layer.world_to_data(self._viewer.dims.point),
                dtype=float,
            )
        except (ValueError, IndexError, TypeError):
            # pragma: no cover - layer/viewer dims mismatch fallback
            data_point = np.asarray(self._viewer.dims.point, dtype=float)[
                -ndim:
            ]
        n_point = len(data_point)
        for d in range(ndim):
            if d not in displayed:
                if d >= n_point:
                    # Dimension not tracked by viewer.dims (e.g. RGB
                    # channel): keep the full extent.
                    continue
                point = int(np.round(data_point[d] / factors[d]))
                point = min(max(point, 0), int(vdata.shape[d]) - 1)
                min_coord[d] = point
                max_coord[d] = point + 1

    def _clamp_interval(
        self,
        vdata: VirtualData,
        min_coord,
        max_coord,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shrink an interval around its center to respect the memory cap
        and the GL maximum texture size."""
        min_coord = np.array(min_coord, dtype=np.int64)
        max_coord = np.array(max_coord, dtype=np.int64)
        displayed = self._layer._slice_input.displayed
        depth_axis = getattr(self._layer, '_progressive_full_depth_axis', None)
        if len(displayed) != 3 or depth_axis not in displayed:
            depth_axis = None
        if depth_axis is not None:
            # Async slicing can temporarily leave one-plane corner_pixels.
            # Intervals (including ladder stages) must still cover full Z.
            min_coord[depth_axis] = 0
            max_coord[depth_axis] = vdata.shape[depth_axis]
        requested_min, requested_max = min_coord.copy(), max_coord.copy()
        itemsize = vdata.dtype.itemsize
        extent = np.maximum(max_coord - min_coord, 1)

        gl_max = (
            self._gl_max_texture_size_3d
            if len(displayed) == 3 else self._gl_max_texture_size_2d
        )
        if gl_max is not None:
            for d in range(len(extent)):
                if extent[d] > gl_max:
                    if d == depth_axis:
                        raise ValueError('full Z extent exceeds GL texture limit')
                    center = (min_coord[d] + max_coord[d]) // 2
                    half = gl_max // 2
                    min_coord[d] = max(center - half, 0)
                    max_coord[d] = min(
                        min_coord[d] + gl_max, int(vdata.shape[d])
                    )
                    min_coord[d] = max(max_coord[d] - gl_max, 0)
                    extent[d] = max_coord[d] - min_coord[d]

        max_elements = self._interval_max_bytes // itemsize
        clamped = False
        while np.prod(extent, dtype=np.int64) > max_elements:
            candidates = [
                d for d in range(len(extent))
                if d != depth_axis and extent[d] > 1
            ]
            if not candidates:
                raise ValueError('full Z extent exceeds interval memory budget')
            widest = max(candidates, key=lambda d: extent[d])
            center = (min_coord[widest] + max_coord[widest]) // 2
            new_extent = max(int(extent[widest]) // 2, 1)
            min_coord[widest] = max(center - new_extent // 2, min_coord[widest])
            max_coord[widest] = min_coord[widest] + new_extent
            extent[widest] = new_extent
            clamped = True
        if clamped:
            message = (
                f'progressive loading: visible interval '
                f'[{requested_min.tolist()}, {requested_max.tolist()}) '
                f'exceeds {self._interval_max_bytes} bytes; clamped to '
                f'[{min_coord.tolist()}, {max_coord.tolist()})'
            )
            if message != self._last_clamp_message:
                self._last_clamp_message = message
                LOGGER.warning(message)
        return min_coord, max_coord

    # -- 3D automatic level selection --

    def _on_user_locked_change(self, event=None) -> None:
        """Track explicit level pins made through the resolution selector.

        This only fires for writes through the public
        ``locked_data_level`` setter (3D auto mode writes the private
        attribute directly). The resolution selector widget may *echo*
        the auto-driven value back through the setter when its items are
        rebuilt, so a value equal to the current auto level is not
        treated as a user pin — otherwise auto mode would silently
        suspend itself after the first level change.
        """
        locked = self._layer.locked_data_level
        if locked is None:
            self._user_locked = False
        elif locked != self._auto_locked:
            self._user_locked = True
            self._auto_locked = None
            self._pending_auto_level = None
            self._clear_deferred_tile_updates()
            self._release_level_switch()
        # else: an echo of the level auto mode set; keep auto mode active.

    def _zoom_target_level_3d(self) -> int:
        """Pick the 3D data level appropriate for the current camera zoom.

        Chooses the coarsest level whose *projected* voxels fit the physical
        framebuffer pixel budget.  Projection removes the camera-depth
        component, and the Qt/Vispy device-pixel ratio makes a 4K/Retina
        framebuffer request finer data than a lower-resolution framebuffer
        at the same world-space field of view.  A hysteresis band prevents
        L2/L3 flapping near the boundary.  Hardware texture/chunk budgets are
        still authoritative and may force a coarser result.
        """
        layer = self._layer
        if self._viewer is None:
            return len(self._data) - 1
        zoom = float(self._viewer.scene.camera.zoom)
        displayed = list(layer._slice_input.displayed)
        n_levels = len(self._data)

        if not np.isfinite(zoom) or zoom <= 0:
            return n_levels - 1

        logical_size, physical_size, pixel_ratio = _canvas_pixel_metrics(
            self._viewer
        )
        layer_scale = np.take(
            np.asarray(layer.scale, dtype=float), displayed
        )
        basis = _camera_screen_basis(
            self._viewer.scene.camera.view_direction,
            self._viewer.scene.camera.up_direction,
        )
        if basis is None:
            projection = np.ones(len(displayed), dtype=float)
        else:
            right, up, _view = basis
            projection = np.sqrt(right**2 + up**2)[-len(displayed) :]

        pixel_sizes = []
        for level in range(n_levels):
            factors = np.take(
                np.asarray(self._data._scale_factors[level], dtype=float),
                displayed,
            )
            projected = (
                zoom
                * pixel_ratio
                * layer_scale
                * factors
                * projection
            )
            pixel_sizes.append(float(np.max(projected, initial=0.0)))

        pixel_target = 0
        for level in range(n_levels - 1, -1, -1):
            if pixel_sizes[level] <= self._max_pixel_size_3d:
                pixel_target = level
                break

        current = int(
            self._auto_locked
            if self._auto_locked is not None
            else layer.data_level
        )
        if 0 <= current < n_levels and pixel_target > current:
            lower = self._max_pixel_size_3d * (
                1.0 - self._lod_hysteresis_fraction
            )
            if pixel_sizes[pixel_target] > lower:
                pixel_target = current

        target = pixel_target

        bbox = self._camera_bbox_level0(displayed)
        rejected = []

        # Coarsen until the viewport tile fits the memory budget AND can
        # be fetched in a reasonable number of chunks — a fully zoomed-out
        # view of a deep pyramid would otherwise pick a level needing
        # thousands of chunks, taking minutes to sharpen. Finer levels
        # unlock progressively as zooming shrinks the viewport tile.
        for level in range(target, n_levels):
            vdata = self._data[level]
            level_extent = np.take(
                np.asarray(vdata.shape, dtype=np.int64),
                displayed,
            )
            try:
                corners = layer._corners_for_locked_level(
                    level, displayed, bbox, layer._view_direction_data(displayed),
                )
            except ValueError:
                if getattr(layer, '_progressive_full_depth_axis', None) is None:
                    raise
                rejected.append({'level': int(level), 'reason': 'full_depth_exceeds_texture_budget'})
                continue
            extent = corners[1, displayed] - corners[0, displayed] + 1
            if bbox is not None:
                downsample = np.take(
                    np.asarray(self._data._scale_factors[level]),
                    displayed,
                )
                view_extent = np.ceil((bbox[1] - bbox[0]) / downsample).astype(
                    np.int64,
                )
                visible = np.minimum(
                    np.maximum(view_extent, 1),
                    level_extent,
                )
                if np.any(visible > extent):
                    # The viewport-shaped tile still cannot cover the
                    # canvas at this level. A finer-but-partial volume
                    # reads as geometry shrinking, so coverage wins.
                    rejected.append(
                        {
                            'level': int(level),
                            'reason': 'viewport_exceeds_texture_tile',
                            'visible_extent': visible.tolist(),
                            'tile_extent': extent.tolist(),
                        }
                    )
                    continue
            nbytes = np.prod(extent, dtype=np.int64) * vdata.dtype.itemsize
            chunk_shape = np.take(
                np.asarray(vdata.chunk_shape, dtype=np.int64),
                displayed,
            )
            n_chunks = np.prod(
                -(-extent // chunk_shape),
                dtype=np.int64,
            )  # ceil-div
            if (
                nbytes <= self._interval_max_bytes
                and n_chunks <= self._max_chunks_per_pass
            ):
                self._last_lod_diagnostic = {
                    'logical_canvas_size': logical_size.astype(int).tolist(),
                    'physical_canvas_size': physical_size.astype(int).tolist(),
                    'device_pixel_ratio': float(pixel_ratio),
                    'projected_pixel_sizes': pixel_sizes,
                    'pixel_target': int(pixel_target),
                    'selected_target': int(level),
                    'rejected': rejected,
                }
                return level
            rejected.append(
                {
                    'level': int(level),
                    'reason': (
                        'interval_bytes'
                        if nbytes > self._interval_max_bytes
                        else 'chunk_count'
                    ),
                    'bytes': int(nbytes),
                    'chunks': int(n_chunks),
                }
            )
        self._last_lod_diagnostic = {
            'logical_canvas_size': logical_size.astype(int).tolist(),
            'physical_canvas_size': physical_size.astype(int).tolist(),
            'device_pixel_ratio': float(pixel_ratio),
            'projected_pixel_sizes': pixel_sizes,
            'pixel_target': int(pixel_target),
            'selected_target': int(n_levels - 1),
            'rejected': rejected,
        }
        return n_levels - 1

    def _level_tile_extent_3d(
        self,
        level: int,
        displayed: list[int] | tuple[int, ...],
    ) -> np.ndarray:
        """Actual anisotropic GPU tile capacity for one pyramid level."""
        vdata = self._data[level]
        shape = np.take(
            np.asarray(vdata.shape, dtype=np.int64),
            displayed,
        )
        # Vispy uploads uint8 as r8 (1 byte), uint16 as r16 (2 bytes),
        # and other scalar volume types as float32 (4 bytes).
        texture_itemsize = _texture_dtype_itemsize_3d(vdata.dtype)
        return _anisotropic_tile_extent(
            shape,
            self._tile_max_bytes_3d,
            texture_itemsize,
            self._gl_max_texture_size_3d,
        )

    def _texture_descriptor_3d(self, level, corners, displayed):
        """Describe a rendered tile in array order for cross-LOD sampling."""
        displayed = list(displayed)
        if len(displayed) != 3 or displayed != sorted(displayed):
            return None
        corners = np.asarray(corners, dtype=np.int64)
        origin = corners[0, displayed]
        shape = corners[1, displayed] - origin + 1
        return {
            'origin': tuple(int(v) for v in origin),
            'shape': tuple(int(v) for v in shape),
            'scale_factor': tuple(
                float(v)
                for v in np.take(
                    np.asarray(self._data._scale_factors[level]),
                    displayed,
                )
            ),
            'chunk_shape': tuple(
                int(v)
                for v in np.take(
                    np.asarray(self._data[level].chunk_shape), displayed
                )
            ),
            'synchronize_axis': (
                displayed.index(self._layer._progressive_full_depth_axis)
                if getattr(self._layer, '_progressive_full_depth_axis', None) in displayed
                else None
            ),
        }

    def _install_layer_bbox_provider_3d(self) -> None:
        """Let locked-level draws share the loader's current volume ROI."""
        self._layer._progressive_bbox_provider_3d = (
            self._layer_bbox_provider_3d
        )

    def _remove_layer_bbox_provider_3d(self) -> None:
        """Detach only this loader's provider, never a replacement owner."""
        if getattr(self._layer, '_progressive_bbox_provider_3d', None) is (
            self._layer_bbox_provider_3d
        ):
            self._layer._progressive_bbox_provider_3d = None

    def _draw_bbox_level0(self, displayed_axes) -> np.ndarray | None:
        """Authoritative draw bbox only while this loader owns 3D Auto."""
        if (
            self._closed
            or not self._auto_level_3d
            or self._user_locked
            or self._viewer.dims.ndisplay != 3
            or self._auto_locked is None
            or self._layer.locked_data_level != self._auto_locked
        ):
            return None
        return self._camera_bbox_level0(displayed_axes)

    def _camera_bbox_level0(self, displayed_axes) -> np.ndarray | None:
        """Approximate visible bbox around the camera, in level-0 coords.

        Sized from the canvas dimensions and zoom so 3D sub-volume tiles
        cover (roughly) what is on screen rather than the whole memory
        budget. In 3D the depth axis (along the view direction) gets a
        smaller extent than the screen-plane axes so the tile tracks the
        rotated frustum.
        """
        camera = self._viewer.scene.camera
        camera_center = np.asarray(camera.center, dtype=float)
        if not np.all(np.isfinite(camera_center)):
            return None
        try:
            world_point = np.array(self._viewer.dims.point, dtype=float)
            world_point[list(displayed_axes)] = camera_center[
                -len(displayed_axes) :
            ]
            data_point = np.asarray(
                self._layer.world_to_data(world_point),
                dtype=float,
            )
        except Exception:  # pragma: no cover - dims mismatch  # noqa: BLE001
            return None
        center = data_point[list(displayed_axes)]
        if not np.all(np.isfinite(center)):
            return None
        zoom = float(camera.zoom)
        try:
            canvas_size = np.asarray(
                self._viewer.canvas.size, dtype=float
            )[-2:]
        except Exception:  # pragma: no cover - headless  # noqa: BLE001
            canvas_size = np.asarray((800.0, 800.0))
        if (
            not np.isfinite(zoom)
            or zoom <= 0
            or not np.all(np.isfinite(canvas_size))
            or np.any(canvas_size <= 0)
        ):
            return np.stack([center, center])
        layer_scale = np.take(
            np.asarray(self._layer.scale, dtype=float),
            list(displayed_axes),
        )
        half_screen_world = (canvas_size / zoom) / 2
        half_extent = np.full(
            len(displayed_axes), float(np.max(half_screen_world))
        ) / np.maximum(layer_scale, 1e-12)
        # In 3D, form the actual AABB of the camera-aligned screen plane plus
        # a bounded depth slab.  The old per-axis shrink never accounted for
        # the right/up vectors: after rotation it could exclude screen
        # corners and make the loader fetch a visibly wrong chunk region.
        if self._viewer.dims.ndisplay == 3:
            try:
                half_extent = _oriented_camera_half_extent(
                    camera.view_direction,
                    camera.up_direction,
                    half_screen_world,
                    layer_scale,
                )
            except Exception:  # noqa: BLE001
                pass
        bbox = np.stack([center - half_extent, center + half_extent])
        depth_axis = getattr(self._layer, '_progressive_full_depth_axis', None)
        if depth_axis in displayed_axes:
            depth_index = list(displayed_axes).index(depth_axis)
            bbox[:, depth_index] = (0, self._data[0].shape[depth_axis])
        return bbox

    def _level_switch_owner(self):
        """Return the live loader holding this viewer's texture gate."""
        owner_ref = getattr(
            self._viewer,
            _LEVEL_SWITCH_OWNER_ATTR,
            None,
        )
        owner = (
            owner_ref()
            if isinstance(owner_ref, weakref.ReferenceType)
            else None
        )
        if owner is not None and not owner._closed:
            return owner
        with contextlib.suppress(AttributeError):
            delattr(self._viewer, _LEVEL_SWITCH_OWNER_ATTR)
        return None

    def _serialize_level_switches(self) -> bool:
        """Whether this viewer has a canvas capable of draining uploads.

        Hidden/headless viewers never paint, so their GLIR queue cannot
        drain. Waiting on that queue would deadlock model-only workflows and
        Napari's non-showing tests. A visible Xpra window keeps painting even
        when no client is attached and can safely use the gate.
        """
        try:
            return bool(self._viewer.window._qt_window.isVisible())
        except (AttributeError, RuntimeError):
            return False

    def _claim_level_switch(self) -> bool:
        """Claim the viewer-wide single in-flight 3D texture switch."""
        owner = self._level_switch_owner()
        if owner is not None and owner is not self:
            return False
        setattr(
            self._viewer,
            _LEVEL_SWITCH_OWNER_ATTR,
            weakref.ref(self),
        )
        self._level_switch_claimed = True
        self._level_switch_staged = False
        # A full texture rewrite must drain without chunk producers adding
        # patches behind it. Pause every channel sharing this viewer; newly
        # created pass limiters also observe the live gate in _make_limiter.
        for loader in _progressive_loaders(self._viewer):
            for limiter in (loader._limiter, loader._resident_limiter):
                if limiter is not None:
                    limiter.pause()
        from napari.experimental import _glir_metering

        _glir_metering.add_drain_callback(self._on_uploads_drained)
        return True

    def _release_level_switch(self) -> None:
        """Release the texture gate and wake loaders with newer targets."""
        self._schedule_upload_backpressure_reconcile()
        if not self._level_switch_claimed:
            return
        self._level_switch_claimed = False
        self._level_switch_staged = False
        viewer = self._viewer
        if viewer is None:
            return
        if self._level_switch_owner() is self:
            with contextlib.suppress(AttributeError):
                delattr(viewer, _LEVEL_SWITCH_OWNER_ATTR)
        loaders = list(_progressive_loaders(viewer))
        pending = [
            loader
            for loader in loaders
            if not loader._closed and loader._pending_auto_level is not None
        ]
        for loader in pending:
            loader._level_retry_timer.start()
        if pending or self._upload_backpressure_active():
            return
        for loader in loaders:
            if loader._closed or loader._holding:
                continue
            for limiter in (loader._limiter, loader._resident_limiter):
                if limiter is not None:
                    limiter.resume()

    def _level_switch_busy(self) -> bool:
        """Whether this layer still has an unpresented texture rewrite."""
        dbuf = self._dbuf
        if dbuf is None:
            return False
        node = self._get_display_node()
        if node is None or not dbuf.matches(node):
            return False
        if getattr(dbuf, 'progressive_ready', False):
            # The old level is now a shader fallback and target chunks can
            # stream independently.  No whole-texture transaction remains
            # to justify holding the viewer-wide producer gate.
            return False
        if not (dbuf.dirty or dbuf._reshape_pending):
            return False
        # A superseding target makes the current partial tile the best
        # available staged result. Lift the loader veto and present it only
        # if all of its metered uploads have actually reached the GPU.
        dbuf.release_presents()
        with contextlib.suppress(Exception):
            dbuf.present()
        return bool(dbuf.dirty or dbuf._reshape_pending)

    def _defer_auto_level(self, target: int) -> bool:
        """Record only the newest target while a texture switch is busy."""
        self._pending_auto_level = int(target)
        self._cancel_active()
        from napari.experimental import _glir_metering

        _glir_metering.add_drain_callback(self._on_uploads_drained)
        return False

    def _maybe_release_level_switch(self) -> None:
        """Open the viewer gate after the staged texture is presented."""
        if (
            self._level_switch_claimed
            and self._level_switch_staged
            and self._level_switch_shape_ready()
            and not self._level_switch_busy()
        ):
            self._release_level_switch()

    def _level_switch_shape_ready(self) -> bool:
        """Whether the staged texture has the target 3D interval shape."""
        dbuf = self._dbuf
        target = self._auto_locked
        if dbuf is None or target is None:
            return True
        min_coord, max_coord = self._level_interval(target)
        extent = np.asarray(max_coord) - np.asarray(min_coord)
        displayed = self._layer._slice_input.displayed
        expected = tuple(int(extent[axis]) for axis in displayed)
        return tuple(int(size) for size in dbuf.shape) == expected

    def _upload_backpressure_active(self) -> bool:
        return bool(
            self._viewer is not None
            and getattr(self._viewer, _UPLOAD_BACKPRESSURE_ATTR, False)
        )

    def _engage_upload_backpressure(self) -> None:
        """Pause every channel while the shared GLIR carry is too large."""
        viewer = self._viewer
        if viewer is None:
            return
        setattr(viewer, _UPLOAD_BACKPRESSURE_ATTR, True)
        from napari.experimental import _glir_metering

        for loader in _progressive_loaders(viewer):
            for limiter in (loader._limiter, loader._resident_limiter):
                if limiter is not None:
                    limiter.pause()
            _glir_metering.add_drain_callback(loader._on_uploads_drained)

    def _schedule_upload_backpressure_reconcile(self) -> None:
        """Recheck the shared pause after cancellation or gate cleanup.

        Removing the final queued upload need not emit a GLIR drain event.
        Defer the recheck until the current state transition is complete;
        the normal release guards still protect real uploads and holds.
        """
        viewer = self._viewer
        if (
            viewer is None
            or not self._upload_backpressure_active()
            or getattr(viewer, _UPLOAD_RECONCILE_SCHEDULED_ATTR, False)
        ):
            return
        setattr(viewer, _UPLOAD_RECONCILE_SCHEDULED_ATTR, True)
        viewer_ref = weakref.ref(viewer)

        def reconcile():
            viewer = viewer_ref()
            if viewer is None:
                return
            with contextlib.suppress(AttributeError):
                delattr(viewer, _UPLOAD_RECONCILE_SCHEDULED_ATTR)
            for loader in _progressive_loaders(viewer):
                if not loader._closed:
                    loader._release_upload_backpressure()
                    break

        QTimer.singleShot(0, reconcile)

    def _release_upload_backpressure(self) -> None:
        """Replay a bounded byte window after GLIR drains.

        Backpressure is viewer-wide because every visible layer shares one
        OpenGL command queue.  Keep all producers paused while held batches
        exist and admit at most ``DEFAULT_UPLOAD_REPLAY_WINDOW_BYTES`` per
        drain round, rotating across layers.  One batch per round needlessly
        caps throughput at the canvas frame rate; replaying every held batch
        recreates a multi-GiB backlog before the canvas can draw.
        """
        viewer = self._viewer
        if (
            viewer is None
            or not self._upload_backpressure_active()
            or self._upload_backlog_bytes() > 0
            or self._level_switch_owner() is not None
            or any(
                not loader._closed and loader._pending_auto_level is not None
                for loader in _progressive_loaders(viewer)
            )
        ):
            return
        loaders = list(_progressive_loaders(viewer))

        if getattr(viewer, _UPLOAD_REPLAY_SCHEDULED_ATTR, False):
            return

        # Drop cancelled generations before selecting work. Their packed
        # blocks can be several GiB, so release the references immediately.
        for loader in loaders:
            loader._upload_held_batches[:] = [
                held
                for held in loader._upload_held_batches
                if not loader._closed and held[0] == loader._generation
            ]

        if not loaders:
            return
        start = int(getattr(viewer, _UPLOAD_REPLAY_CURSOR_ATTR, 0)) % len(
            loaders
        )
        cursor = start
        selected = []
        selected_bytes = 0
        while True:
            choice = None
            for offset in range(len(loaders)):
                index = (cursor + offset) % len(loaders)
                loader = loaders[index]
                if (
                    loader._closed
                    or loader._holding
                    or not loader._upload_held_batches
                ):
                    continue
                held = loader._upload_held_batches[0]
                batch_bytes = max(
                    1,
                    _batch_upload_nbytes(held[1], held[2]),
                )
                if (
                    selected
                    and selected_bytes + batch_bytes
                    > DEFAULT_UPLOAD_REPLAY_WINDOW_BYTES
                ):
                    continue
                choice = (index, loader, held, batch_bytes)
                break
            if choice is None:
                break
            index, loader, held, batch_bytes = choice
            loader._upload_held_batches.pop(0)
            selected.append((loader, held))
            selected_bytes += batch_bytes
            cursor = (index + 1) % len(loaders)
            if selected_bytes >= DEFAULT_UPLOAD_REPLAY_WINDOW_BYTES:
                break

        if selected:
            setattr(viewer, _UPLOAD_REPLAY_CURSOR_ATTR, cursor)
            setattr(viewer, _UPLOAD_REPLAY_SCHEDULED_ATTR, True)
            QTimer.singleShot(
                0,
                partial(
                    selected[0][0]._replay_upload_batches,
                    weakref.ref(viewer),
                    selected,
                ),
            )
            return

        # A held batch owned by an interacting layer stays paused until that
        # layer's hold ends.  Do not reopen producers behind it.
        if any(loader._upload_held_batches for loader in loaders):
            return

        with contextlib.suppress(AttributeError):
            delattr(viewer, _UPLOAD_BACKPRESSURE_ATTR)
        with contextlib.suppress(AttributeError):
            delattr(viewer, _UPLOAD_REPLAY_CURSOR_ATTR)
        with contextlib.suppress(AttributeError):
            delattr(viewer, _UPLOAD_REPLAY_SCHEDULED_ATTR)
        for loader in loaders:
            if loader._closed or loader._holding:
                continue
            for limiter in (loader._limiter, loader._resident_limiter):
                if limiter is not None:
                    limiter.resume()

    def _replay_upload_batches(
        self,
        viewer_ref,
        selected,
    ) -> None:
        """Admit one bounded held-batch window, then await its drain."""
        viewer = viewer_ref()
        if viewer is not None:
            with contextlib.suppress(AttributeError):
                delattr(viewer, _UPLOAD_REPLAY_SCHEDULED_ATTR)
        if viewer is None:
            return

        deferred = {}
        nodes = []
        for loader, held in selected:
            generation, vdata, batch = held
            if (
                loader._viewer is not viewer
                or loader._closed
                or generation != loader._generation
            ):
                continue
            if loader._holding:
                deferred.setdefault(loader, []).append(held)
                continue
            loader._on_chunks(
                generation,
                vdata,
                batch,
                _from_upload_replay=True,
            )
            node = loader._get_display_node()
            if node is not None and all(node is not other for other in nodes):
                nodes.append(node)

        # Interaction may begin after selection but before this Qt callback.
        # Preserve per-layer order and let _end_hold restart the replay.
        for loader, held_batches in deferred.items():
            loader._upload_held_batches[:0] = held_batches

        for node in nodes:
            # Throttled chunk callbacks need not update the node themselves.
            # Flush the whole bounded window to GLIR once per layer.
            with contextlib.suppress(RuntimeError):
                node.update()

        # The backlog includes GLIR carry and the shared pre-flush queue, so
        # another window is scheduled only after this one actually drains.
        loaders = _progressive_loaders(viewer)
        if loaders:
            loaders[0]._release_upload_backpressure()

    def _apply_auto_level(self) -> bool:
        """Commit the level and tile together while in 3D Auto mode.

        Writes ``layer._locked_data_level`` directly (not the public
        setter) so no ``locked_data_level`` event is emitted and the
        resolution selector keeps displaying "Auto".
        """
        layer = self._layer
        if not self._auto_level_3d or self._user_locked:
            self._remove_layer_bbox_provider_3d()
            self._clear_deferred_tile_updates()
            self._pending_auto_level = None
            self._release_level_switch()
            return True
        if self._viewer.dims.ndisplay != 3:
            self._release_auto_level()
            return True
        self._install_layer_bbox_provider_3d()
        displayed_axes = layer._slice_input.displayed
        camera_bbox = self._camera_bbox_level0(displayed_axes)
        if camera_bbox is None:
            # camera not in a usable state (e.g. before the first draw):
            # without a viewport bbox the tile would fall back to the full
            # memory-budget cube, whose synchronous slice can stall the UI
            # for seconds; wait for a valid camera instead
            return True
        target = self._zoom_target_level_3d()
        if (
            self._auto_locked is None
            and layer._locked_data_level is None
            and int(layer.data_level) == target
        ):
            # Adopt napari's already-selected startup level without claiming
            # the texture gate.  A no-op L5 -> L5 assignment emits no
            # ``set_data`` event, so claiming here would otherwise leave the
            # viewer-wide gate waiting forever for a staged upload.
            self._auto_locked = target
            layer._locked_data_level = target
            self._pending_auto_level = None
            return True
        at_target = (
            target == self._auto_locked and layer._locked_data_level == target
        )
        view_dir = layer._view_direction_data(displayed_axes)
        target_corners = layer._corners_for_locked_level(
            target,
            displayed_axes,
            camera_bbox,
            view_dir,
        )
        # A pan or rotation can keep the same LOD while exposing a new tile.
        # Prepare that transition before the scalar draw changes its corners:
        # otherwise it takes the full-backdrop/full-texture rewrite path.
        # Use the scalar's existing hysteresis so motion inside a cached tile
        # does not allocate another texture or replay its chunks.
        retile = at_target and layer._locked_tile_moved(
            target_corners, displayed_axes
        )
        unchanged = at_target and not retile
        if unchanged and self._pending_auto_level is None:
            return True

        # Stop the old producer before waiting. This bounds the queue at the
        # one texture transaction already in flight instead of continuing to
        # add chunk patches for a level the camera no longer requests.
        if not unchanged:
            self._cancel_active()
        serialize = self._serialize_level_switches()
        if serialize and self._level_switch_busy():
            return self._defer_auto_level(target)
        if unchanged:
            self._pending_auto_level = None
            self._release_level_switch()
            return True
        if serialize and not self._claim_level_switch():
            return self._defer_auto_level(target)
        if not serialize:
            self._release_level_switch()

        self._pending_auto_level = None
        old_level = int(layer.data_level)
        old_corners = np.array(layer.corner_pixels, copy=True)
        progressive_active = False
        # Attach and describe the transition while the old texture, level and
        # node transform are still authoritative.  The subsequent set_data
        # callback allocates only the empty target texture; the old texture
        # remains a shader fallback until target chunks become resident.
        if self._double_buffer and self._viewer.dims.ndisplay == 3:
            node = self._get_display_node()
            if node is not None and getattr(node, '_texture', None) is not None:
                with contextlib.suppress(Exception):
                    dbuf = self._ensure_dbuf(node)
                    fallback_desc = self._texture_descriptor_3d(
                        old_level, old_corners, displayed_axes
                    )
                    target_desc = self._texture_descriptor_3d(
                        target, target_corners, displayed_axes
                    )
                    if fallback_desc is not None and target_desc is not None:
                        dbuf.prepare_progressive_reshape(
                            fallback_desc, target_desc
                        )
                        if self._data[target].ndim == 3:
                            dbuf.start_progressive_reshape(
                                target_desc['shape'],
                                self._data[target].dtype,
                                clim=getattr(node._texture, 'clim', None),
                            )
                        dbuf.hold_presents()
                        progressive_active = bool(
                            getattr(dbuf, 'progressive_active', False)
                        )

        self._auto_locked = target
        layer._locked_data_level = target
        layer._data_level = target
        layer.corner_pixels = target_corners
        # Prepare the new level's interval cheaply (carry-over + zeros)
        # BEFORE napari re-slices.  Do not gather the multi-GiB backdrop on
        # the Qt thread here: the double buffer keeps the previous texture on
        # screen and ``_prepare_backdrop`` / ``_start_fetch`` schedule the
        # slabbed backdrop repair on a worker.
        scope_fn = getattr(
            self._data[target],
            'progressive_transition_scope',
            contextlib.nullcontext,
        )
        with scope_fn(progressive_active):
            min_coord, max_coord = self._level_interval(target)
            if not np.any(max_coord <= min_coord):
                self._data.set_interval(
                    target,
                    min_coord,
                    max_coord,
                )
            layer.refresh(extent=False)
        return True

    def _release_auto_level(self) -> None:
        """Give level control back to napari (e.g. on 2D or teardown)."""
        self._remove_layer_bbox_provider_3d()
        self._clear_deferred_tile_updates()
        self._pending_auto_level = None
        self._release_level_switch()
        layer = self._layer
        if (
            self._auto_locked is not None
            and not self._user_locked
            and layer._locked_data_level == self._auto_locked
        ):
            layer._locked_data_level = None
            layer._reset_data_level()
            # _reset_data_level cleared the lock state; preserve our flag
            self._auto_locked = None
            # the handover re-slice is a one-time full-pipeline refresh
            # (~300ms on large 2D data): run it as its own event instead
            # of inside whatever handler triggered the release
            QTimer.singleShot(
                0,
                lambda: (
                    None if self._closed else self._layer.refresh(extent=False)
                ),
            )
        else:
            self._auto_locked = None

    # -- fetch passes --

    @property
    def _holding(self) -> bool:
        return time.monotonic() < self._hold_until

    def _on_interaction(self, event=None) -> None:
        """Suspend streaming work while the user interacts.

        Fires on every camera/scrub event. The hold window is extended
        each time; the debounced ``_check`` (which fires once
        interaction settles) ends it. Rate limiting alone does not keep
        interaction smooth on slow GL drivers — any upload or slice
        cascade landing in a drag frame stalls it — so during the hold
        nothing lands at all: fetch workers pause, arriving batches are
        buffered, throttled refreshes defer, and the GLIR upload meter
        holds its carry.
        """
        if self._closed:
            return
        now = time.monotonic()
        if getattr(event, 'type', None) not in (
            'center',
            'angles',
            'mouse_press',
        ):
            self._level_switch_quiet_until = now + self._level_switch_quiet_s
        if (
            self._auto_level_3d
            and not self._user_locked
            and self._viewer.dims.ndisplay == 3
        ):
            # A zoom-out draw can otherwise expand the OLD fine-level ROI
            # before the quiet timer selects its coarser replacement. That
            # stages a multi-GiB full upload which is obsolete immediately.
            # Keep its geometry until _check can commit the final level;
            # same-level pans/rotations retile when this hold is released.
            self._camera_retile_pending = True
            self._layer._defer_locked_tile_updates_3d = True
            self._debounced_check(event)
        if not self._interaction_hold:
            return
        first = not self._holding
        self._hold_until = now + self._hold_s
        if first:
            for limiter in (self._limiter, self._resident_limiter):
                if limiter is not None:
                    limiter.pause()
            self._degrade_render_quality()
        from napari.experimental import _glir_metering

        if _glir_metering.is_installed():
            _glir_metering.hold_uploads_until(self._hold_until)

    def _on_canvas_resize(self, event=None) -> None:
        """Coalesce transient Qt canvas sizes into one final 3D retile."""
        if self._closed:
            return
        self._resize_pending = True
        self._layer._defer_locked_tile_updates_3d = True
        self._on_interaction(event)
        self._debounced_check(event)

    def _clear_deferred_tile_updates(self) -> None:
        """Release both geometry holds once their shared view is resolved."""
        self._resize_pending = False
        self._camera_retile_pending = False
        self._layer._defer_locked_tile_updates_3d = False

    def _on_dims_step_change(self, event=None) -> None:
        """Handle a non-displayed dimension change (e.g. time step).

        Unlike camera interaction, each step is a discrete new view.
        Hold the double buffer so the old frame stays visible through
        the re-slice, cancel the old fetch, and start loading the new
        time step immediately.
        """
        if self._closed:
            return
        # Always hold presents on a step change — even while
        # _holding (camera interaction).  The interaction hold
        # pauses fetch work; the present hold keeps the old frame
        # visible so the re-slice cannot flash zeros.
        dbuf = self._dbuf
        if dbuf is not None and hasattr(dbuf, 'hold_presents'):
            dbuf.hold_presents()
        if self._holding:
            return
        now = time.monotonic()
        if now - self._last_step_change_time < self._step_change_min_interval:
            return
        self._last_step_change_time = now
        self._cancel_active()
        self._degrade_render_quality()
        self._check()

    def _on_visibility_change(self, event=None) -> None:
        """Drop staged GPU work as soon as this layer becomes hidden."""
        if self._closed or self._layer.visible:
            return
        self._cancel_active()
        self._active = None
        self._pending_auto_level = None
        self._clear_deferred_tile_updates()
        self._release_level_switch()
        dbuf = self._dbuf
        if dbuf is not None:
            with contextlib.suppress(Exception):
                dbuf.close()
            self._dbuf = None

    def _degrade_render_quality(self) -> None:
        """Coarsen the raycast step while frames must stay cheap.

        Raycast cost scales inversely with the step size; on a
        saturated GPU the deep command queue behind expensive frames is
        what blocks the main thread in otherwise-cheap GL calls
        (glBufferSubData, glFlush). Applied during interaction AND
        while a texture upload backlog is draining (level switches
        stage a full tile, which the GLIR meter spreads over many
        frames — those frames must be cheap or the drain takes tens of
        seconds). Quality is restored by :meth:`_maybe_restore_quality`
        once interaction has settled and the backlog is gone.
        """
        if self._interactive_step_rate is None or self._saved_step is not None:
            return
        if self._viewer.dims.ndisplay != 3:
            return
        node = self._get_volume_node()
        if node is None:
            return
        try:
            saved = float(node.relative_step_size)
            node.relative_step_size = saved * self._interactive_step_rate
        except Exception:  # noqa: BLE001 # pragma: no cover - node variant
            return
        self._saved_step = (weakref.ref(node), saved)
        # restore is event-driven, not polled: checked at hold end, per
        # delivered batch (_update_node), at pass end, and when the
        # GLIR meter reports its carry fully drained
        from napari.experimental import _glir_metering

        _glir_metering.add_drain_callback(self._on_uploads_drained)

    def _on_uploads_drained(self) -> None:
        """GLIR carry fully drained: swap pending textures, restore LOD."""
        if self._closed:
            return
        presented = False
        node = None
        if self._dbuf is not None:
            node = self._get_display_node()
            if (
                node is not None
                and self._dbuf.matches(node)
                and self._dbuf.dirty
            ):
                with contextlib.suppress(Exception):
                    presented = bool(self._dbuf.present())
        if presented and node is not None:
            # present() catches the former front texture up off-screen,
            # which queues another DATA upload. Request the next draw so
            # bounded replay cannot wait forever on that pre-flush queue.
            with contextlib.suppress(RuntimeError):
                node.update()
        self._maybe_release_level_switch()
        self._release_upload_backpressure()
        if self._pending_auto_level is not None:
            self._level_retry_timer.start()
        self._maybe_restore_quality()

    def _schedule_progressive_present(self) -> None:
        """Retry fallback retirement until the last GLIR upload drains."""
        if (
            self._closed
            or QTimer is None
            or self._progressive_present_retry_scheduled
            or self._dbuf is None
            or not getattr(self._dbuf, 'progressive_fully_resident', False)
        ):
            return
        self._progressive_present_retry_scheduled = True
        self._progressive_present_timer.start()

    def _retry_progressive_present(self) -> None:
        self._progressive_present_retry_scheduled = False
        if self._closed:
            return
        dbuf = self._dbuf
        if dbuf is None or not getattr(dbuf, 'progressive_active', False):
            return
        if not dbuf.progressive_fully_resident:
            return  # further chunk delivery, not repainting, makes progress
        self._update_node()
        if getattr(dbuf, 'progressive_active', False):
            self._schedule_progressive_present()
        self._maybe_restore_quality()

    def _upload_backlog_bytes(self) -> int:
        from napari.experimental import _glir_metering

        if not _glir_metering.is_installed():
            return 0
        pending = _glir_metering.pending_upload_bytes()
        if self._viewer is None:
            return pending
        queued = 0
        for loader in _progressive_loaders(self._viewer):
            dbuf = loader._dbuf
            if dbuf is not None:
                with contextlib.suppress(Exception):
                    queued += dbuf._queued_upload_bytes()
        return pending + queued

    def _maybe_restore_quality(self) -> None:
        """Restore full render quality once frames can afford it."""
        if self._saved_step is None:
            return
        if self._holding and not self._closed:
            return
        if not self._closed and self._dbuf is not None and getattr(
            self._dbuf, 'progressive_active', False
        ):
            return  # the new target is not fully presented yet
        from napari.experimental import _glir_metering

        if not self._closed and (
            self._upload_backlog_bytes()
            > _glir_metering.DEFAULT_FRAME_BUDGET_BYTES
        ):
            return  # still draining a big upload; keep frames cheap
        self._restore_render_quality()

    def _restore_render_quality(self) -> None:
        if self._saved_step is None:
            return
        node_ref, saved = self._saved_step
        self._saved_step = None
        node = node_ref()
        if node is None:
            return
        with contextlib.suppress(Exception):  # pragma: no cover - GL
            node.relative_step_size = saved
            node.update()

    def _end_hold(self) -> None:
        self._hold_until = 0.0
        # quality restores via the poll once the upload backlog (e.g.
        # batches buffered during the drag, or a level switch's full
        # tile) has drained — not the instant the pointer stops
        self._maybe_restore_quality()
        if (
            self._level_switch_owner() is None
            and not self._upload_backpressure_active()
        ):
            for limiter in (self._limiter, self._resident_limiter):
                if limiter is not None:
                    limiter.resume()
        if self._held_batches:
            held, self._held_batches = self._held_batches, []
            for generation, vdata, batch in held:
                # stale generations are dropped inside _on_chunks
                self._on_chunks(generation, vdata, batch)
        if self._held_refresh:
            self._held_refresh = False
            self._refresh()
        self._release_upload_backpressure()

    def _check(self, event=None) -> None:
        """Start a fetch pass if the current view is not fully loaded."""
        if self._closed:
            return
        quiet_remaining = self._level_switch_quiet_until - time.monotonic()
        if (
            quiet_remaining > 0
            and self._auto_level_3d
            and not self._user_locked
            and self._viewer.dims.ndisplay == 3
            and self._serialize_level_switches()
        ):
            self._level_retry_timer.start(
                max(int(np.ceil(quiet_remaining * 1000)), 1),
            )
            return
        layer = self._layer
        retile_pending = self._resize_pending or self._camera_retile_pending
        if not layer.visible:
            self._clear_deferred_tile_updates()
            self._end_hold()
            self._cancel_active()
            return
        auto_level_ready = self._apply_auto_level()
        # Resolve a changed auto-level before replaying batches accumulated
        # during the gesture. _apply_auto_level cancels the superseded
        # generation and clears those batches; replaying them first can stage
        # a multi-GiB patch and starve Qt before latest-wins takes effect.
        self._end_hold()
        if not auto_level_ready:
            # A previous large 3D texture is still being uploaded. The
            # latest target was recorded, so do not start another fetch pass
            # until the upload-drain callback re-enters this check.
            return
        if retile_pending:
            self._clear_deferred_tile_updates()
            if self._viewer.dims.ndisplay == 3:
                # The draw path recorded the final viewport bbox while tile
                # updates were frozen. Repaint once so it applies that brick
                # instead of every intermediate camera/resize geometry.
                self._update_node()
        self._ensure_resident()
        level = int(layer.data_level)
        self._ensure_renderable_corners_3d(level)
        min_coord, max_coord = self._level_interval(level)
        if np.any(max_coord <= min_coord):
            return
        if level == self._resident_level and self._resident_worker is not None:
            # The coarsest level is being filled by the resident worker.
            return
        view_key = (level, tuple(min_coord), tuple(max_coord))
        dbuf = self._dbuf
        target_replaced = (
            dbuf is not None
            and getattr(dbuf, 'progressive_active', False)
            and self._active_progressive_texture != (dbuf, id(dbuf._back))
        )
        if view_key == self._active and not target_replaced:
            # A pass for exactly this view is in flight or already done.
            if self._needs_final_reconcile and self._worker is None:
                self._needs_final_reconcile = False
                if self._dbuf is not None:
                    # every chunk of the pass was patched, so the GPU
                    # texture already matches what this refresh would
                    # upload — skip the redundant full-tile upload and
                    # let the refresh only fix slice state/thumbnail
                    self._dbuf.suppress_next_full_upload()
                self._refresh(final=True, force=True)
            return
        self._start_fetch(level, min_coord, max_coord)

    def _ensure_renderable_corners_3d(self, level: int) -> None:
        """Retile 3D corner pixels whose crop no GL driver could load.

        Whatever path produced them (level switches mid-interaction,
        stale slices, external corner writes), corners spanning far more
        than the 3D tile budget yield a texture the driver refuses —
        vispy then samples the zero texture and the canvas goes black.
        Rewrite such corners into a view-centered tile through the same
        tiling used by locked/auto level selection. Belt and braces: the
        corner-producing paths are individually capped, but a black
        canvas is bad enough to deserve a final guard.
        """
        if self._viewer.dims.ndisplay != 3:
            return
        layer = self._layer
        corners_fn = getattr(layer, '_corners_for_locked_level', None)
        tile_bytes = getattr(layer, '_tile_max_bytes_3d', None)
        if corners_fn is None or tile_bytes is None:
            return
        displayed = list(layer._slice_input.displayed)
        if len(displayed) not in (2, 3):
            return
        span = (
            layer.corner_pixels[1, displayed]
            - layer.corner_pixels[0, displayed]
            + 1
        )
        # Per-axis limit first, whatever the total byte count. A layer
        # with fewer than three dimensions is displayed in 3D as a
        # single-plane volume, so a wide 2D level ends up as a
        # (1, H, W) texture: napari refuses to downsample multiscale
        # data and raises out of the set_data callback, leaving the
        # volume node on its placeholder texture. Every later draw then
        # uploads that empty texture and floods the log with GL errors.
        if self._clamp_corners_to_axis_limit(level, displayed, span):
            return
        if len(displayed) != 3:
            return
        # VisPy uploads uint8 as r8 (1 byte), uint16 as r16 (2 bytes),
        # and other scalar volume types as float32 (4 bytes).
        tex_itemsize = _texture_dtype_itemsize_3d(self._data.dtype)
        crop_bytes = int(np.prod(span, dtype=np.int64)) * tex_itemsize
        # allowance: levels within the interval budget legitimately
        # render whole (the tiling's own shortcut), and quantized tiles
        # exceed the tile budget a little — only corners clearly beyond
        # both are rewritten
        allowance = max(4 * int(tile_bytes), int(self._interval_max_bytes))
        if crop_bytes <= allowance:
            return
        bbox = self._camera_bbox_level0(displayed)
        view_dir = getattr(layer, '_view_direction_data', lambda _d: None)(
            displayed,
        )
        with contextlib.suppress(Exception):
            corners = corners_fn(level, displayed, bbox, view_dir)
            if not np.array_equal(corners, layer.corner_pixels):
                LOGGER.warning(
                    'progressive loading: 3D corner pixels span %.0f MB '
                    'of texture (tile budget %.0f MB); retiling to keep '
                    'the texture loadable',
                    crop_bytes / 1e6,
                    tile_bytes / 1e6,
                )
                layer.corner_pixels = corners

    def _on_ndisplay_change(self, event=None) -> None:
        """Keep the crop loadable across a 2D/3D switch.

        Runs on the event itself rather than the debounced check: the
        re-slice for the new display mode happens immediately, and an
        oversized volume upload raises out of napari's ``set_data``
        callback (multiscale data is never downsampled), which leaves
        the volume node on an empty placeholder texture.
        """
        if self._closed or self._viewer.dims.ndisplay != 3:
            return
        layer = self._layer
        displayed = list(layer._slice_input.displayed)
        if len(displayed) not in (2, 3):
            return
        with contextlib.suppress(Exception):
            span = (
                layer.corner_pixels[1, displayed]
                - layer.corner_pixels[0, displayed]
                + 1
            )
            self._clamp_corners_to_axis_limit(
                int(layer.data_level), displayed, span
            )

    def _clamp_corners_to_axis_limit(
        self, level: int, displayed: list[int], span: np.ndarray
    ) -> bool:
        """Shrink corner pixels exceeding the driver's 3D texture limit.

        Returns True when the corners were rewritten (or could not be
        checked), meaning the caller should not apply its own byte-budget
        retiling on top.

        The tile-byte budget alone does not catch this: a 2976 x 7200
        uint8 level is only 21 MB, comfortably inside the budget, yet
        no driver will load it as a 3D texture.
        """
        try:
            from napari._vispy.utils.gl import get_max_texture_sizes

            _, gl_max_3d = get_max_texture_sizes()
        except Exception:  # noqa: BLE001
            return False
        if gl_max_3d is None or not np.any(span > gl_max_3d):
            return False
        layer = self._layer
        level_shape = np.take(np.asarray(layer.level_shapes[level]), displayed)
        extent = np.minimum(np.minimum(span, gl_max_3d), level_shape)
        lo = layer.corner_pixels[0, displayed]
        center = lo + span / 2.0
        new_lo = np.clip(
            (center - extent / 2).astype(int),
            0,
            np.maximum(level_shape - extent, 0),
        )
        corners = layer.corner_pixels.copy()
        corners[0, displayed] = new_lo
        corners[1, displayed] = new_lo + extent - 1
        if not np.array_equal(corners, layer.corner_pixels):
            LOGGER.warning(
                'progressive loading: %s crop exceeds the 3D texture '
                'limit of %d; rendering a %s region instead',
                tuple(int(s) for s in span),
                int(gl_max_3d),
                tuple(int(e) for e in extent),
            )
            layer.corner_pixels = corners
        return True

    def _backdrop_level(
        self,
        level: int,
        min_coord,
        max_coord,
        data=None,
    ) -> int | None:
        """Pick the best level to initialize newly exposed regions from.

        Prefers the level closest in resolution to ``level`` whose resident
        data fully covers the requested region — usually the level that was
        just displayed, so a resolution switch keeps the previous data on
        screen until the new chunks arrive. Falls back to the coarsest
        level with any loaded data.

        ``data`` overrides the pyramid to read: worker threads pass the
        snapshot they took before starting, so a concurrent :meth:`close`
        cannot pull the sources out from under them.
        """
        data = self._data if data is None else data
        n_levels = len(data)
        factors = data._scale_factors
        ndim = data.ndim
        candidates = sorted(
            (c for c in range(n_levels) if c != level),
            key=lambda c: (abs(c - level), c),
        )
        fallback = None
        for cand in candidates:
            src = data[cand]
            if not src.loaded_chunks:
                continue
            cand_min = [
                int(
                    np.floor(
                        min_coord[d] * factors[level][d] / factors[cand][d],
                    ),
                )
                for d in range(ndim)
            ]
            cand_max = [
                int(
                    np.ceil(
                        max_coord[d] * factors[level][d] / factors[cand][d],
                    ),
                )
                for d in range(ndim)
            ]
            cand_min = np.clip(cand_min, 0, src.shape)
            cand_max = np.clip(cand_max, 0, src.shape)
            if src.covers(cand_min, cand_max):
                return cand
            if cand == n_levels - 1:
                fallback = cand
        return fallback

    def _on_set_data(self, event=None) -> None:
        """Fast path keeping the canvas filled across level switches.

        napari re-slices immediately when it changes the data level, often
        before any fetch pass has prepared that level's interval — the
        slice then materializes zeros. Detect that here and schedule a
        backdrop (outside the event emission stack) so at most one blank
        frame is shown.
        """
        if self._closed or not self._layer.visible:
            return
        if self._level_switch_claimed:
            # The vispy layer handler runs before this callback, so the new
            # level's full texture rewrite has now been staged.
            self._level_switch_staged = True
        dbuf = self._dbuf
        if dbuf is not None and hasattr(dbuf, 'capture_transform'):
            # napari's vispy layer (connected before this handler) just
            # staged the new tile AND applied its matrix; capture the
            # matrix as pending and restore the front-matching one so
            # the still-rendered old tile never draws misplaced. Runs
            # inside the emission — nothing can paint in between.
            dbuf.capture_transform()
            with contextlib.suppress(Exception):
                activated = dbuf.activate_progressive_reshape()
                if activated and getattr(
                    dbuf, 'progressive_seeded_full', False
                ):
                    dbuf.finish_progressive_reshape()
                    from napari.experimental import _glir_metering

                    _glir_metering.add_drain_callback(
                        self._on_uploads_drained
                    )
                    self._schedule_progressive_present()
        self._maybe_release_level_switch()
        self._schedule_upload_backpressure_reconcile()
        if dbuf is not None and getattr(dbuf, 'progressive_ready', False):
            # The shader now samples the old LOD wherever the target's
            # residency mask is empty.  A CPU/GPU full-tile backdrop would
            # only recreate the multi-GiB upload this path is designed to
            # eliminate.
            return
        if self._backdrop_pending:
            return
        level = int(self._layer.data_level)
        min_coord, max_coord = self._level_interval(level)
        if np.any(max_coord <= min_coord):
            return
        if self._data[level].covers(min_coord, max_coord):
            return
        if self._sync_backdrop_2d(level, min_coord, max_coord):
            return
        self._backdrop_pending = True
        QTimer.singleShot(0, self._prepare_backdrop)

    def _sync_backdrop_2d(self, level, min_coord, max_coord) -> bool:
        """Backdrop a just-sliced empty 2D level before it can paint.

        A level switch slices the new level's VirtualData before any
        pass has prepared its interval, so the node receives zeros; the
        deferred ``_prepare_backdrop`` refresh races the paint event and
        sometimes loses — a visible black flash between scales. Here,
        still inside the ``set_data`` emission (so before any paint),
        the interval is filled from a coarser level (a memory copy —
        cheap for a 2D view region) and the texture is patched directly,
        skipping the slicing pipeline, which must not re-enter. Returns
        False (caller falls back to the deferred path) when the GPU
        patch cannot be validated, e.g. in 3D where this path is not
        used.
        """
        if self._viewer.dims.ndisplay != 2:
            return False
        vdata = self._data[level]
        if vdata.ndim < 2:
            return False
        # Only the on-screen region is prepared here — the slice (and
        # texture) extend a render margin beyond the viewport, and an
        # upsampling gather plus pixel copy of the full margin-sized
        # tile costs tens of ms on the main thread. The margin starts
        # as (invisible) zeros and is repaired off-thread below.
        view_min, view_max = self._viewport_box_2d(level, min_coord, max_coord)
        try:
            self._data.set_interval(level, min_coord, max_coord)
            self._backdrop_fill_layered(level, view_min, view_max)
        except Exception:  # noqa: BLE001 # pragma: no cover - degenerate
            return False
        patched = self._patch_texture_region(
            vdata,
            [int(c) for c in view_min],
            [int(c) for c in view_max],
        )
        if not patched:
            # validation failed (e.g. cold start: the node's texture
            # re-spec is still deferred to its first draw, so shapes
            # don't match) — push the backdrop crop through set_data,
            # which handles the re-spec itself
            patched = self._set_node_data_from_hyperslice(vdata)
        if patched:
            # writes staged into the back texture; swap it in now so
            # the very next paint shows the backdrop, not the zeros
            self._update_node()
            # the texture now equals the hyperslice; if the fetch pass
            # starts on this same interval, its forced backdrop refresh
            # may skip the redundant full-tile upload
            self._synced_backdrop_key = (
                level,
                tuple(int(c) for c in min_coord),
                tuple(int(c) for c in max_coord),
            )
            # backfill the off-screen margin on a worker thread
            self._repair_backdrop()
        return patched

    def _backdrop_fill_layered(self, level, lo, hi, data=None) -> bool:
        """Fill unloaded regions of ``[lo, hi)`` from every level with
        useful resident data, coarsest first so finer sources overwrite
        their overlap.

        Unlike :meth:`_backdrop_level` (which requires one fully
        covering source), this reuses *partially* covering levels —
        including levels finer than the target, so zooming back out
        reuses already-fetched detail instead of restarting from the
        coarsest level.

        ``data`` overrides the pyramid to read; see
        :meth:`_backdrop_level`.
        """
        data = self._data if data is None else data
        if len(data) == 0:
            # close() drops the pyramid to release the resident level's
            # memory, and a repair worker runs a plain function that
            # quit() cannot interrupt — so teardown can land here.
            return False
        n_levels = len(data)
        factors = data._scale_factors
        ndim = data.ndim
        # single-cover shortcut: when the closest-resolution source
        # fully covers the region, one gather suffices — layering
        # coarse->fine would run one gather per level with data, all
        # but the last overwritten
        full = self._backdrop_level(level, lo, hi, data=data)
        if full is not None and full != level:
            src = data[full]
            cand_lo = [
                int(np.floor(lo[d] * factors[level][d] / factors[full][d]))
                for d in range(ndim)
            ]
            cand_hi = [
                int(np.ceil(hi[d] * factors[level][d] / factors[full][d]))
                for d in range(ndim)
            ]
            if src.covers(
                np.clip(cand_lo, 0, src.shape),
                np.clip(cand_hi, 0, src.shape),
            ):
                with contextlib.suppress(Exception):
                    return bool(
                        data.fill_unloaded_from(
                            level,
                            full,
                            region=(list(lo), list(hi)),
                        ),
                    )
        wrote = False
        # high index = coarse; iterate coarse -> fine, skipping target
        for cand in range(n_levels - 1, -1, -1):
            if cand == level:
                continue
            src = data[cand]
            if not src.loaded_chunks:
                continue
            with src.lock:
                if src._min_coord is None:
                    continue
                src_min = [int(c) for c in src._min_coord]
                src_max = [int(c) for c in src._max_coord]
            # source interval expressed in target-level coordinates
            ratio = [factors[cand][d] / factors[level][d] for d in range(ndim)]
            region_lo = [
                max(int(lo[d]), int(np.ceil(src_min[d] * ratio[d])))
                for d in range(ndim)
            ]
            region_hi = [
                min(int(hi[d]), int(np.floor(src_max[d] * ratio[d])))
                for d in range(ndim)
            ]
            if any(b <= a for a, b in zip(region_lo, region_hi, strict=True)):
                continue
            with contextlib.suppress(Exception):
                wrote = (
                    data.fill_unloaded_from(
                        level,
                        cand,
                        region=(region_lo, region_hi),
                    )
                    or wrote
                )
        return wrote

    def _viewport_box_2d(self, level, min_coord, max_coord):
        """The visible (no-margin) region of ``level``, clamped to the
        given interval. Non-displayed dims keep the interval's bounds
        (the current-step slab). Falls back to the full interval when no
        viewport bbox has been recorded yet."""
        lo = [int(c) for c in min_coord]
        hi = [int(c) for c in max_coord]
        bbox = getattr(self._layer, '_last_data_bbox', None)
        displayed = tuple(self._layer._slice_input.displayed)
        if bbox is None or bbox[0] != displayed or len(displayed) != 2:
            return lo, hi
        factors = np.take(
            np.asarray(self._data._scale_factors[level], dtype=float),
            list(displayed),
        )
        corners = np.asarray(bbox[1], dtype=float) / factors
        for i, d in enumerate(displayed):
            view_lo = int(max(np.floor(corners[0, i]), lo[d]))
            view_hi = int(min(np.ceil(corners[1, i]) + 1, hi[d]))
            if view_hi <= view_lo:
                return [int(c) for c in min_coord], [int(c) for c in max_coord]
            lo[d], hi[d] = view_lo, view_hi
        return lo, hi

    def _set_node_data_from_hyperslice(self, vdata: VirtualData) -> bool:
        """Replace the node's data with the current corner-pixels crop
        (at the current step of every non-displayed dim)."""
        node = self._get_display_node(2)
        if node is None:
            return False
        plane = self._displayed_plane(int(self._layer.data_level))
        if plane is None:
            return False
        displayed, steps = plane
        if len(displayed) != 2:
            return False
        corners = self._layer.corner_pixels
        translate = vdata.translate
        displayed_set = set(displayed)
        src = tuple(
            steps[d] - int(translate[d])
            if d in steps
            else slice(
                int(corners[0, d]) - int(translate[d]),
                int(corners[1, d]) + 1 - int(translate[d]),
            )
            if d in displayed_set
            else slice(0, int(vdata.shape[d]))
            for d in range(vdata.ndim)
        )
        try:
            from napari._vispy.utils.gl import fix_data_dtype

            with vdata.lock:
                crop = np.ascontiguousarray(vdata.hyperslice[src])
            if crop.ndim not in (2, 3) or 0 in crop.shape:
                return False
            gl_max = self._gl_max_texture_size_2d
            if gl_max is not None and any(s > gl_max for s in crop.shape[:2]):
                # a texture this large cannot be allocated (GLError);
                # the normal pipeline downsamples oversize slices
                return False
            node.set_data(fix_data_dtype(crop))
        except Exception:  # noqa: BLE001 # pragma: no cover - GL mismatch
            return False
        return True

    def _prepare_backdrop(self) -> None:
        self._backdrop_pending = False
        if self._closed or not self._layer.visible:
            return
        if self._dbuf is not None and getattr(
            self._dbuf, 'progressive_active', False
        ):
            return
        level = int(self._layer.data_level)
        min_coord, max_coord = self._level_interval(level)
        if np.any(max_coord <= min_coord):
            return
        if self._data[level].covers(min_coord, max_coord):
            return
        # Set the interval cheap (carry-over + zeros): the full-tile
        # upsample gather scales with the tile cap (200ms+ on the main
        # thread at 33 MB), and a fetch pass with this same shape
        # usually follows anyway. 2D fills the visible region
        # synchronously (bounded work; usually a no-op right after
        # _sync_backdrop_2d); the off-screen margin fills on the repair
        # worker. In 3D carried-over content plus the double buffer
        # keep the canvas filled until repaired content presents.
        self._data.set_interval(level, min_coord, max_coord)
        if self._viewer.dims.ndisplay == 2:
            with contextlib.suppress(Exception):
                self._backdrop_fill_layered(
                    level,
                    [int(c) for c in min_coord],
                    [int(c) for c in max_coord],
                )
        dbuf = self._dbuf
        if dbuf is not None and hasattr(dbuf, 'hold_presents'):
            # the refresh below stages zeros + carry-over; keep the
            # front on screen until the repair worker lands content
            dbuf.hold_presents()
        self._repair_backdrop()
        self._refresh(force=True)

    def _start_fetch(self, level: int, min_coord, max_coord) -> None:
        if not self._chunk_warned:
            self._chunk_warned = True
            _warn_if_chunks_suboptimal(self._data)
        self._cancel_active()
        vdata = self._data[level]

        # Set the interval cheap (carry-over + zeros): the backdrop
        # upsample gather is too much main-thread time at pass start
        # (the whole 16 MB tile in 3D; interval-sized regions in 2D).
        # 2D fills the visible region synchronously (bounded work, and
        # usually already done by _sync_backdrop_2d — refilling skips
        # nothing visible since fills are idempotent over unloaded
        # chunks); everything else fills on the repair worker. In 3D
        # the double buffer keeps rendering the previous tile until the
        # filled content presents.
        self._data.set_interval(level, min_coord, max_coord)
        if self._viewer.dims.ndisplay == 2:
            # the FULL interval, synchronously. Restricting this to the
            # recorded viewport box is tempting (4x less work with the
            # render margin) but wrong: that box comes from the last
            # rendered slice and lags the camera exactly during fast
            # pans/zooms, leaving freshly exposed screen area unfilled
            # (black) until a repair lands. Coverage beats the saved
            # milliseconds.
            with contextlib.suppress(Exception):
                self._backdrop_fill_layered(
                    level,
                    [int(c) for c in min_coord],
                    [int(c) for c in max_coord],
                )
        progressive_transition = self._dbuf is not None and getattr(
            self._dbuf, 'progressive_active', False
        )
        self._active = (level, tuple(min_coord), tuple(max_coord))
        self._active_progressive_texture = (
            (self._dbuf, id(self._dbuf._back))
            if progressive_transition
            else None
        )

        # A fresh GPU target starts empty even when a cancelled pass already
        # populated all CPU chunks. Replay those chunks from RAM as well.
        queue = self._stage_queue(
            level,
            include_loaded=progressive_transition
            and not self._dbuf.progressive_seeded_full,
        )
        self._chunks_done = 0
        self._chunks_total = len(queue)

        if not queue:
            # Everything visible is already resident (e.g. carried over
            # from the previous interval); make sure the canvas shows it.
            # Release any present veto BEFORE the refresh: the resident
            # content is real, and in 2D the re-slice presents inline —
            # a lingering step-change hold would veto it with nothing
            # left to retry.
            dbuf = self._dbuf
            if dbuf is not None and getattr(
                dbuf, 'progressive_active', False
            ):
                dbuf.finish_progressive_reshape()
                from napari.experimental import _glir_metering

                _glir_metering.add_drain_callback(self._on_uploads_drained)
                self._schedule_progressive_present()
                self._update_node()
                return
            if dbuf is not None and hasattr(dbuf, 'release_presents'):
                dbuf.release_presents()
                # In 3D the refresh triggers an async re-slice that
                # stages data into the back buffer via set_data_staged.
                # Without a fetch worker there is no _on_fetch_finished
                # to present the staged content; the GLIR drain callback
                # swaps the back buffer in once its uploads complete.
                from napari.experimental import _glir_metering

                _glir_metering.add_drain_callback(self._on_uploads_drained)
            self._refresh(final=True)
            # present anything already staged (sync 2D re-slices land
            # inside the refresh; async 3D content presents on drain)
            self._update_node()
            return

        stages = [(level, queue)]
        if self._coarse_first and not progressive_transition:
            stages = self._ladder_stages(level, min_coord, max_coord) + stages

        LOGGER.debug(
            'starting fetch pass: level=%d interval=%s stages=%s',
            level,
            vdata.interval,
            [(lvl, len(q)) for lvl, q in stages],
        )

        self._generation += 1
        generation = self._generation
        self._chunks_done = 0
        self._chunks_total = sum(len(q) for _, q in stages)
        self._pass_all_patched = True
        self._needs_final_reconcile = False
        if self._dbuf is not None:
            # a new pass invalidates any pending "texture already
            # matches" assertion from a previous reconcile
            self._dbuf._suppress_full = False
        self._pbar = self._make_progress(
            self._chunks_total,
            f'{self._layer.name}: loading level {level}',
        )

        # Attach the texture double buffer BEFORE the backdrop refresh
        # below, so the pass's first full-tile upload (and any tile
        # reallocation) is staged off the rendered path instead of
        # re-specifying the bound texture in place.
        if self._double_buffer:
            node = self._get_display_node()
            if (
                node is not None
                and getattr(node, '_texture', None) is not None
            ):
                with contextlib.suppress(Exception):
                    self._ensure_dbuf(node)

        # Show carried-over and backdrop content before the first chunk
        # arrives so the canvas is never empty while fetching. This is
        # a full-tile texture upload: keep frames cheap while the GLIR
        # meter drains it (quality restores once the backlog is gone).
        # When the synchronous backdrop already patched this exact
        # interval, the GPU texture equals the hyperslice (patches and
        # full refreshes both preserve that) — skip the redundant
        # full-tile upload; the refresh still fixes slice state.
        if (
            not progressive_transition
            and self._dbuf is not None
            and self._synced_backdrop_key == (
            level,
            tuple(min_coord),
            tuple(max_coord),
            )
        ):
            self._dbuf.suppress_next_full_upload()
        self._synced_backdrop_key = None
        dbuf = self._dbuf
        if (
            not progressive_transition
            and dbuf is not None
            and hasattr(dbuf, 'hold_presents')
        ):
            # this pass-start rewrite is zeros + carry-over until the
            # repair worker lands its backdrop; the front (previous
            # tile, correctly placed via the transform hold) renders
            # meanwhile
            dbuf.hold_presents()
        self._degrade_render_quality()
        if not progressive_transition:
            # Capture the committed fetch generation and attached buffer,
            # not the pre-pass state that is superseded just above.
            self._repair_backdrop()
            self._refresh(force=True)

        self._limiter = self._make_limiter()
        self._stages = stages
        self._start_stage(generation, 0)

    def _stage_queue(
        self,
        level: int,
        region=None,
        *,
        include_loaded: bool = False,
    ) -> list[tuple[slice, ...]]:
        """Missing chunks of ``level``'s interval, in priority order.

        ``region`` restricts the queue to a sub-region of the interval
        (ladder stages fetch only the view's footprint at their level,
        not whatever else the level keeps resident).
        ``include_loaded`` includes CPU-resident keys for a new empty GPU
        target; the worker will pack these from the cached interval.
        """
        vdata = self._data[level]
        interval = region if region is not None else vdata.interval
        if interval is None:
            return []
        keys = chunk_slices(vdata, interval=interval)
        if self._viewer.dims.ndisplay == 3:
            queue = self._prioritize_3d(level, keys, interval)
        else:
            queue = chunk_priority_2D(keys, interval[0], interval[1])
        return [
            key
            for key in queue
            if include_loaded or _chunk_id(key) not in vdata.loaded_chunks
        ]

    def _ladder_stages(
        self,
        target: int,
        min_coord,
        max_coord,
    ) -> list[tuple[int, list]]:
        """Fetch stages for the levels between the resident coarsest and
        the target, coarsest first.

        Resolving a fresh view coarse-to-fine keeps the display
        sharpening while a slow target level streams: each rung's
        chunks arrive quickly (counts shrink geometrically with
        coarseness) and are upsampled into the target's unloaded
        regions (:meth:`_on_intermediate_chunks`), replacing the
        coarsest-level backdrop step by step.
        """
        stages: list[tuple[int, list]] = []
        factors = self._data._scale_factors
        ndim = self._data.ndim
        # a resident backdrop keeps every freshly created ladder
        # interval showing real content from the start, so the layered
        # backdrop fills can never source zeros from it
        resident_loaded = bool(self._data[self._resident_level].loaded_chunks)
        for lvl in range(self._resident_level - 1, target, -1):
            vdata = self._data[lvl]
            ratio = [factors[target][d] / factors[lvl][d] for d in range(ndim)]
            region_min = np.array(
                [int(np.floor(min_coord[d] * ratio[d])) for d in range(ndim)],
                dtype=np.int64,
            )
            region_max = np.array(
                [int(np.ceil(max_coord[d] * ratio[d])) for d in range(ndim)],
                dtype=np.int64,
            )
            region_min = np.clip(region_min, 0, vdata.shape)
            region_max = np.clip(region_max, 0, vdata.shape)
            if np.any(region_max <= region_min):
                continue
            region_min, region_max = self._clamp_interval(
                vdata,
                region_min,
                region_max,
            )
            if not vdata.covers(region_min, region_max):
                # never clobber a level's already-fetched data with a
                # smaller interval (scrolling back would re-show coarse
                # content): grow to the union when the budget allows
                new_min, new_max = region_min, region_max
                existing = vdata.interval
                if existing is not None:
                    union_min = np.minimum(new_min, existing[0])
                    union_max = np.maximum(new_max, existing[1])
                    c_min, c_max = self._clamp_interval(
                        vdata,
                        union_min,
                        union_max,
                    )
                    if np.all(c_min <= region_min) and np.all(
                        region_max <= c_max,
                    ):
                        new_min, new_max = c_min, c_max
                self._data.set_interval(
                    lvl,
                    new_min,
                    new_max,
                    backdrop_level=self._resident_level
                    if resident_loaded
                    else None,
                )
            queue = self._stage_queue(lvl, region=(region_min, region_max))
            if queue:
                stages.append((lvl, queue))
        return stages

    def _start_stage(self, generation: int, index: int) -> None:
        level, queue = self._stages[index]
        self._stage_index = index
        vdata = self._data[level]
        final_stage = index == len(self._stages) - 1

        apply = partial(_apply_chunk, vdata)

        def pack(keys, vdata=vdata):
            # worker thread: precompute the contiguous union-region block
            # for the coalesced GPU upload, so the main thread never
            # copies pixel data
            return keys, _pack_upload_block(vdata, keys)

        def is_loaded(key):
            with vdata.lock:
                return _chunk_id(key) in vdata.loaded_chunks

        use_pack = (
            final_stage
            and self._texture_patching
            and self._viewer.dims.ndisplay in (2, 3)
            and vdata.ndim >= self._viewer.dims.ndisplay
        )
        worker = _fetch_chunks(
            vdata.array,
            queue,
            num_workers=self._fetch_workers,
            apply=apply,
            pack=pack if use_pack else None,
            limiter=self._limiter,
            is_loaded=is_loaded,
        )
        worker.yielded.connect(
            lambda batch: self._on_chunks(generation, vdata, batch),
        )
        worker.finished.connect(
            lambda: self._on_stage_finished(generation, index),
        )
        self._worker = worker
        worker.start()

    def _on_stage_finished(self, generation: int, index: int) -> None:
        if generation != self._generation or self._closed:
            return
        if index + 1 < len(self._stages):
            # fold the finished rung into the rendered level off-thread
            # (per-batch folds are skipped while a repair is running)
            self._repair_backdrop()
            self._start_stage(generation, index + 1)
        else:
            self._on_fetch_finished(generation)

    def _prioritize_3d(self, level, keys, interval):
        camera = self._viewer.scene.camera
        factors = np.asarray(self._data._scale_factors[level])
        displayed = list(self._layer._slice_input.displayed)[-3:]
        if len(displayed) < 3:
            # mid ndisplay transition: displayed dims not 3D yet
            return chunk_priority_2D(keys, interval[0], interval[1])
        layer_scale = np.take(
            np.asarray(self._layer.scale, dtype=float),
            displayed,
        )
        camera_center = np.asarray(camera.center, dtype=float) / (
            np.take(factors, displayed) * np.maximum(layer_scale, 1e-12)
        )
        # chunk_priority_3D sanitizes degenerate camera state internally
        return chunk_priority_3D(
            keys,
            interval[0],
            interval[1],
            camera_center=camera_center,
            view_direction=camera.view_direction,
        )

    def _make_progress(self, total: int, description: str):
        """Best-effort progress bar shown in the napari activity dock.

        Disabled in 3D: the chunk fill-in is visible feedback there, and
        Qt progress updates call processEvents(), which costs main-thread
        time precisely when streaming is busiest.
        """
        if total < PROGRESS_MIN_CHUNKS:
            return None
        if self._viewer.dims.ndisplay == 3:
            return None
        try:
            return progress(total=total, desc=description)
        except Exception:  # noqa: BLE001 # pragma: no cover - cosmetic
            return None

    @staticmethod
    def _close_progress(pbar) -> None:
        if pbar is not None:
            with contextlib.suppress(Exception):
                pbar.close()

    def _advance_progress(
        self,
        count: int = 1,
        resident: bool = False,
    ) -> None:
        """Accumulate progress for the timer-driven flush.

        ``QtLabeledProgressBar.setValue`` runs ``processEvents()``;
        calling it from a chunk handler re-enters the event loop *inside*
        that handler, nesting queued chunk deliveries and repaints there
        (the dominant 2D streaming stall on slow GL stacks). Chunk
        handlers only increment counters; the Qt update runs from a
        timer at the top of the event loop.
        """
        if resident:
            self._resident_pbar_pending += count
        else:
            self._pbar_pending += count
        if self._closed or self._pbar_scheduled:
            return
        now = time.monotonic()
        if now - self._pbar_last_flush < 0.2:
            # ~5 flushes/s: the next batch after the window flushes,
            # and the pass-end close covers the tail
            return
        self._pbar_last_flush = now
        self._pbar_scheduled = True
        try:
            # zero-delay one-shot: fires on the next event-loop pass
            # (outside any chunk handler) and self-disposes, so nothing
            # outlives the loader
            QTimer.singleShot(0, self._flush_progress)
        except Exception:  # noqa: BLE001 # pragma: no cover - no Qt
            self._pbar_scheduled = False

    def _flush_progress(self) -> None:
        """Deferred callback: push accumulated counts to the Qt bars."""
        self._pbar_scheduled = False
        if self._closed or self._pbar_flushing:
            return
        self._pbar_flushing = True
        try:
            for pbar, attr in (
                (self._pbar, '_pbar_pending'),
                (self._resident_pbar, '_resident_pbar_pending'),
            ):
                count = getattr(self, attr)
                if count:
                    setattr(self, attr, 0)
                    if pbar is not None:
                        with contextlib.suppress(Exception):
                            pbar.update(count)
        finally:
            self._pbar_flushing = False

    def _make_limiter(self) -> _FetchRateLimiter:
        limiter = _FetchRateLimiter(self._max_bytes_per_second)
        if (
            self._holding
            or self._level_switch_owner() is not None
            or self._upload_backpressure_active()
        ):
            limiter.pause()
        return limiter

    def _cancel_active(self) -> None:
        self._generation += 1
        self._repair_again = False
        self._stages = []
        self._held_batches.clear()  # all stale now
        self._upload_held_batches.clear()
        if self._limiter is not None:
            # wake workers sleeping on rate pacing so the pass winds
            # down promptly
            self._limiter.cancel()
            self._limiter = None
        if self._worker is not None:
            self._worker.quit()
            self._worker = None
        self._active = None
        self._active_progressive_texture = None
        self._close_progress(self._pbar)
        self._pbar = None
        self._pbar_pending = 0
        self._schedule_upload_backpressure_reconcile()

    def _on_chunks(
        self,
        generation: int,
        vdata: VirtualData,
        batch,
        *,
        _from_upload_replay: bool = False,
    ) -> None:
        """Handle a batch of fetched chunks (already applied off-thread)."""
        if generation != self._generation or self._closed:
            return
        if self._holding:
            # interaction in progress: no GPU patches, no refreshes, no
            # progress churn; _end_hold replays these once it settles
            self._held_batches.append((generation, vdata, batch))
            return
        block = None
        if isinstance(batch, tuple):
            batch, block = batch
        target = (
            self._active[0]
            if self._active is not None
            else int(self._layer.data_level)
        )
        if vdata.scale_level == target and self._viewer.dims.ndisplay == 3:
            from napari.experimental import _glir_metering

            high_water = 4 * _glir_metering.DEFAULT_FRAME_BUDGET_BYTES
            if (
                not _from_upload_replay
                and (
                    self._upload_backpressure_active()
                    or self._upload_backlog_bytes() >= high_water
                )
            ):
                packed = (batch, block) if block is not None else batch
                self._upload_held_batches.append(
                    (generation, vdata, packed),
                )
                self._engage_upload_backpressure()
                return
        self._chunks_done += len(batch)
        if self._pbar is not None:
            self._advance_progress(len(batch))
        if vdata.scale_level != target:
            # a coarse-first ladder stage: not rendered directly — fold
            # it into the target level's backdrop instead
            self._on_intermediate_chunks(vdata, batch)
            return
        final = self._chunks_done >= self._chunks_total
        if final:
            self._close_progress(self._pbar)
            self._pbar = None
        # While the pass is streaming, patched chunks keep the GPU texture
        # identical to what a pipeline refresh would produce: each batch
        # is one coalesced partial upload, and the only full re-slice +
        # re-upload runs once per pass — at its start (backdrop) and,
        # deferred to idle, after its end. Mid-pass full uploads were the
        # main remaining UI stalls on slow GL drivers.
        patched = self._texture_patching and self._patch_texture_batch(
            vdata,
            batch,
            block=block,
        )
        if not patched:
            self._pass_all_patched = False
            self._refresh(final=final)
            return
        now = time.monotonic()
        if final:
            self._update_node()
            self._schedule_progressive_present()
            if self._pass_all_patched:
                # The texture already shows every chunk. Defer the full
                # consistency refresh (thumbnail, slice state) to the
                # next interaction, where it folds into the pass-start
                # refresh instead of stalling the moment loading ends.
                self._needs_final_reconcile = True
            else:
                self._refresh(final=True)
        elif now - self._last_node_update >= max(
            self._refresh_interval_s,
            0.05,
        ):
            self._last_node_update = now
            self._update_node()

    def _on_intermediate_chunks(self, vdata: VirtualData, batch) -> None:
        """Fold a ladder stage's fresh chunks into the rendered level.

        Intermediate levels are never rendered directly: their payoff is
        upsampling into the target level's not-yet-loaded chunks,
        replacing the coarser backdrop there so the view sharpens level
        by level while the target fetch streams. The fold runs on the
        repair worker: the gather never blocks the GUI thread (drag
        events during streaming stay responsive), and the repair's
        layered coarsest-first fill means a partially loaded rung can
        never write content coarser than what is already shown. Folds
        coalesce naturally — repairs run one at a time — and the stage
        end triggers a final one for anything skipped.
        """
        if self._dbuf is not None and getattr(
            self._dbuf, 'progressive_active', False
        ):
            return
        if batch:
            self._repair_backdrop()

    def _on_fetch_finished(self, generation: int) -> None:
        if generation != self._generation or self._closed:
            return
        self._worker = None
        dbuf = self._dbuf
        if dbuf is not None and getattr(dbuf, 'progressive_active', False):
            dbuf.finish_progressive_reshape()
            from napari.experimental import _glir_metering

            _glir_metering.add_drain_callback(self._on_uploads_drained)
            self._schedule_progressive_present()
        if dbuf is not None and hasattr(dbuf, 'release_presents'):
            # belt for the present veto: the pass is over, so whatever
            # is staged (chunks, backdrop) is the best content there is
            dbuf.release_presents()
            node = self._get_display_node()
            if node is not None and dbuf.matches(node):
                with contextlib.suppress(Exception):
                    dbuf.present()
        self._maybe_release_level_switch()
        self._maybe_restore_quality()

    def _get_display_node(self, ndisplay: int | None = None):
        try:
            visual = self._viewer.window._qt_viewer.layer_to_visual[
                self._layer
            ]
            if ndisplay is None:
                ndisplay = self._viewer.dims.ndisplay
            return visual._layer_node.get_node(ndisplay)
        except (KeyError, AttributeError, RuntimeError):  # pragma: no cover
            return None

    def _get_volume_node(self):
        return self._get_display_node(3)

    def _displayed_plane(self, level: int):
        """The displayed dims and the fixed level-coordinate steps of
        every other dim for the current slice.

        Returns ``(displayed, steps)`` where ``steps`` maps each
        non-displayed dim to its integer position at ``level`` (the
        same rounding the slicing pipeline applies), or ``None`` when
        the rendered slice is not a plain single plane that patches can
        represent: transposed display order, thick-slice projections,
        or an unusable slice point.
        """
        layer = self._layer
        displayed = list(layer._slice_input.displayed)
        if displayed != sorted(displayed):
            return None
        ndim = self._data.ndim
        try:
            data_slice = layer._data_slice
            factors = np.asarray(
                layer.downsample_factors[level],
                dtype=float,
            )
        except Exception:  # noqa: BLE001 # pragma: no cover - no slice yet
            return None
        steps: dict[int, int] = {}
        n_slice = len(data_slice.point)
        for d in range(ndim):
            if d in displayed:
                continue
            if d >= n_slice:
                # Dimension not tracked by the slicer (e.g. RGB
                # channel): fully present in both hyperslice and
                # texture — skip, don't step.
                continue
            point = data_slice.point[d]
            if not np.isfinite(point):
                return None
            for margin in (
                data_slice.margin_left[d],
                data_slice.margin_right[d],
            ):
                if np.isfinite(margin) and margin:
                    # thick-slice projection: the rendered plane is a
                    # reduction over a slab, not a copyable plane
                    return None
            steps[d] = int(np.round(float(point) / factors[d]))
        return displayed, steps

    def _patch_texture_batch(
        self,
        vdata: VirtualData,
        batch,
        block=None,
    ) -> bool:
        """Upload a batch of chunks as ONE coalesced texture update.

        Uploads the union bounding box of the batch from the hyperslice
        in a single partial transfer — front-to-back ordering makes
        batches spatially coherent, and many small GL calls cost more
        than one slightly larger one. Voxels inside the box that are not
        loaded yet simply re-upload their current (backdrop) content.
        """
        if not batch:
            return True
        ndisplay = self._viewer.dims.ndisplay
        if ndisplay not in (2, 3) or vdata.ndim < ndisplay:
            return False
        if block is not None:
            low, high, data = block
            patched = self._patch_texture_region(
                vdata, low, high, block=data
            )
        else:
            ndim = vdata.ndim
            low = [
                min(int(key[d].start) for key in batch) for d in range(ndim)
            ]
            high = [
                max(int(key[d].stop) for key in batch) for d in range(ndim)
            ]
            patched = self._patch_texture_region(vdata, low, high)
        dbuf = self._dbuf
        if patched and dbuf is not None and getattr(
            dbuf, 'progressive_active', False
        ):
            displayed = list(self._layer._slice_input.displayed)
            if len(displayed) == 3:
                projected = [
                    tuple(key[axis] for axis in displayed) for key in batch
                ]
                with contextlib.suppress(Exception):
                    dbuf.mark_chunks_resident(projected)
        return patched

    def _patch_texture_region(
        self,
        vdata: VirtualData,
        low,
        high,
        block=None,
    ) -> bool:
        """Write an absolute-coordinate region into the GPU texture.

        A partial texture upload (glTexSubImage2D/3D) is orders of
        magnitude cheaper than the re-slice plus whole-texture upload of
        a pipeline refresh. Works for data of any dimensionality: the
        texture holds the displayed dims' corner-pixels crop at the
        current step of every other dim. Only used when the texture
        demonstrably matches the current interval; any mismatch falls
        back to a normal refresh.
        """
        ndisplay = self._viewer.dims.ndisplay
        ndim = vdata.ndim
        if (
            ndisplay not in (2, 3)
            or ndim < ndisplay
            or len(low) != ndim
        ):
            return False
        # Prepacked blocks already carry pixel data and absolute bounds.
        # Reading interval here would take the worker's data lock
        # on the Qt thread while another chunk is copied/packed. Keep the
        # guard only when reading the live hyperslice; packed blocks are
        # checked against the current texture and corners below.
        if block is None and vdata.interval is None:
            return False
        plane = self._displayed_plane(int(self._layer.data_level))
        if plane is None:
            return False
        displayed, steps = plane
        if len(displayed) != ndisplay:
            return False
        # regions that miss the displayed plane have nothing to upload —
        # the hyperslice already holds them for other steps
        for d, step in steps.items():
            if not int(low[d]) <= step < int(high[d]):
                return True
        node = self._get_display_node(ndisplay)
        if node is None:
            return False
        try:
            texture = node._texture
            dbuf = self._ensure_dbuf(node) if self._double_buffer else None
            # during a pending reshape the bound texture still has the
            # old tile's shape while staged patches target the new one,
            # so validate against the pair's staging shape
            tex_shape = (
                dbuf.shape
                if dbuf is not None
                else tuple(texture.shape[:ndisplay])
            )
        except (AttributeError, TypeError, RuntimeError):  # pragma: no cover
            return False
        # The texture holds the corner-pixels crop of the level (the
        # rendered tile), which sits inside the chunk-aligned interval.
        corners = self._layer.corner_pixels
        box_min = {d: int(corners[0, d]) for d in displayed}
        box_max = {d: int(corners[1, d]) + 1 for d in displayed}
        if tex_shape != tuple(box_max[d] - box_min[d] for d in displayed):
            # texture not (yet) synced to the current tile
            return False
        region_low = [int(v) for v in low]
        lo = {d: max(int(low[d]), box_min[d]) for d in displayed}
        hi = {d: min(int(high[d]), box_max[d]) for d in displayed}
        if any(hi[d] <= lo[d] for d in displayed):
            return False
        offset = tuple(lo[d] - box_min[d] for d in displayed)
        displayed_set = set(displayed)
        try:
            if block is not None:
                # precomputed contiguous copy from the fetch worker:
                # index the displayed sub-box (and the plane of every
                # other dim) out of it
                inner = tuple(
                    steps[d] - region_low[d]
                    if d in steps
                    else slice(lo[d] - region_low[d], hi[d] - region_low[d])
                    if d in displayed_set
                    else slice(None)
                    for d in range(ndim)
                )
                sub = block[inner]
                expected = tuple(hi[d] - lo[d] for d in displayed)
                if sub.shape[: len(expected)] != expected:
                    return False
                sub = np.ascontiguousarray(sub)
            else:
                # region in absolute coords -> hyperslice coords
                translate = vdata.translate
                source = tuple(
                    steps[d] - int(translate[d])
                    if d in steps
                    else slice(
                        lo[d] - int(translate[d]),
                        hi[d] - int(translate[d]),
                    )
                    if d in displayed_set
                    else slice(None)
                    for d in range(ndim)
                )
                with vdata.lock:
                    sub = np.ascontiguousarray(vdata.hyperslice[source])
            # napari uploads GL-incompatible dtypes (e.g. int16) as a
            # converted type; patches must match the texture's dtype
            tex_dtype = getattr(texture, '_data_dtype', None)
            if tex_dtype is not None and sub.dtype != tex_dtype:
                sub = sub.astype(tex_dtype)
            if dbuf is not None:
                # stream into the back texture; draws keep sampling the
                # untouched front texture until the next present()
                dbuf.stage(offset, sub)
            else:
                texture.set_data(sub, offset=offset)
        except Exception:  # noqa: BLE001 # pragma: no cover - GL mismatch
            return False
        self._texture_patches += 1
        return True

    def _ensure_dbuf(self, node):
        """(Re)build the double-buffered texture pair for ``node``."""
        dbuf_cls = (
            DoubleBufferedVolumeTexture
            if self._viewer.dims.ndisplay == 3
            else DoubleBufferedImageTexture
        )
        dbuf = self._dbuf
        if dbuf is not None and type(dbuf) is dbuf_cls and dbuf.matches(node):
            return dbuf
        texture = getattr(node, '_texture', None)
        if texture is None or getattr(texture, '_data_dtype', None) is None:
            # the node still holds vispy's unresolved placeholder (e.g.
            # the 10x10 RGBA checkerboard, internalformat unsettled):
            # building a sibling from it raises a channel mismatch.
            # Not an unsupported configuration — just too early; retry
            # on a later patch, after the first real upload resolves it.
            return None
        pool = []
        if dbuf is not None:
            # carry the retired-texture pool across rebuilds (same GL
            # context): pooled textures stay reusable and rebuilds do
            # not pay delete + reallocate GPU syncs. Only between same
            # texture classes — a 2D/3D switch closes the pool instead.
            if type(dbuf) is dbuf_cls:
                pool, dbuf._pool = dbuf._pool, []
            with contextlib.suppress(Exception):
                dbuf.close()
            self._dbuf = None
        try:
            dbuf = dbuf_cls(node, pool=pool)
            dbuf.attach_set_data()
        except Exception:
            LOGGER.warning(
                'texture double buffering unavailable; falling back to '
                'in-place texture patches',
                exc_info=True,
            )
            self._double_buffer = False
            for _key, tex in pool:
                with contextlib.suppress(Exception):
                    tex.delete()
            return None
        self._dbuf = dbuf
        return dbuf

    def _update_node(self) -> None:
        node = self._get_display_node()
        if node is not None:
            if self._dbuf is not None and self._dbuf.matches(node):
                try:
                    self._dbuf.present()
                except Exception:  # pragma: no cover - GL
                    LOGGER.warning(
                        'texture present failed; dropping double buffer',
                        exc_info=True,
                    )
                    with contextlib.suppress(Exception):
                        self._dbuf.close()
                    self._dbuf = None
            self._maybe_release_level_switch()
            with contextlib.suppress(RuntimeError):
                node.update()
        self._maybe_restore_quality()

    def _refresh(self, final: bool = False, force: bool = False) -> None:
        # During interaction, defer throttled refreshes entirely (the
        # reload -> async re-slice cascade is main-thread work that
        # would land in drag frames); forced refreshes — backdrops at
        # pass boundaries, where the canvas would otherwise be wrong —
        # still go through.
        if self._holding and not force:
            self._held_refresh = True
            return
        # Adaptive throttle: refresh as often as every chunk (so loading is
        # visibly progressive) while never spending more than ~half the
        # time re-slicing — large 3D volumes re-upload the whole texture
        # per refresh, so their interval backs off automatically.
        now = time.monotonic()
        min_interval = max(
            self._refresh_interval_s,
            2.0 * self._last_refresh_duration,
        )
        if not (final or force) and now - self._last_refresh < min_interval:
            return
        self._last_refresh = now
        start = time.monotonic()
        self._layer.refresh(extent=False, highlight=False, thumbnail=final)
        self._last_refresh_duration = time.monotonic() - start

    @staticmethod
    def _repair_region_loaded(vdata, min_coord, max_coord) -> bool:
        """Prove CPU coverage without waiting on a gather in the GUI thread."""
        if not vdata.lock.acquire(blocking=False):
            return False  # unknown: retain the conservative repair path
        try:
            return vdata.is_region_loaded(min_coord, max_coord)
        finally:
            vdata.lock.release()

    def _repair_gpu_region_complete(self, level, min_coord, max_coord) -> bool:
        """Prove matching GPU content, independently of cached CPU chunks."""
        dbuf = self._dbuf
        if dbuf is None or self._viewer.dims.ndisplay != 3:
            return False
        node = self._get_display_node()
        if node is None or not dbuf.matches(node):
            return False
        descriptor = self._texture_descriptor_3d(
            level,
            np.asarray([min_coord, np.asarray(max_coord) - 1]),
            self._layer._slice_input.displayed,
        )
        if descriptor is None:
            return False
        transition = getattr(dbuf, '_progressive_transition', None)
        if transition is not None:
            actual = transition['target']
            complete = dbuf.progressive_fully_resident
        else:
            # Geometry alone is not proof: the initial fallback also has a
            # descriptor. Require this fetch's target to be the stable front.
            actual = getattr(dbuf, '_stable_descriptor', None)
            view_key = (level, tuple(min_coord), tuple(max_coord))
            complete = (
                self._active_progressive_texture == (dbuf, id(dbuf._front))
                and self._active == view_key
                and self._chunks_done == self._chunks_total
                and self._chunks_total > 0
                and not dbuf.dirty
                and not dbuf._reshape_pending
            )
        return bool(
            complete
            and actual is not None
            and all(
                tuple(actual[key]) == tuple(value)
                for key, value in descriptor.items()
            )
            and self._upload_backlog_bytes() == 0
        )

    def _repair_backdrop(self) -> None:
        """Backfill unloaded regions of the active level from the coarsest.

        The upsampling gather can take seconds for large tiles, so it runs
        on a background thread (VirtualData is lock-guarded) limited to
        the currently rendered region; the layer refreshes on completion.
        """
        if self._closed or not self._layer.visible:
            return
        dbuf = self._dbuf
        if dbuf is not None and getattr(dbuf, 'progressive_active', False):
            # The shader fallback already covers missing target chunks.
            self._repair_again = False
            return
        level = int(self._layer.data_level)
        if level == self._resident_level:
            return
        min_coord, max_coord = self._level_interval(level)
        if np.any(max_coord <= min_coord):
            return
        vdata = self._data[level]
        real_loaded = self._repair_region_loaded(vdata, min_coord, max_coord)
        if real_loaded and self._repair_gpu_region_complete(
            level, min_coord, max_coord
        ):
            self._repair_again = False
            return
        if self._repair_worker is not None:
            # Coalesce requests for fresh missing pixels. Once real data
            # covers the target, only the running callback's GPU-coverage
            # check remains necessary; another gather cannot improve it.
            self._repair_again = not real_loaded
            return

        # Snapshot the pyramid for the worker. close() swaps self._data
        # out to release the resident level, and cannot interrupt this
        # worker (a plain function, so quit() only sets a flag nothing
        # polls), so the worker must not read state teardown invalidates.
        data = self._data
        generation = self._generation
        displayed = tuple(self._layer._slice_input.displayed)
        ndisplay = self._viewer.dims.ndisplay
        transition = getattr(dbuf, '_progressive_transition', None)

        def still_current() -> bool:
            if (
                self._closed
                or not self._layer.visible
                or self._generation != generation
                or self._data is not data
                or self._dbuf is not dbuf
                or self._viewer.dims.ndisplay != ndisplay
                or tuple(self._layer._slice_input.displayed) != displayed
                or int(self._layer.data_level) != level
                or getattr(dbuf, '_progressive_transition', None)
                is not transition
            ):
                return False
            current_min, current_max = self._level_interval(level)
            return np.array_equal(current_min, min_coord) and np.array_equal(
                current_max, max_coord
            )

        @thread_worker
        def repair():
            if not still_current():
                return False, False
            if vdata.is_region_loaded(min_coord, max_coord):
                return False, True
            wrote = self._backdrop_fill_layered(
                level,
                min_coord,
                max_coord,
                data=data,
            )
            return wrote, vdata.is_region_loaded(min_coord, max_coord)

        worker = repair()

        def on_done(result):
            if self._repair_worker is not worker:
                return
            self._repair_worker = None
            again, self._repair_again = self._repair_again, False
            if self._closed or not self._layer.visible:
                return
            if still_current():
                wrote, real_loaded = result
                real_loaded = real_loaded or self._repair_region_loaded(
                    vdata, min_coord, max_coord
                )
                if dbuf is not None and hasattr(dbuf, 'release_presents'):
                    dbuf.release_presents()
                gpu_complete = self._repair_gpu_region_complete(
                    level, min_coord, max_coord
                )
                if (wrote or real_loaded) and not gpu_complete:
                    # CPU coverage alone cannot establish GPU coverage,
                    # including ordinary 2D and non-progressive textures.
                    self._refresh(force=True)
                elif dbuf is not None:
                    node = self._get_display_node()
                    if node is not None and dbuf.matches(node):
                        with contextlib.suppress(Exception):
                            dbuf.present()
                again = again and not real_loaded
            if again:
                self._repair_backdrop()

        worker.returned.connect(on_done)
        worker.errored.connect(lambda _e: on_done((False, False)))  # pragma: no cover
        self._repair_worker = worker
        worker.start()

    # -- resident coarsest level --

    def _resident_target_interval(
        self,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """The interval of the coarsest level worth keeping resident.

        Prefers the full level (so backdrops/thumbnails work everywhere);
        if that exceeds the memory budget — e.g. the coarsest level of a
        large timelapse spans every timepoint — falls back to the full
        *displayed* extent at the current step of the other dimensions.
        Returns ``None`` if even that is too large.
        """
        vdata = self._data[self._resident_level]
        itemsize = vdata.dtype.itemsize
        if vdata.size * itemsize <= self._resident_max_bytes:
            return (
                np.zeros(vdata.ndim, dtype=np.int64),
                np.asarray(vdata.shape, dtype=np.int64),
            )

        min_coord = np.zeros(vdata.ndim, dtype=np.int64)
        max_coord = np.asarray(vdata.shape, dtype=np.int64)
        displayed = set(self._layer._slice_input.displayed)
        self._restrict_to_current_step(
            self._resident_level,
            displayed,
            min_coord,
            max_coord,
        )
        nbytes = np.prod(max_coord - min_coord, dtype=np.int64) * itemsize
        if nbytes > self._resident_max_bytes:
            if not self._resident_disabled:
                self._resident_disabled = True
                LOGGER.warning(
                    'coarsest level slice is %.0f MB (> %.0f MB); not '
                    'keeping it resident. Backdrops and thumbnails will be '
                    'limited to the visible region.',
                    nbytes / 1e6,
                    self._resident_max_bytes / 1e6,
                )
            return None
        return min_coord, max_coord

    def _ensure_resident(self) -> None:
        """Keep the coarsest level resident around the current view.

        The resident level provides instant low-resolution context when
        panning/zooming, backs the layer thumbnail, and is the backdrop
        source for finer levels. When the resident interval no longer
        covers the current dims step (e.g. the time slider moved), it is
        refilled.
        """
        target = self._resident_target_interval()
        if target is None:
            return
        min_coord, max_coord = target
        vdata = self._data[self._resident_level]
        if vdata.covers(min_coord, max_coord):
            if self._resident_worker is not None:
                return
            keys = chunk_slices(vdata, interval=(min_coord, max_coord))
            if all(
                _chunk_id(key) in vdata.loaded_chunks
                for key in itertools.product(*keys)
            ):
                return
        self._start_resident_fill(min_coord, max_coord)

    def _start_resident_fill(self, min_coord, max_coord) -> None:
        if self._resident_limiter is not None:
            self._resident_limiter.cancel()
            self._resident_limiter = None
        if self._resident_worker is not None:
            self._resident_worker.quit()
            self._resident_worker = None
        self._close_progress(self._resident_pbar)
        self._resident_pbar = None
        self._resident_pbar_pending = 0
        vdata = self._data[self._resident_level]
        vdata.set_interval(min_coord, max_coord)
        interval = vdata.interval
        keys = chunk_slices(vdata, interval=interval)
        queue = [
            key
            for key in chunk_priority_2D(keys, interval[0], interval[1])
            if _chunk_id(key) not in vdata.loaded_chunks
        ]
        if not queue:
            return

        self._resident_pbar = self._make_progress(
            len(queue),
            f'{self._layer.name}: loading overview',
        )

        apply = partial(_apply_chunk, vdata)

        self._resident_limiter = self._make_limiter()
        worker = _fetch_chunks(
            vdata.array,
            queue,
            num_workers=self._fetch_workers,
            apply=apply,
            limiter=self._resident_limiter,
        )

        def on_chunk(batch, vdata=vdata):
            if self._closed or self._resident_worker is not worker:
                return
            if self._resident_pbar is not None:
                self._advance_progress(len(batch), resident=True)
            if self._layer.data_level == self._resident_level:
                self._refresh()

        def on_finished():
            if self._closed or self._resident_worker is not worker:
                return
            self._resident_worker = None
            self._close_progress(self._resident_pbar)
            self._resident_pbar = None
            # If the active level's interval was initialized before this
            # fill finished, its backdrop is zeros; repair the regions
            # that have no real chunks yet so the canvas shows the
            # (coarse) volume immediately.
            self._repair_backdrop()
            self._refresh(final=True)
            # Re-evaluate coverage now that backdrops are available.
            self._check()

        worker.yielded.connect(on_chunk)
        worker.finished.connect(on_finished)
        self._resident_worker = worker
        worker.start()


# ---------- public entry point ----------


def _progressive_loaders(viewer) -> list[ProgressiveLoader]:
    """Every loader currently attached to a layer of *viewer*."""
    return [
        loader
        for layer in viewer.layers
        if isinstance(
            loader := layer.metadata.get('progressive_loader'),
            ProgressiveLoader,
        )
    ]


def _estimate_contrast_limits(array) -> tuple[float, float] | None:
    """Estimate contrast limits from a central sample of an array."""
    try:
        key = []
        for size in array.shape:
            center = int(size) // 2
            half = min(int(size), 256) // 2
            key.append(slice(max(center - half, 0), center + half + 1))
        sample = np.asarray(array[tuple(key)])
    except Exception:  # pragma: no cover - estimation is best-effort
        LOGGER.exception('contrast limit estimation failed')
        return None
    if sample.size == 0:
        return None
    low = float(np.min(sample))
    high = float(np.max(sample))
    if low == high:
        high = low + 1
    return low, high


def _resolve_viewer_and_tile_cap(viewer, tile_max_bytes_3d):
    """Create a viewer if needed and apply the tile-cap env override."""
    if viewer is None:
        from napari import Viewer

        viewer = Viewer()
    env_tile = os.environ.get('NAPARI_PROGRESSIVE_TILE_MAX_BYTES_3D')
    if env_tile:
        tile_max_bytes_3d = int(float(env_tile))
    return viewer, tile_max_bytes_3d


def _normalize_scale_for_float32(data, layer_kwargs, kind: str) -> None:
    """Downscale deep pyramids so world extents stay float32-renderable.

    vispy renders with float32: world extents beyond the precision limit
    lose pixel accuracy and 3D rendering goes blank. If the caller did not
    pass an explicit ``scale``, pick a power-of-two factor that keeps the
    largest axis under :data:`FLOAT32_EXTENT_LIMIT`.

    The factor shrinks the whole world about the origin, not just the
    voxel grid: any ``translate`` and ``affine`` offset the caller passed
    is in that same space and is scaled to match, so the layer keeps its
    placement relative to the rest of the scene. ``rotate``/``shear`` and
    the affine's linear part are scale-free and pass through untouched.
    """
    if layer_kwargs.get('scale') is not None:
        return
    max_extent = float(max(data.shape))
    limit = float(FLOAT32_EXTENT_LIMIT)
    if max_extent > limit:
        factor = 2.0 ** -int(np.ceil(np.log2(max_extent / limit)))
        # an RGB(A) layer has one fewer world axis than its data array
        ndim = data.ndim - 1 if layer_kwargs.get('rgb') else data.ndim
        layer_kwargs['scale'] = (factor,) * ndim
        translate = layer_kwargs.get('translate')
        if translate is not None:
            layer_kwargs['translate'] = tuple(
                factor * np.asarray(translate, dtype=float)
            )
        affine = layer_kwargs.get('affine')
        if affine is not None:
            from napari.utils.transforms import Affine

            # copy rather than mutate: the caller may still own the
            # transform (and napari coerces a matrix back to an Affine)
            matrix = np.array(
                affine.affine_matrix if isinstance(affine, Affine) else affine,
                dtype=float,
            )
            matrix[:-1, -1] *= factor
            layer_kwargs['affine'] = matrix
        LOGGER.warning(
            '%s extent %.3g exceeds float32 rendering precision; scaling '
            'the layer by %g to keep it renderable. Pass scale= explicitly '
            'to override.',
            kind,
            max_extent,
            factor,
        )


def _attach_progressive_loader(
    layer,
    data,
    viewer,
    *,
    interval_max_bytes,
    tile_max_bytes_3d,
    auto_level_3d,
    max_pixel_size_3d,
    max_bytes_per_second,
    interaction_hold,
    interactive_step_rate,
    coarse_first,
    synchronize_z=True,
    debug_overlay=None,
) -> ProgressiveLoader:
    """Wire a constructed multiscale layer to a :class:`ProgressiveLoader`.

    Shared tail of :func:`add_progressive_loading_image` and
    :func:`add_progressive_loading_labels`: set the 3D tile extent before
    the layer controls are built (so the resolution selector knows fine
    levels render as sub-volume tiles and does not disable them), append
    the layer, enable async slicing and GLIR upload metering, construct
    the loader, and register window-close teardown.
    """
    tile_bytes = min(interval_max_bytes, tile_max_bytes_3d)
    layer._max_tile_extent_3d = _tile_extent_3d_for(data.dtype, tile_bytes)
    layer._tile_max_bytes_3d = tile_bytes
    layer._progressive_full_depth_axis = (
        layer.ndim - 3 if synchronize_z and layer.ndim >= 3 else None
    )
    viewer.layers.append(layer)
    # Slice off the main thread: refreshes materialize the visible tile
    # (np.asarray over up to hundreds of MB), which would otherwise block
    # the UI. Layer.refresh only routes through the async slicer when the
    # experimental setting is on; VirtualData access is lock-guarded, so
    # concurrent slicing is safe.
    from napari.settings import get_settings

    settings = get_settings()
    # inherit the snapshot from a progressive layer already on this
    # viewer: reading the live state now would capture what that layer
    # switched it *to*, and the last loader to close would restore async
    # slicing instead of turning it off (see _restore_slicing)
    slicing_restore = next(
        (
            other._slicing_restore
            for other in _progressive_loaders(viewer)
            if other._slicing_restore is not None
        ),
        (settings.experimental.async_, viewer._layer_slicer._force_sync),
    )
    settings.experimental.async_ = True
    viewer._layer_slicer._force_sync = False
    # Meter GLIR 3D texture uploads: without this, vispy drains every
    # queued glTexSubImage3D inside the next draw — including interaction
    # frames — which stalls the GUI for seconds on slow GL drivers
    # (macOS GL-over-Metal).
    from napari.experimental import _glir_metering

    _glir_metering.install()
    loader = ProgressiveLoader(
        viewer,
        layer,
        data,
        auto_level_3d=auto_level_3d,
        max_pixel_size_3d=max_pixel_size_3d,
        interval_max_bytes=interval_max_bytes,
        tile_max_bytes_3d=tile_max_bytes_3d,
        max_bytes_per_second=max_bytes_per_second,
        interaction_hold=interaction_hold,
        interactive_step_rate=interactive_step_rate,
        coarse_first=coarse_first,
        synchronize_z=synchronize_z,
    )
    loader._slicing_restore = slicing_restore
    layer.metadata['progressive_loader'] = loader
    if debug_overlay is None:
        debug_overlay = bool(os.environ.get('NAPARI_PROGRESSIVE_DEBUG'))
    if debug_overlay:
        loader.enable_debug_overlay()
    with contextlib.suppress(AttributeError):
        # stop all background work when the window goes away
        viewer.window._qt_window.destroyed.connect(loader.close)
    return loader


_CHUNK_WARN_BYTES = 50 * 1024 * 1024  # 50 MB
_CHUNK_AXIS_COVERAGE = 0.5  # chunk covers >50% of array axis
# An axis shorter than one tile cannot be split usefully, so a chunk
# spanning it is not a problem (e.g. the channel axis of an RGB image).
_CHUNK_MIN_SPLIT_AXIS = 64


def _warn_if_chunks_suboptimal(data: MultiScaleVirtualData) -> None:
    """Emit a napari notification when chunk shapes are too large."""
    level0 = data.arrays[0]
    cshape = chunk_shape_for(level0)
    shape = level0.shape
    itemsize = np.dtype(level0.dtype).itemsize

    chunk_bytes = int(np.prod(cshape)) * itemsize
    full_axes = [
        i
        for i, (c, s) in enumerate(zip(cshape, shape, strict=False))
        if s > _CHUNK_MIN_SPLIT_AXIS and c / s > _CHUNK_AXIS_COVERAGE
    ]

    issues = []
    if chunk_bytes > _CHUNK_WARN_BYTES:
        mb = chunk_bytes / (1024 * 1024)
        issues.append(f'each chunk is {mb:.0f} MB')
    if full_axes:
        axes_str = ', '.join(str(a) for a in full_axes)
        issues.append(f'chunks span >50% of axis {axes_str}')

    if issues:
        msg = (
            f'Progressive loading: chunk shape {cshape} may cause '
            f'slow or flickery streaming ({"; ".join(issues)}). '
            f'Consider rechunking to smaller tiles '
            f'(e.g. 64³ or 128³) for best results.'
        )
        import warnings

        warnings.warn(msg, stacklevel=2)


def add_progressive_loading_image(
    img,
    viewer: napari.Viewer | None = None,
    contrast_limits: tuple[float, float] | None = None,
    colormap: str = 'gray',
    rendering: str = 'attenuated_mip',
    name: str | None = None,
    auto_level_3d: bool = True,
    max_pixel_size_3d: float = 2.0,
    interval_max_bytes: int = DEFAULT_INTERVAL_MAX_BYTES,
    tile_max_bytes_3d: int = DEFAULT_TILE_MAX_BYTES_3D,
    max_bytes_per_second: float | None = None,
    interaction_hold: bool = True,
    interactive_step_rate: float = 4.0,
    coarse_first: bool = True,
    debug_overlay: bool | None = None,
    synchronize_z: bool = True,
    **layer_kwargs,
):
    """Add a progressively loading multiscale image to a viewer.

    The image is added as a *single* multiscale layer. Chunks of the level
    napari selects for rendering are streamed in on a background thread,
    nearest to the view center first, while coarser data is shown as a
    backdrop. The layer's resolution selector (``locked_data_level``) is
    respected.

    Parameters
    ----------
    img : sequence of array-like
        Multiscale image data, highest resolution first. Levels may be
        zarr arrays, dask arrays, or anything implementing ``shape``,
        ``dtype``, ``chunks``/``chunksize`` and ``__getitem__``.
    viewer : napari.Viewer, optional
        The viewer to add the image to. A new one is created if not given.
    contrast_limits : tuple of float, optional
        Contrast limits for the layer. If not given, they are estimated
        from a central sample of the coarsest level.
    colormap : str
        Colormap for the layer.
    rendering : str
        3D rendering mode for the layer.
    name : str, optional
        Layer name.
    auto_level_3d : bool
        In 3D, automatically pick the rendered data level from the camera
        zoom (napari itself always uses the coarsest level in 3D). The
        resolution selector stays on "Auto"; pinning an explicit level
        there suspends automatic selection.
    max_pixel_size_3d : float
        Tuning knob for 3D auto level selection: target the coarsest
        level whose voxels project to at most this many screen pixels.
    interval_max_bytes : int
        Memory budget for a single level's resident interval.
    tile_max_bytes_3d : int
        Upper bound for a 3D sub-volume tile; bounds the cost of the
        full-tile GPU uploads at pass boundaries (roughly
        size / 125 MB/s of GUI blocking on slow GL drivers).
    max_bytes_per_second : float, optional
        Rate-limit chunk loading (see
        :class:`ProgressiveLoader`). ``None`` = unlimited.
    interaction_hold : bool
        Suspend all streaming work while the user interacts (see
        :class:`ProgressiveLoader`).
    interactive_step_rate : float
        Coarsen the volume raycast step by this factor during
        interaction, restoring full quality on settle (see
        :class:`ProgressiveLoader`). 1.0 disables.
    coarse_first : bool
        Resolve fresh views coarse-to-fine through the intermediate
        pyramid levels before the target level (see
        :class:`ProgressiveLoader`).
    debug_overlay : bool, optional
        Show chunk wireframes and a resolution HUD (see
        :meth:`ProgressiveLoader.enable_debug_overlay`). Defaults to
        the ``NAPARI_PROGRESSIVE_DEBUG`` environment variable.
    synchronize_z : bool
        In 3D, preserve the full Z extent (the third-last spatial axis)
        and publish complete depth columns. XY fetch footprints are bounded
        by the existing byte budgets. False restores independent Z chunks.
    **layer_kwargs
        Additional keyword arguments passed to ``viewer.add_image``.

    Returns
    -------
    napari.layers.Image
        The created layer. The active :class:`ProgressiveLoader` is stored
        in ``layer.metadata['progressive_loader']``.

    """
    viewer, tile_max_bytes_3d = _resolve_viewer_and_tile_cap(
        viewer, tile_max_bytes_3d
    )
    rgb = layer_kwargs.get('rgb')
    if rgb is None:
        rgb = img[0].ndim > 2 and img[0].shape[-1] in (3, 4)
    depth_axis = -4 if rgb else -3
    column_chunks = synchronize_z and viewer.dims.ndisplay == 3 and img[0].ndim >= abs(depth_axis)
    data = MultiScaleVirtualData(
        img, synchronize_axis=depth_axis if column_chunks else None,
        chunk_max_bytes=min(DEFAULT_PACKED_BATCH_MAX_BYTES, interval_max_bytes, tile_max_bytes_3d),
    )
    _normalize_scale_for_float32(data, layer_kwargs, 'image')

    if contrast_limits is None:
        contrast_limits = _estimate_contrast_limits(data.arrays[-1])

    from napari.layers import Image

    # Construct the layer directly (instead of viewer.add_image) so the
    # 3D tile extent can be set before the layer controls are built.
    layer = Image(
        data._data,
        multiscale=True,
        contrast_limits=contrast_limits,
        colormap=colormap,
        rendering=rendering,
        name=name,
        **layer_kwargs,
    )
    _attach_progressive_loader(
        layer,
        data,
        viewer,
        interval_max_bytes=interval_max_bytes,
        tile_max_bytes_3d=tile_max_bytes_3d,
        auto_level_3d=auto_level_3d,
        max_pixel_size_3d=max_pixel_size_3d,
        max_bytes_per_second=max_bytes_per_second,
        interaction_hold=interaction_hold,
        interactive_step_rate=interactive_step_rate,
        coarse_first=coarse_first,
        debug_overlay=debug_overlay,
        synchronize_z=synchronize_z,
    )
    return layer


def add_progressive_loading_labels(
    labels,
    viewer: napari.Viewer | None = None,
    name: str | None = None,
    auto_level_3d: bool = True,
    max_pixel_size_3d: float = 2.0,
    interval_max_bytes: int = DEFAULT_INTERVAL_MAX_BYTES,
    tile_max_bytes_3d: int = DEFAULT_TILE_MAX_BYTES_3D,
    max_bytes_per_second: float | None = None,
    interaction_hold: bool = True,
    interactive_step_rate: float = 4.0,
    coarse_first: bool = True,
    debug_overlay: bool | None = None,
    synchronize_z: bool = True,
    **layer_kwargs,
):
    """Add a progressively loading multiscale labels layer to a viewer.

    Works identically to :func:`add_progressive_loading_image` but creates
    a :class:`~napari.layers.Labels` layer.  Editing is disabled (napari
    disables editing for multiscale labels), so the layer is read-only.

    Parameters
    ----------
    labels : sequence of array-like
        Multiscale label data, highest resolution first.  Must be integer
        typed.  Levels may be zarr arrays, dask arrays, or anything
        implementing ``shape``, ``dtype``, ``chunks``/``chunksize`` and
        ``__getitem__``.
    viewer : napari.Viewer, optional
        The viewer to add the layer to.  A new one is created if not given.
    name : str, optional
        Layer name.
    auto_level_3d : bool
        Automatically pick the rendered data level from the camera zoom
        in 3D.
    max_pixel_size_3d : float
        Tuning knob for 3D auto level selection.
    interval_max_bytes : int
        Memory budget for a single level's resident interval.
    tile_max_bytes_3d : int
        Upper bound for a 3D sub-volume tile.
    max_bytes_per_second : float, optional
        Rate-limit chunk loading.  ``None`` = unlimited.
    interaction_hold : bool
        Suspend all streaming work while the user interacts.
    interactive_step_rate : float
        Coarsen the volume raycast step by this factor during interaction.
    coarse_first : bool
        Resolve fresh views coarse-to-fine through the intermediate
        pyramid levels before the target level.
    debug_overlay : bool, optional
        Show chunk wireframes and a resolution HUD. Defaults to the
        ``NAPARI_PROGRESSIVE_DEBUG`` environment variable.
    synchronize_z : bool
        Preserve full Z and reveal only complete depth columns in 3D,
        as for :func:`add_progressive_loading_image`. Defaults to True.
    **layer_kwargs
        Additional keyword arguments passed to the ``Labels`` constructor.

    Returns
    -------
    napari.layers.Labels
        The created layer.  The active :class:`ProgressiveLoader` is stored
        in ``layer.metadata['progressive_loader']``.
    """
    viewer, tile_max_bytes_3d = _resolve_viewer_and_tile_cap(
        viewer, tile_max_bytes_3d
    )
    column_chunks = synchronize_z and viewer.dims.ndisplay == 3 and labels[0].ndim >= 3
    data = MultiScaleVirtualData(
        labels, synchronize_axis=-3 if column_chunks else None,
        chunk_max_bytes=min(DEFAULT_PACKED_BATCH_MAX_BYTES, interval_max_bytes, tile_max_bytes_3d),
    )
    _normalize_scale_for_float32(data, layer_kwargs, 'label')

    from napari.layers import Labels

    layer = Labels(
        data._data,
        multiscale=True,
        name=name,
        **layer_kwargs,
    )
    _attach_progressive_loader(
        layer,
        data,
        viewer,
        interval_max_bytes=interval_max_bytes,
        tile_max_bytes_3d=tile_max_bytes_3d,
        auto_level_3d=auto_level_3d,
        max_pixel_size_3d=max_pixel_size_3d,
        max_bytes_per_second=max_bytes_per_second,
        interaction_hold=interaction_hold,
        interactive_step_rate=interactive_step_rate,
        coarse_first=coarse_first,
        debug_overlay=debug_overlay,
        synchronize_z=synchronize_z,
    )
    return layer

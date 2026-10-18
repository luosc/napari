"""A displayed XY footprint must never contain only part of its depth."""
from types import SimpleNamespace
from unittest.mock import Mock

import dask.array as da
import numpy as np
import pytest

from napari.components import Dims
from napari.experimental._progressive_loading import (
    ProgressiveLoader, _apply_chunk, _fetch_chunks, chunk_slices,
)
from napari.experimental._texture_swap import DoubleBufferedVolumeTexture
from napari.experimental._virtual_data import MultiScaleVirtualData, VirtualData
from napari.layers import Image
from napari.layers._scalar_field.scalar_field import _full_depth_tile_extent_3d


def test_column_fetches_preserve_pixels_and_bound_memory():
    pixels = np.arange(11 * 17 * 19, dtype=np.uint16).reshape(11, 17, 19)
    source = da.from_array(pixels, chunks=(4, (5, 12), (6, 13)))
    data = VirtualData(source, synchronize_axis=0, chunk_max_bytes=512)
    data.set_interval((0, 0, 0), pixels.shape)
    import itertools
    queue = list(itertools.product(*chunk_slices(data)))
    assert len(queue) > 1
    assert all(key[0] == slice(0, 11) for key in queue)
    assert all(np.prod([s.stop - s.start for s in key]) * 2 <= 512 for key in queue)
    for batch in _fetch_chunks.__wrapped__(source, queue, num_workers=2,
                              apply=lambda key, value: _apply_chunk(data, key, value)):
        for key in batch:
            assert data.is_region_loaded(tuple(s.start for s in key), tuple(s.stop for s in key))
    np.testing.assert_array_equal(np.asarray(data[:]), pixels)
    assert source.chunks[0] == (4, 4, 3)


def test_each_pyramid_level_has_its_own_complete_depth():
    arrays = [da.zeros((11, 18, 20), chunks=(4, 6, 5)), da.zeros((6, 9, 10), chunks=3)]
    data = MultiScaleVirtualData(arrays, synchronize_axis=-3, chunk_max_bytes=4096)
    assert data[0].chunk_shape[0] == 11
    assert data[1].chunk_shape[0] == 6
    assert chunk_slices(data[0])[0] == [slice(0, 11)]
    assert chunk_slices(data[1])[0] == [slice(0, 6)]


def pending_columns(axis=0):
    buffer = object.__new__(DoubleBufferedVolumeTexture)
    buffer._residency_cpu = np.zeros((3, 2, 2), np.uint8)
    buffer._residency_texture = SimpleNamespace(id=12, glir=Mock(), set_data=Mock())
    buffer._back = SimpleNamespace(id=11, glir=Mock())
    buffer._node = SimpleNamespace(update=Mock())
    buffer._progressive_resident_chunks = 0
    buffer._progressive_transition = {
        'target': {'origin': (0, 0, 0), 'shape': (5, 4, 6),
                   'chunk_shape': (2, 2, 3), 'synchronize_axis': axis},
        'mask_origin': (0, 0, 0),
        'staged_chunks': np.zeros((3, 2, 2), np.uint8),
    }
    return buffer


def key(z, y=0, x=0):
    return (slice(z, min(z + 2, 5)), slice(y, y + 2), slice(x, x + 3))


def test_last_depth_chunk_reveals_whole_column_and_keeps_neighbors_coarse():
    buffer = pending_columns()
    assert not buffer.mark_chunks_resident([key(4), key(0)])
    assert not np.any(buffer._residency_cpu)
    buffer._residency_texture.set_data.assert_not_called()
    assert buffer.mark_chunks_resident([key(2)])
    np.testing.assert_array_equal(buffer._residency_cpu[:, 0, 0], 255)
    assert np.count_nonzero(buffer._residency_cpu) == 3
    payload = buffer._residency_texture.set_data.call_args
    assert payload.kwargs['offset'] == (0, 0, 0)
    assert payload.args[0].shape == (3, 1, 1)
    assert not buffer.mark_chunks_resident([key(2)])
    assert buffer._progressive_resident_chunks == 3


def test_incomplete_columns_do_not_retire_fallback():
    buffer = pending_columns()
    buffer.mark_chunks_resident([key(0, y, x) for y in (0, 2) for x in (0, 3)])
    assert not buffer.progressive_fully_resident
    for y in (0, 2):
        for x in (0, 3):
            buffer.mark_chunks_resident([key(4, y, x), key(2, y, x)])
    assert buffer.progressive_fully_resident


def test_independent_chunk_opt_out():
    buffer = pending_columns(axis=None)
    assert buffer.mark_chunks_resident([key(0)])
    assert np.count_nonzero(buffer._residency_cpu) == 1


def test_rotated_display_axis_uses_requested_depth_axis():
    buffer = pending_columns(axis=1)
    assert not buffer.mark_chunks_resident([key(0, 0)])
    assert buffer.mark_chunks_resident([key(0, 2)])
    np.testing.assert_array_equal(buffer._residency_cpu[0, :, 0], 255)
    assert np.count_nonzero(buffer._residency_cpu) == 2


def test_tight_camera_bbox_does_not_crop_z(monkeypatch):
    from napari._vispy.utils import gl
    monkeypatch.setattr(gl, 'get_max_texture_sizes', lambda: (32768, 16384))
    pixels = np.zeros((109, 256, 256), dtype=np.uint16)
    layer = Image([pixels, pixels[:, ::2, ::2]], multiscale=True)
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    layer._max_tile_extent_3d = 128
    layer._tile_max_bytes_3d = 1024**2
    layer._interval_max_bytes_3d = 1024**2
    layer._progressive_full_depth_axis = 0
    corners = layer._corners_for_locked_level(0, [0, 1, 2], np.array([[53, 30, 50], [55, 60, 80]]))
    np.testing.assert_array_equal(corners[:, 0], [0, 108])
    assert np.prod(corners[1] - corners[0] + 1) * 2 <= 1024**2


@pytest.mark.parametrize('shape,budget,gl_max', [((20000, 8, 8), 1024**2, 16384), ((109, 8, 8), 100, 16384)])
def test_impossible_full_depth_fails_instead_of_silently_cropping(shape, budget, gl_max):
    with pytest.raises(ValueError, match='full Z extent'):
        _full_depth_tile_extent_3d(np.array(shape), np.array(shape), 1, budget, 2, gl_max, 0)


def test_loader_interval_keeps_full_depth_during_startup_and_budget_clamping():
    pixels = da.zeros((109, 16, 16), chunks=(16, 8, 8), dtype=np.uint16)
    loader = object.__new__(ProgressiveLoader)
    loader._data = MultiScaleVirtualData([pixels])
    loader._layer = SimpleNamespace(
        _slice_input=SimpleNamespace(displayed=(0, 1, 2)),
        _progressive_full_depth_axis=0,
        corner_pixels=np.array([[54, 0, 0], [54, 15, 15]]),
    )
    loader._restrict_to_current_step = Mock()
    loader._gl_max_texture_size_3d = 16384
    loader._gl_max_texture_size_2d = 32768
    loader._interval_max_bytes = 1024
    loader._last_clamp_message = None
    lo, hi = loader._level_interval(0)
    assert lo[0] == 0 and hi[0] == 109
    assert np.prod(hi - lo) * 2 <= loader._interval_max_bytes
    loader._interval_max_bytes = 100
    with pytest.raises(ValueError, match='full Z extent'):
        loader._level_interval(0)

"""Draw and progressive loading must agree on the same 3D volume ROI."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from napari.components import Dims
from napari.experimental._progressive_loading import ProgressiveLoader
from napari.layers import Image


@pytest.fixture
def tiled_layer(monkeypatch):
    from napari._vispy.utils import gl

    monkeypatch.setattr(gl, 'get_max_texture_sizes', lambda: (32768, 16384))
    base = np.zeros((109, 256, 256), dtype=np.uint16)
    layer = Image([base, base[:, ::2, ::2]], multiscale=True)
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    monkeypatch.setattr(layer, 'refresh', lambda **_kwargs: None)
    layer._data_level = 0
    layer._locked_data_level = 0
    layer._max_tile_extent_3d = 128
    layer._tile_max_bytes_3d = 8 * 1024**2
    layer._interval_max_bytes_3d = 8 * 1024**2
    layer._tile_margin_3d = 1.0
    return layer


def owner_for(layer, bbox):
    # Isolate ownership/geometry without launching fetch workers or a canvas.
    loader = ProgressiveLoader.__new__(ProgressiveLoader)
    loader._layer = layer
    loader._viewer = SimpleNamespace(dims=SimpleNamespace(ndisplay=3))
    loader._closed = False
    loader._auto_level_3d = True
    loader._user_locked = False
    loader._auto_locked = 0
    loader._camera_bbox_level0 = lambda _axes: np.array(bbox, copy=True)
    loader._layer_bbox_provider_3d = weakref.WeakMethod(loader._draw_bbox_level0)
    loader._install_layer_bbox_provider_3d()
    return loader


def draw(layer, bbox):
    layer._update_level_and_corners(np.asarray(bbox), (64, 96), [0, 1, 2])


def test_full_depth_roi_survives_screen_plane_draw(tiled_layer):
    layer = tiled_layer
    volume_bbox = np.array([[-20, 32, 64], [140, 96, 160]])
    screen_plane_bbox = np.array([[54, 32, 64], [54, 96, 160]])
    owner = owner_for(layer, volume_bbox)
    expected = layer._corners_for_locked_level(0, [0, 1, 2], volume_bbox)
    layer.corner_pixels = expected.copy()

    draw(layer, screen_plane_bbox)

    np.testing.assert_array_equal(layer.corner_pixels, expected)
    np.testing.assert_array_equal(layer.corner_pixels[:, 0], [0, 108])
    np.testing.assert_array_equal(layer._last_data_bbox[1], volume_bbox)
    assert owner._draw_bbox_level0([0, 1, 2]) is not None


def test_rotated_roi_uses_live_provider_not_cached_plane(tiled_layer):
    layer = tiled_layer
    bbox = np.array([[4, 24, 40], [104, 120, 136]])
    owner = owner_for(layer, bbox)
    draw(layer, [[54, 64, 64], [54, 128, 160]])
    expected = layer._corners_for_locked_level(0, [0, 1, 2], bbox)
    np.testing.assert_array_equal(layer.corner_pixels, expected)

    rotated_bbox = np.array([[0, 48, 16], [109, 112, 176]])
    owner._camera_bbox_level0 = lambda _axes: rotated_bbox
    draw(layer, [[54, 64, 64], [54, 128, 160]])
    expected = layer._corners_for_locked_level(0, [0, 1, 2], rotated_bbox)
    np.testing.assert_array_equal(layer.corner_pixels, expected)
    np.testing.assert_array_equal(layer._last_data_bbox[1], rotated_bbox)


def test_unowned_layer_retains_screen_plane_behavior(tiled_layer):
    bbox = np.array([[54, 32, 64], [54, 96, 160]])
    expected = tiled_layer._corners_for_locked_level(0, [0, 1, 2], bbox)
    draw(tiled_layer, bbox)
    np.testing.assert_array_equal(tiled_layer.corner_pixels, expected)
    assert np.diff(tiled_layer.corner_pixels[:, 0])[0] + 1 == 32


@pytest.mark.parametrize('inactive', ['closed', 'disabled', 'user_locked', 'released', 'wrong_level', '2d'])
def test_inactive_owner_falls_back(tiled_layer, inactive):
    owner = owner_for(tiled_layer, [[0, 0, 0], [109, 96, 160]])
    if inactive == 'closed':
        owner._closed = True
    elif inactive == 'disabled':
        owner._auto_level_3d = False
    elif inactive == 'user_locked':
        owner._user_locked = True
    elif inactive == 'released':
        owner._auto_locked = None
    elif inactive == 'wrong_level':
        owner._auto_locked = 1
    else:
        owner._viewer.dims.ndisplay = 2
    bbox = np.array([[54, 32, 64], [54, 96, 160]])
    assert tiled_layer._resolve_progressive_bbox_3d(bbox, [0, 1, 2]) is bbox


def test_2d_layer_never_calls_provider(tiled_layer):
    tiled_layer._slice_dims(Dims(ndim=3, ndisplay=2))

    def unexpected():
        raise AssertionError('3D provider called for a 2D slice')

    tiled_layer._progressive_bbox_provider_3d = unexpected
    bbox = np.array([[0, 0], [32, 64]])
    assert tiled_layer._resolve_progressive_bbox_3d(bbox, [1, 2]) is bbox


def test_provider_does_not_keep_loader_alive(tiled_layer):
    owner = owner_for(tiled_layer, [[0, 0, 0], [109, 96, 160]])
    reference = weakref.ref(owner)
    del owner
    gc.collect()
    assert reference() is None
    bbox = np.array([[54, 32, 64], [54, 96, 160]])
    assert tiled_layer._resolve_progressive_bbox_3d(bbox, [0, 1, 2]) is bbox


def test_detach_preserves_replacement_owner(tiled_layer):
    old_owner = owner_for(tiled_layer, [[0, 0, 0], [109, 96, 160]])
    new_owner = owner_for(tiled_layer, [[0, 0, 0], [109, 64, 128]])
    old_owner._remove_layer_bbox_provider_3d()
    assert tiled_layer._progressive_bbox_provider_3d is new_owner._layer_bbox_provider_3d
    new_owner._remove_layer_bbox_provider_3d()
    assert tiled_layer._progressive_bbox_provider_3d is None


@pytest.mark.parametrize('bbox', [np.zeros((3, 3)), [[0, 0, 0], [np.nan, 1, 1]], [[2, 0, 0], [1, 1, 1]]])
def test_invalid_provider_bbox_falls_back(tiled_layer, bbox):
    owner = owner_for(tiled_layer, bbox)
    fallback = np.array([[54, 32, 64], [54, 96, 160]])
    assert tiled_layer._resolve_progressive_bbox_3d(fallback, [0, 1, 2]) is fallback
    assert owner is not None

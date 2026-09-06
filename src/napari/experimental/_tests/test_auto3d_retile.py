"""Same-level camera changes must use the progressive texture transaction."""

import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from napari.components import Dims
from napari.experimental._progressive_loading import ProgressiveLoader
from napari.experimental._virtual_data import MultiScaleVirtualData
from napari.layers import Image


@pytest.fixture
def transaction(monkeypatch):
    """Use real tile geometry, with allocation/presentation recorded in order."""
    from napari._vispy.utils import gl

    monkeypatch.setattr(gl, 'get_max_texture_sizes', lambda: (32768, 16384))
    base = np.zeros((8, 256, 256), dtype=np.uint8)
    arrays = [base, base[:, ::2, ::2]]
    layer = Image(arrays, multiscale=True)
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    layer._data_level = layer._locked_data_level = 0
    layer._max_tile_extent_3d = 128
    layer._tile_max_bytes_3d = 8 * 64 * 64
    layer._interval_max_bytes_3d = 8 * 64 * 64
    layer._tile_margin_3d = 1.0
    state = SimpleNamespace(
        bbox=np.array([[0, 32, 32], [8, 64, 96]]),
        target=0,
        busy=False,
        claim=True,
        calls=[],
    )
    layer.corner_pixels = layer._corners_for_locked_level(
        0, [0, 1, 2], state.bbox
    )
    state.old_corners = layer.corner_pixels.copy()

    class Buffer:
        def prepare_progressive_reshape(self, fallback, target):
            state.calls.append(('prepare', layer.corner_pixels.copy()))
            state.fallback = fallback
            state.target_descriptor = target
            return True

        def start_progressive_reshape(self, shape, dtype, clim=None):
            state.calls.append(('allocate', tuple(shape), np.dtype(dtype)))
            return True

        def hold_presents(self):
            state.calls.append(('hold',))

    loader = ProgressiveLoader.__new__(ProgressiveLoader)
    loader._layer = layer
    loader._viewer = SimpleNamespace(dims=SimpleNamespace(ndisplay=3))
    loader._data = MultiScaleVirtualData(arrays)
    loader._closed = False
    loader._auto_level_3d = True
    loader._user_locked = False
    loader._auto_locked = 0
    loader._pending_auto_level = None
    loader._double_buffer = True
    loader._layer_bbox_provider_3d = weakref.WeakMethod(loader._draw_bbox_level0)
    loader._camera_bbox_level0 = lambda _axes: state.bbox.copy()
    loader._zoom_target_level_3d = lambda: state.target
    loader._cancel_active = lambda: state.calls.append(('cancel',))
    loader._serialize_level_switches = lambda: True
    loader._level_switch_busy = lambda: state.busy
    loader._claim_level_switch = lambda: state.claim
    loader._release_level_switch = lambda: state.calls.append(('release',))
    loader._clear_deferred_tile_updates = lambda: state.calls.append(('clear',))
    loader._release_auto_level = lambda: state.calls.append(('release_auto',))
    loader._level_interval = lambda _level: (
        layer.corner_pixels[0], layer.corner_pixels[1] + 1
    )
    node = SimpleNamespace(_texture=SimpleNamespace(clim=(0, 255)))
    loader._get_display_node = lambda: node
    loader._ensure_dbuf = lambda _node: Buffer()

    def defer(target):
        loader._pending_auto_level = target
        state.calls.append(('defer', target))
        return False

    loader._defer_auto_level = defer
    original_set_interval = loader._data.set_interval

    def set_interval(*args, **kwargs):
        state.calls.append(('interval',))
        original_set_interval(*args, **kwargs)

    monkeypatch.setattr(loader._data, 'set_interval', set_interval)
    monkeypatch.setattr(
        layer, 'refresh',
        lambda **_kwargs: state.calls.append(('refresh', layer.corner_pixels.copy())),
    )
    state.loader = loader
    state.layer = layer
    return state


@pytest.mark.parametrize('gesture', ['pan', 'rotation'])
def test_same_level_retile_allocates_before_geometry_changes(transaction, gesture):
    state = transaction
    if gesture == 'pan':
        state.bbox += [0, 80, 64]
    else:
        state.bbox = np.array([[0, 32, 16], [8, 96, 112]])
    expected = state.layer._corners_for_locked_level(0, [0, 1, 2], state.bbox)
    assert state.layer._locked_tile_moved(expected, [0, 1, 2])

    assert state.loader._apply_auto_level()

    assert [call[0] for call in state.calls] == [
        'cancel', 'prepare', 'allocate', 'hold', 'interval', 'refresh'
    ]
    np.testing.assert_array_equal(state.calls[1][1], state.old_corners)
    np.testing.assert_array_equal(state.layer.corner_pixels, expected)
    assert state.layer.data_level == state.loader._auto_locked == 0
    assert state.fallback['origin'] == tuple(state.old_corners[0])
    assert state.target_descriptor['origin'] == tuple(expected[0])
    assert state.target_descriptor['shape'] == tuple(expected[1] - expected[0] + 1)
    assert state.fallback['scale_factor'] == state.target_descriptor['scale_factor']

    state.calls.clear()
    assert state.loader._apply_auto_level()
    assert state.calls == [], 'The committed tile must not be allocated twice'


def test_small_same_level_motion_preserves_hysteresis(transaction):
    state = transaction
    state.bbox += [0, 3, 4]
    assert state.loader._apply_auto_level()
    assert state.calls == []
    np.testing.assert_array_equal(state.layer.corner_pixels, state.old_corners)


@pytest.mark.parametrize('gate', ['busy', 'another_owner'])
def test_pending_retile_uses_latest_camera_after_gate(transaction, gate):
    state = transaction
    state.bbox += [0, 40, 40]
    state.busy = gate == 'busy'
    state.claim = gate != 'another_owner'
    assert not state.loader._apply_auto_level()
    assert state.loader._pending_auto_level == 0
    np.testing.assert_array_equal(state.layer.corner_pixels, state.old_corners)
    assert not any(call[0] in {'allocate', 'refresh'} for call in state.calls)

    state.bbox += [0, 48, 64]
    expected = state.layer._corners_for_locked_level(0, [0, 1, 2], state.bbox)
    state.busy = False
    state.claim = True
    assert state.loader._apply_auto_level()
    assert state.loader._pending_auto_level is None
    assert sum(call[0] == 'allocate' for call in state.calls) == 1
    np.testing.assert_array_equal(state.layer.corner_pixels, expected)


def test_cancelled_pan_back_to_original_region_does_not_retile(transaction):
    state = transaction
    original = state.bbox.copy()
    state.bbox += [0, 64, 64]
    state.busy = True
    assert not state.loader._apply_auto_level()
    state.calls.clear()
    state.bbox = original
    state.busy = False
    assert state.loader._apply_auto_level()
    assert state.loader._pending_auto_level is None
    assert state.calls == [('release',)]
    np.testing.assert_array_equal(state.layer.corner_pixels, state.old_corners)


@pytest.mark.parametrize('inactive', ['2d', 'user_locked', 'disabled'])
def test_non_auto_modes_do_not_take_over_retile(transaction, inactive):
    state = transaction
    state.bbox += [0, 64, 64]
    if inactive == '2d':
        state.loader._viewer.dims.ndisplay = 2
    elif inactive == 'user_locked':
        state.loader._user_locked = True
    else:
        state.loader._auto_level_3d = False
    assert state.loader._apply_auto_level()
    assert not any(call[0] in {'prepare', 'allocate', 'refresh'} for call in state.calls)
    np.testing.assert_array_equal(state.layer.corner_pixels, state.old_corners)


def test_missing_gl_node_retains_ordinary_retile_fallback(transaction):
    state = transaction
    state.bbox += [0, 64, 64]
    state.loader._get_display_node = lambda: None
    assert state.loader._apply_auto_level()
    assert [call[0] for call in state.calls] == ['cancel', 'interval', 'refresh']

"""Stable descriptors describe the rendered front, not a historical LOD."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from napari.experimental._texture_swap import DoubleBufferedVolumeTexture


def _texture(shape=(2, 3, 4)):
    return SimpleNamespace(
        shape=shape,
        clim=(0, 2000),
        clim_normalized=(0, 1),
        interpolation='linear',
        _data_dtype=np.dtype('uint16'),
        set_clim=Mock(),
        check_data_format=Mock(),
        scale_and_set_data=Mock(),
        set_data=Mock(),
    )


def _descriptor(origin, shape=(2, 3, 4), scale=(1, 4, 4)):
    return {
        'origin': origin,
        'shape': shape,
        'scale_factor': scale,
        'chunk_shape': (1, 2, 2),
    }


@pytest.fixture
def buffer():
    """Use real staging/presentation bookkeeping without a GL context."""
    dbuf = DoubleBufferedVolumeTexture.__new__(DoubleBufferedVolumeTexture)
    dbuf._front = _texture()
    dbuf._back = _texture()
    dbuf._shape = dbuf._front.shape
    dbuf._node = SimpleNamespace(
        _texture=dbuf._front,
        transform=SimpleNamespace(matrix=np.eye(4)),
        shared_program={},
        update=Mock(),
    )
    dbuf._stable_descriptor = _descriptor((0, 16, 16))
    dbuf._progressive_pending = None
    dbuf._progressive_transition = None
    dbuf._progressive_prepare_count = 0
    dbuf._reshape_pending = False
    dbuf._present_hold_until = 0.0
    dbuf._stage_deadline = 0.0
    dbuf._held_matrix = None
    dbuf._pending_matrix = None
    dbuf._log = []
    dbuf._applied = {id(dbuf._front): 0, id(dbuf._back): 0}
    dbuf._uploads_settled = Mock(return_value=True)
    dbuf._discard_texture_uploads = Mock(return_value=(0, 0))
    dbuf._release = Mock()
    dbuf._acquire = Mock(
        side_effect=lambda shape, _dtype, _create: _texture(shape),
    )
    return dbuf


def _stage_ordinary(buffer, mode):
    if mode == 'full':
        buffer.stage_full(np.zeros(buffer.shape, np.uint16))
    else:
        buffer.stage_reshape(np.zeros((3, 4, 5), np.uint16))


@pytest.mark.parametrize('mode', ['full', 'reshape'])
def test_ordinary_front_swap_invalidates_old_progressive_descriptor(buffer, mode):
    old_descriptor = buffer._stable_descriptor
    old_front = buffer._front
    _stage_ordinary(buffer, mode)

    # Merely staging a new level must not invalidate the still-visible front.
    assert buffer._stable_descriptor is old_descriptor
    assert buffer._front is old_front
    assert buffer.present()
    assert buffer._front is not old_front
    assert buffer._node._texture is buffer._front
    assert buffer._stable_descriptor is None

    current = _descriptor((0, 80, 64), buffer.shape, (1, 2, 2))
    target = _descriptor((0, 160, 128), buffer.shape, (1, 1, 1))
    assert buffer.prepare_progressive_reshape(current, target)
    assert buffer._progressive_pending['fallback'] == current


@pytest.mark.parametrize('mode', ['full', 'reshape'])
def test_failed_ordinary_bind_preserves_rendered_front_descriptor(buffer, mode):
    old_front = buffer._front
    old_descriptor = buffer._stable_descriptor
    _stage_ordinary(buffer, mode)
    buffer._bind = Mock(side_effect=RuntimeError('context unavailable'))

    assert not buffer.present()
    assert buffer._front is old_front
    assert buffer._stable_descriptor is old_descriptor


@pytest.mark.parametrize('mode', ['full', 'reshape'])
def test_queued_ordinary_upload_preserves_rendered_front_descriptor(buffer, mode):
    old_front = buffer._front
    old_descriptor = buffer._stable_descriptor
    _stage_ordinary(buffer, mode)
    buffer._uploads_settled.return_value = False

    assert not buffer.present()
    assert buffer._front is old_front
    assert buffer._stable_descriptor is old_descriptor


def test_patch_only_present_preserves_stable_geometry(buffer):
    old_descriptor = buffer._stable_descriptor
    buffer.stage((0, 0, 0), np.zeros((1, 1, 1), np.uint16))

    assert buffer.present()
    assert buffer._stable_descriptor is old_descriptor


def test_cancelling_unstarted_transition_keeps_stable_descriptor(buffer):
    old_descriptor = buffer._stable_descriptor
    buffer.prepare_progressive_reshape(
        _descriptor((0, 80, 64)), _descriptor((0, 160, 128)),
    )

    buffer._cancel_progressive_reshape()

    assert buffer._stable_descriptor is old_descriptor
    assert buffer._progressive_pending is None


def test_cancelling_partial_target_restores_stable_front_descriptor(buffer):
    old_front = buffer._front
    old_descriptor = buffer._stable_descriptor
    buffer._progressive_transition = {
        'fallback': old_descriptor,
        'target': _descriptor((0, 160, 128)),
        'fallback_matrix': np.eye(4),
    }
    buffer._residency_texture = None
    buffer._node.disable_progressive_texture = Mock()

    buffer._cancel_progressive_reshape()

    assert buffer._front is buffer._back is old_front
    assert buffer._node._texture is old_front
    assert buffer._stable_descriptor is old_descriptor
    assert buffer._progressive_transition is None


def test_superseded_same_shape_progressive_reshape_reuses_target_texture(
    buffer,
):
    old_front = buffer._front
    superseded_target = _texture((2, 3, 4))
    superseded_target.delete = Mock()
    buffer._back = superseded_target
    buffer._progressive_transition = {
        'fallback': buffer._stable_descriptor,
        'target': _descriptor((0, 80, 64), (2, 3, 4)),
        'fallback_matrix': np.eye(4),
    }
    buffer._residency_texture = None
    buffer._node.disable_progressive_texture = Mock()
    buffer._make_texture_for = Mock(
        side_effect=AssertionError('should reuse retained target texture')
    )
    buffer._new_residency_texture = Mock(
        return_value=(
            SimpleNamespace(delete=Mock()),
            np.zeros((1, 1, 1), dtype=np.uint8),
            (0, 0, 0),
            (1, 1, 1),
        )
    )

    assert buffer.prepare_progressive_reshape(
        _descriptor((0, 16, 16), (2, 3, 4)),
        _descriptor((0, 160, 128), (2, 3, 4)),
    )
    assert buffer._retained_progressive_target is superseded_target
    superseded_target.delete.assert_not_called()

    assert buffer.start_progressive_reshape(
        (2, 3, 4), np.uint16, clim=(0, 2000)
    )
    assert buffer._back is superseded_target
    assert buffer._retained_progressive_target is None
    assert buffer._front is old_front


def test_superseded_different_shape_progressive_reshape_deletes_old_target(
    buffer,
):
    superseded_target = _texture((2, 3, 4))
    superseded_target.delete = Mock()
    buffer._back = superseded_target
    buffer._progressive_transition = {
        'fallback': buffer._stable_descriptor,
        'target': _descriptor((0, 80, 64), (2, 3, 4)),
        'fallback_matrix': np.eye(4),
    }
    buffer._residency_texture = None
    buffer._node.disable_progressive_texture = Mock()

    assert buffer.prepare_progressive_reshape(
        _descriptor((0, 16, 16), (2, 3, 4)),
        _descriptor((0, 160, 128), (4, 5, 6)),
    )
    assert buffer._retained_progressive_target is None
    superseded_target.delete.assert_called_once_with()


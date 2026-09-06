"""Fallback retirement must reflect GPU-target validity, not fetch state."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from napari.experimental._texture_swap import DoubleBufferedVolumeTexture


@pytest.mark.parametrize(
    'mask',
    [
        None,
        np.zeros((0,), np.uint8),
        np.zeros((2, 2, 2), np.uint8),
        np.array([0, 255], np.uint8),
    ],
)
def test_completion_request_keeps_fallback_for_missing_target_chunks(mask):
    buffer = _pending_buffer(mask)

    assert not buffer.present()
    buffer._finish_progressive_reshape.assert_not_called()
    buffer._uploads_settled_for.assert_not_called()


def test_last_target_chunk_and_upload_drain_allow_completion():
    mask = np.array([255, 0], np.uint8)
    buffer = _pending_buffer(mask)
    assert not buffer.present()

    mask[1] = 255
    buffer._uploads_settled_for.return_value = False
    assert not buffer.present()
    buffer._finish_progressive_reshape.assert_not_called()

    buffer._uploads_settled_for.return_value = True
    assert buffer.present()
    buffer._uploads_settled_for.assert_called_with([11, 12])
    buffer._finish_progressive_reshape.assert_called_once_with()


def test_fully_staged_target_still_requires_completion_request():
    buffer = _pending_buffer(np.full((2, 2, 2), 255, np.uint8))
    buffer._progressive_complete_requested = False
    assert not buffer.present()
    buffer._finish_progressive_reshape.assert_not_called()


def test_async_small_slice_does_not_claim_unloaded_pixels_are_resident():
    buffer = _pending_buffer(np.zeros((1, 1, 1), np.uint8))
    buffer._shape = (2, 2, 2)
    buffer._front = SimpleNamespace(id=10)
    buffer._back.set_clim = Mock()
    buffer._wrapped_set_data = None
    buffer._node = SimpleNamespace(
        _texture=buffer._front, set_data=Mock(),
    )
    buffer.seed_progressive_target = Mock()
    volume = np.zeros(buffer.shape, np.uint16)
    buffer.attach_set_data()

    buffer._node.set_data(volume, clim=(0, 2000))

    buffer.seed_progressive_target.assert_not_called()
    buffer._back.set_clim.assert_called_once_with((0, 2000))
    assert buffer._node._last_data is volume
    assert not buffer.progressive_fully_resident


def test_pending_reshape_does_not_seed_unknown_async_slice():
    buffer = _pending_buffer(np.zeros((1, 1, 1), np.uint8))
    buffer._progressive_pending = {'target': {}}
    buffer._node = SimpleNamespace(enable_progressive_texture=Mock())
    buffer.start_progressive_reshape = Mock(return_value=True)
    buffer.seed_progressive_target = Mock()
    volume = np.zeros((2, 2, 2), np.uint16)

    buffer.stage_reshape(volume, clim=(0, 2000))

    buffer.start_progressive_reshape.assert_called_once_with(
        volume.shape, volume.dtype, clim=(0, 2000),
    )
    buffer.seed_progressive_target.assert_not_called()


def _pending_buffer(mask):
    """Exercise retirement without allocating a GL context or volume."""
    buffer = object.__new__(DoubleBufferedVolumeTexture)
    buffer._progressive_transition = {}
    buffer._progressive_ready = True
    buffer._progressive_complete_requested = True
    buffer._residency_cpu = mask
    buffer._back = SimpleNamespace(id=11)
    buffer._residency_texture = SimpleNamespace(id=12)
    buffer._uploads_settled_for = Mock(return_value=True)
    buffer._finish_progressive_reshape = Mock(return_value=True)
    return buffer

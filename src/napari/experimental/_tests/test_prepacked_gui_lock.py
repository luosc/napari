"""Prepacked uploads must not wait for a worker's VirtualData lock."""

from types import SimpleNamespace

import numpy as np

from napari.experimental._progressive_loading import ProgressiveLoader


class _ForbiddenLock:
    def __enter__(self):
        raise AssertionError('prepacked uploads must not acquire the data lock')

    @property
    def interval(self):
        self.interval_reads += 1
        if not self.allow_interval:
            raise AssertionError('prepacked uploads must not read interval')
        return None


def test_prepacked_upload_never_reads_interval_or_takes_worker_lock():
    vdata = _VirtualDataStub()
    loader, staged = _loader_stub()
    block = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)

    assert ProgressiveLoader._patch_texture_region(
        loader, vdata, [0, 0, 0], [2, 3, 4], block=block
    )

    assert vdata.interval_reads == 0
    assert len(staged) == 1
    assert staged[0][0] == (0, 0, 0)
    assert np.shares_memory(staged[0][1], block)
    np.testing.assert_array_equal(staged[0][1], block)
    assert loader._texture_patches == 1


def test_prepacked_upload_still_rejects_current_texture_shape_mismatch():
    vdata = _VirtualDataStub()
    loader, staged = _loader_stub(texture_shape=(1, 3, 4))
    block = np.ones((2, 3, 4), dtype=np.uint16)

    assert not ProgressiveLoader._patch_texture_region(
        loader, vdata, [0, 0, 0], [2, 3, 4], block=block
    )

    assert vdata.interval_reads == 0
    assert not staged
    assert loader._texture_patches == 0

"""Prepacked uploads must not wait for a worker's VirtualData lock."""

from types import SimpleNamespace

import numpy as np

from napari.experimental._progressive_loading import ProgressiveLoader


class _ForbiddenLock:
    def __enter__(self):
        raise AssertionError('prepacked uploads must not acquire the data lock')

    def __exit__(self, *args):
        return False


class _VirtualDataStub:
    ndim = 3
    lock = _ForbiddenLock()

    def __init__(self, *, allow_interval=False):
        self.allow_interval = allow_interval
        self.interval_reads = 0

    @property
    def interval(self):
        self.interval_reads += 1
        if not self.allow_interval:
            raise AssertionError('prepacked uploads must not read interval')
        return None


def _loader_stub(texture_shape=(2, 3, 4)):
    staged = []
    texture = SimpleNamespace(
        shape=(*texture_shape, 1), _data_dtype=np.dtype('uint16')
    )
    node = SimpleNamespace(_texture=texture)
    dbuf = SimpleNamespace(
        shape=texture_shape,
        stage=lambda offset, data: staged.append((offset, data)),
    )
    loader = SimpleNamespace(
        _viewer=SimpleNamespace(dims=SimpleNamespace(ndisplay=3)),
        _layer=SimpleNamespace(
            data_level=0, corner_pixels=np.array([[0, 0, 0], [1, 2, 3]])
        ),
        _double_buffer=True,
        _displayed_plane=lambda level: ([0, 1, 2], {}),
        _get_display_node=lambda ndisplay: node,
        _ensure_dbuf=lambda display_node: dbuf,
        _texture_patches=0,
    )
    return loader, staged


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


def test_live_hyperslice_upload_retains_missing_interval_guard():
    vdata = _VirtualDataStub(allow_interval=True)
    loader, staged = _loader_stub()

    assert not ProgressiveLoader._patch_texture_region(
        loader, vdata, [0, 0, 0], [2, 3, 4]
    )

    assert vdata.interval_reads == 1
    assert not staged
    assert loader._texture_patches == 0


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

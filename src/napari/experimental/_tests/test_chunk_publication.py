"""Chunk pixels and real-residency metadata must commit together."""

import threading

import dask.array as da
import numpy as np
import pytest

from napari.experimental._progressive_loading import _apply_chunk
from napari.experimental._virtual_data import VirtualData


def make_data(size=12):
    data = VirtualData(da.zeros(size, chunks=4, dtype=np.uint16))
    data.set_interval((0,), (4,))
    return data


def test_retile_cannot_split_pixel_write_and_residency_publication(monkeypatch):
    data = make_data()
    pixels_written = threading.Event()
    allow_publication = threading.Event()
    retile_started = threading.Event()
    retile_finished = threading.Event()
    errors = []
    original = data.set_offset

    def paused_write(key, value):
        original(key, value)
        pixels_written.set()
        if not allow_publication.wait(5):
            raise TimeoutError('test did not release chunk publication')

    monkeypatch.setattr(data, 'set_offset', paused_write)

    def apply():
        try:
            _apply_chunk(data, (slice(0, 4),), np.full(4, 9, dtype=np.uint16))
        except Exception as error:
            errors.append(error)

    def retile():
        try:
            retile_started.set()
            data.set_interval((4,), (8,))
            retile_finished.set()
        except Exception as error:
            errors.append(error)

    writer = threading.Thread(target=apply)
    mover = threading.Thread(target=retile)
    writer.start()
    try:
        assert pixels_written.wait(2)
        mover.start()
        assert retile_started.wait(2)
        # Previously the pixel lock had already been released here, so
        # retile completed and the delayed writer then published a stale ID.
        assert not retile_finished.wait(0.1)
    finally:
        allow_publication.set()
        writer.join(5)
        if mover.ident is not None:
            mover.join(5)
    assert not writer.is_alive() and not mover.is_alive()
    assert errors == []
    assert retile_finished.is_set()
    assert data.interval == ((4,), (8,))
    assert data.loaded_chunks == set()
    assert data.chunk_source == {}
    data.set_interval((0,), (4,))
    np.testing.assert_array_equal(np.asarray(data[:4]), 0)
    assert not data.is_region_loaded((0,), (4,))


def test_late_outside_chunk_does_not_publish_false_residency():
    data = make_data()
    data.set_interval((4,), (8,))
    _apply_chunk(data, (slice(0, 4),), np.full(4, 9, dtype=np.uint16))
    assert data.loaded_chunks == set()
    assert data.chunk_source == {}
    data.set_interval((0,), (4,))
    assert not data.is_region_loaded((0,), (4,))
    np.testing.assert_array_equal(np.asarray(data[:4]), 0)


def test_partially_clipped_write_keeps_pixels_but_not_full_chunk_id():
    data = make_data()
    data.set_interval((4,), (8,))
    _apply_chunk(data, (slice(0, 8),), np.arange(8, dtype=np.uint16))
    np.testing.assert_array_equal(np.asarray(data[4:8]), [4, 5, 6, 7])
    assert data.loaded_chunks == set()
    assert data.chunk_source == {}
    assert not data.is_region_loaded((4,), (8,))


def test_noncanonical_partial_chunk_is_not_complete_residency():
    data = make_data()
    _apply_chunk(data, (slice(1, 3),), np.full(2, 7, dtype=np.uint16))
    np.testing.assert_array_equal(np.asarray(data[:4]), [0, 7, 7, 0])
    assert data.loaded_chunks == set()
    assert data.chunk_source == {}


def test_short_chunk_rejected_by_set_offset_is_not_marked_loaded():
    data = make_data()
    _apply_chunk(data, (slice(0, 4),), np.full(2, 7, dtype=np.uint16))
    np.testing.assert_array_equal(np.asarray(data[:4]), 0)
    assert data.loaded_chunks == set()
    assert data.chunk_source == {}


def test_write_error_does_not_publish_loaded_or_provenance():
    data = make_data()
    data.hyperslice.flags.writeable = False
    with pytest.raises(ValueError, match='read-only'):
        _apply_chunk(data, (slice(0, 4),), np.full(4, 7, dtype=np.uint16))
    assert data.loaded_chunks == set()
    assert data.chunk_source == {}


@pytest.mark.parametrize('start,stop', [(0, 4), (8, 10)])
def test_complete_regular_and_edge_chunks_publish_real_pixels(start, stop):
    data = make_data(size=10)
    data.set_interval((start,), (stop,))
    pixels = np.arange(start, stop, dtype=np.uint16) + 11
    _apply_chunk(data, (slice(start, stop),), pixels)
    np.testing.assert_array_equal(np.asarray(data[start:stop]), pixels)
    key = ((start, stop),)
    assert data.loaded_chunks == {key}
    assert data.chunk_source == {key: data.scale_level}
    assert data.is_region_loaded((start,), (stop,))

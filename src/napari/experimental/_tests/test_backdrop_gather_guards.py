"""Bounded backdrop gathers preserve samples and real-chunk ownership."""

import dask.array as da
import numpy as np
import pytest

from napari.experimental import _virtual_data as virtual_data_module
from napari.experimental._virtual_data import (
    MultiScaleVirtualData,
    VirtualData,
    chunk_ids_in_region,
)


def _mark_loaded(data, lo=None, hi=None, value=None):
    with data.lock:
        lo = data._min_coord if lo is None else lo
        hi = data._max_coord if hi is None else hi
        if value is not None:
            key = tuple(
                slice(a - origin, b - origin)
                for a, b, origin in zip(lo, hi, data._min_coord, strict=True)
            )
            data.hyperslice[key] = value
        data.loaded_chunks.update(
            chunk_ids_in_region(data._boundaries, lo, hi)
        )


def _pyramid():
    base = da.zeros((8, 8), chunks=(2, 2), dtype=np.uint16)
    coarse = np.arange(16, dtype=np.uint16).reshape(4, 4) + 1
    data = MultiScaleVirtualData([base, coarse])
    data[0].set_interval((0, 0), (8, 8))
    data[1].set_interval((0, 0), (4, 4))
    data[1].set_offset((slice(0, 4), slice(0, 4)), coarse)
    return data


def _forbid_gather(monkeypatch, data):
    def forbidden(*_args):
        pytest.fail('already loaded region must not gather a backdrop')

    monkeypatch.setattr(data, 'backdrop_for', lambda *_args: forbidden)


def test_region_loaded_is_not_interval_coverage():
    data = _pyramid()[0]
    assert data.covers((0, 0), (8, 8))
    assert not data.is_region_loaded((0, 0), (8, 8))
    data.chunk_source[((0, 2), (0, 2))] = 1
    assert not data.is_region_loaded((0, 0), (2, 2))
    _mark_loaded(data, (0, 0), (2, 2))
    assert data.is_region_loaded((0, 0), (2, 2))
    assert data.is_region_loaded((1, 1), (2, 2))
    assert not data.is_region_loaded((0, 0), (3, 2))


@pytest.mark.parametrize(
    ('lo', 'hi'),
    [
        ((-1, 0), (2, 2)),
        ((0, 0), (9, 8)),
        ((1, 0), (1, 2)),
        ((2, 0), (1, 2)),
        ((0,), (2,)),
        ((0, 0), (2,)),
        ((0, 0, 0), (2, 2, 2)),
    ],
)
def test_region_loaded_rejects_invalid_or_uncovered_regions(lo, hi):
    data = _pyramid()[0]
    _mark_loaded(data)
    assert not data.is_region_loaded(lo, hi)


def test_region_loaded_without_resident_interval():
    data = VirtualData(np.zeros((4, 4), dtype=np.uint16))
    assert not data.is_region_loaded((0, 0), (4, 4))


def test_region_loaded_checks_chunk_set_under_reentrant_lock():
    data = _pyramid()[0]
    _mark_loaded(data)

    class CheckedSet(set):
        def __contains__(self, key):
            assert data.lock._is_owned()
            return super().__contains__(key)

    data.loaded_chunks = CheckedSet(data.loaded_chunks)
    assert data.is_region_loaded((0, 0), (8, 8))
    with data.lock:
        assert data.is_region_loaded((0, 0), (8, 8))


def test_region_loaded_respects_irregular_chunks_and_interval_move():
    array = da.zeros((9, 11), chunks=((2, 3, 4), (3, 2, 6)))
    data = VirtualData(array)
    data.set_interval((0, 0), (5, 5))
    _mark_loaded(data)
    assert data.is_region_loaded((1, 1), (5, 5))
    data.set_interval((2, 3), (9, 11))
    assert data.is_region_loaded((2, 3), (5, 5))
    assert not data.is_region_loaded((0, 0), (2, 3))
    assert not data.is_region_loaded((2, 3), (9, 11))


def test_fully_loaded_region_skips_gather(monkeypatch):
    data = _pyramid()
    _mark_loaded(data[0], value=99)
    _forbid_gather(monkeypatch, data)
    assert not data.fill_unloaded_from(0, 1)
    np.testing.assert_array_equal(data[0].hyperslice, 99)


def test_loaded_clipped_region_skips_gather_with_missing_neighbors(
    monkeypatch,
):
    data = _pyramid()
    _mark_loaded(data[0], (0, 0), (2, 2), value=99)
    _forbid_gather(monkeypatch, data)
    assert not data.fill_unloaded_from(0, 1, region=((-3, -3), (2, 2)))
    assert not data[0].is_region_loaded((0, 0), (8, 8))


def test_partially_loaded_region_fills_only_missing_chunks():
    data = _pyramid()
    _mark_loaded(data[0], (0, 0), (2, 2), value=99)
    assert data.fill_unloaded_from(0, 1)
    expected = data[1].hyperslice.repeat(2, axis=0).repeat(2, axis=1)
    expected[:2, :2] = 99
    np.testing.assert_array_equal(data[0].hyperslice, expected)
    assert len(data[0].loaded_chunks) == 1
    assert data[0].chunk_source[((2, 4), (0, 2))] == 1


def test_completion_during_gather_stops_later_slabs(monkeypatch):
    data = _pyramid()
    original = data.backdrop_for(0, 1)
    calls = []

    def gather(lo, hi):
        calls.append((tuple(lo), tuple(hi)))
        content = original(lo, hi)
        _mark_loaded(data[0], value=99)
        return content

    monkeypatch.setattr(data, 'backdrop_for', lambda *_args: gather)
    monkeypatch.setattr(virtual_data_module, 'BACKDROP_GATHER_SLAB_BYTES', 32)
    assert not data.fill_unloaded_from(0, 1)
    assert calls == [((0, 0), (2, 8))]
    np.testing.assert_array_equal(data[0].hyperslice, 99)


def test_partial_completion_skips_only_real_slabs(monkeypatch):
    data = _pyramid()
    original = data.backdrop_for(0, 1)
    calls = []

    def gather(lo, hi):
        calls.append((tuple(lo), tuple(hi)))
        if len(calls) == 1:
            _mark_loaded(data[0], (2, 0), (6, 8), value=99)
        return original(lo, hi)

    monkeypatch.setattr(data, 'backdrop_for', lambda *_args: gather)
    monkeypatch.setattr(virtual_data_module, 'BACKDROP_GATHER_SLAB_BYTES', 32)
    assert data.fill_unloaded_from(0, 1)
    assert calls == [((0, 0), (2, 8)), ((6, 0), (8, 8))]
    expected = data[1].hyperslice.repeat(2, axis=0).repeat(2, axis=1)
    expected[2:6] = 99
    np.testing.assert_array_equal(data[0].hyperslice, expected)


def test_interval_replaced_during_gather_rejects_stale_result(monkeypatch):
    data = _pyramid()
    original = data.backdrop_for(0, 1)
    calls = []

    def gather(lo, hi):
        calls.append((tuple(lo), tuple(hi)))
        content = original(lo, hi)
        data[0].set_interval((4, 4), (8, 8))
        return content

    monkeypatch.setattr(data, 'backdrop_for', lambda *_args: gather)
    monkeypatch.setattr(virtual_data_module, 'BACKDROP_GATHER_SLAB_BYTES', 32)
    assert not data.fill_unloaded_from(0, 1)
    assert len(calls) == 1
    assert data[0].interval == ((4, 4), (8, 8))
    np.testing.assert_array_equal(data[0].hyperslice, 0)


def test_interval_replaced_before_recursive_slab_is_not_adopted(monkeypatch):
    data = _pyramid()
    original = data.fill_unloaded_from
    recursive_calls = []

    def fill(level, src_level, region=None, **kwargs):
        if kwargs.get('_expected_destination') is not None:
            recursive_calls.append(region)
            data[0].set_interval((0, 0), (4, 8))
        return original(level, src_level, region, **kwargs)

    monkeypatch.setattr(data, 'fill_unloaded_from', fill)
    monkeypatch.setattr(virtual_data_module, 'BACKDROP_GATHER_SLAB_BYTES', 32)
    _forbid_gather(monkeypatch, data)
    assert not data.fill_unloaded_from(0, 1)
    assert len(recursive_calls) == 1
    assert data[0].interval == ((0, 0), (4, 8))
    np.testing.assert_array_equal(data[0].hyperslice, 0)


def _sampling_case(high_shape, source_shape, source_lo, source_hi):
    base = np.zeros(high_shape, dtype=np.uint16)
    source = np.arange(np.prod(source_shape), dtype=np.uint16).reshape(
        source_shape
    )
    # Unit chunks let the test request an exactly shifted source interval.
    data = MultiScaleVirtualData([base, da.from_array(source, chunks=1)])
    data[1].set_interval(source_lo, source_hi)
    data[1].set_offset(tuple(slice(0, s) for s in source_shape), source)
    return data


def _reference_backdrop(data, level, src_level, lo, hi):
    """Original nearest-neighbor coordinate rule, independent of crop/take."""
    source = data[src_level]
    indices = []
    for axis in range(data.ndim):
        ratio = (
            data._scale_factors[level][axis]
            / data._scale_factors[src_level][axis]
        )
        coords = (np.arange(lo[axis], hi[axis]) + 0.5) * ratio
        index = coords.astype(np.int64) - source._min_coord[axis]
        indices.append(np.clip(index, 0, source.hyperslice.shape[axis] - 1))
    return source.hyperslice[np.ix_(*indices)]


@pytest.mark.parametrize(
    ('high_shape', 'source_shape', 'source_lo', 'source_hi', 'lo', 'hi'),
    [
        ((8, 12), (4, 6), (0, 0), (4, 6), (0, 0), (8, 12)),
        ((9, 15), (4, 7), (1, 2), (4, 6), (1, 3), (8, 14)),
        ((9, 15), (4, 7), (1, 2), (4, 6), (-3, -4), (13, 20)),
        ((7, 19, 23), (7, 8, 5), (1, 2, 1), (6, 7, 4), (2, 5, 3), (6, 17, 21)),
        ((5, 9, 13), (3, 4, 7), (0, 0, 0), (3, 4, 7), (0, 0, 0), (5, 9, 13)),
        (
            (6, 11, 13),
            (6, 11, 13),
            (1, 1, 1),
            (5, 9, 11),
            (2, 3, 4),
            (4, 7, 9),
        ),
        ((9, 15), (4, 7), (1, 2), (4, 6), (2, 3), (2, 10)),
        ((5, 9, 13), (3, 4, 7), (0, 0, 0), (3, 4, 7), (2, 3, 4), (4, 3, 9)),
    ],
)
def test_cropped_gather_matches_original_samples(
    high_shape, source_shape, source_lo, source_hi, lo, hi
):
    data = _sampling_case(high_shape, source_shape, source_lo, source_hi)
    expected = _reference_backdrop(data, 0, 1, lo, hi)
    result = data.backdrop_for(0, 1)(lo, hi)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == data[1].dtype
    assert not np.shares_memory(result, data[1].hyperslice)


def test_cropped_gather_can_sample_from_finer_level():
    data = _sampling_case((9, 15), (4, 7), (0, 0), (4, 7))
    data[0].set_interval((0, 0), (9, 15))
    data[0].set_offset(
        (slice(0, 9), slice(0, 15)), np.arange(135).reshape(9, 15)
    )
    expected = _reference_backdrop(data, 1, 0, (1, 1), (4, 6))
    np.testing.assert_array_equal(
        data.backdrop_for(1, 0)((1, 1), (4, 6)), expected
    )


def test_take_intermediates_are_bounded_by_requested_source_crop(monkeypatch):
    data = _sampling_case(
        (6, 120, 200), (6, 60, 100), (0, 0, 0), (6, 60, 100)
    )
    lo, hi = (1, 30, 80), (5, 50, 88)
    expected = _reference_backdrop(data, 0, 1, lo, hi)
    calls = []
    original_take = np.take

    def checked_take(array, indices, axis):
        assert not data[1].lock._is_owned()
        result = original_take(array, indices, axis=axis)
        calls.append((array.shape, result.shape, axis))
        return result

    monkeypatch.setattr(np, 'take', checked_take)
    actual = data.backdrop_for(0, 1)(lo, hi)
    np.testing.assert_array_equal(actual, expected)
    assert calls == [
        ((4, 10, 4), (4, 20, 4), 1),
        ((4, 20, 4), (4, 20, 8), 2),
    ]


def test_slabbed_shifted_odd_gather_matches_unslabbed(monkeypatch):
    data = _sampling_case(
        (7, 19, 23), (7, 8, 5), (1, 2, 1), (6, 7, 4)
    )
    lo, hi = (2, 5, 3), (6, 17, 21)
    expected = _reference_backdrop(data, 0, 1, lo, hi)
    data[0].set_interval((0, 0, 0), (7, 19, 23))
    monkeypatch.setattr(virtual_data_module, 'BACKDROP_GATHER_SLAB_BYTES', 192)
    assert data.fill_unloaded_from(0, 1, region=(lo, hi))
    np.testing.assert_array_equal(
        data[0].hyperslice[2:6, 5:17, 3:21], expected
    )


def test_no_source_or_same_level_has_no_backdrop():
    data = _pyramid()
    assert data.backdrop_for(0, 0) is None
    empty = MultiScaleVirtualData([np.zeros((8, 8)), np.zeros((4, 4))])
    assert empty.backdrop_for(0, 1)((0, 0), (8, 8)) is None

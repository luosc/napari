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


def test_partially_loaded_region_fills_only_missing_chunks():
    data = _pyramid()
    _mark_loaded(data[0], (0, 0), (2, 2), value=99)
    assert data.fill_unloaded_from(0, 1)
    expected = data[1].hyperslice.repeat(2, axis=0).repeat(2, axis=1)
    expected[:2, :2] = 99
    np.testing.assert_array_equal(data[0].hyperslice, expected)
    assert len(data[0].loaded_chunks) == 1
    assert data[0].chunk_source[((2, 4), (0, 2))] == 1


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



"""Committed geometry reads must not wait behind large pixel copies."""

import threading

import dask.array as da
import numpy as np
import pytest

from napari.experimental._virtual_data import VirtualData


def _data(cls=VirtualData):
    data = cls(da.zeros((12, 12), chunks=(2, 2), dtype=np.uint16))
    data.set_interval((0, 0), (4, 4))
    data.hyperslice.fill(7)
    data.loaded_chunks.add(((0, 2), (0, 2)))
    data.chunk_source[((0, 2), (0, 2))] = 0
    return data


def _start_call(call):
    started = threading.Event()
    done = threading.Event()
    errors = []

    def run():
        started.set()
        try:
            call()
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert started.wait(1)
    return thread, done, errors


def _join(call):
    thread, done, errors = call
    thread.join(2)
    assert done.is_set()
    assert not thread.is_alive()
    if errors:
        raise errors[0]


@pytest.mark.parametrize(
    ('lo', 'hi'),
    [((0, 0), (4, 4)), ((1, 1), (3, 3)), ((-5, -2), (4, 3))],
)
def test_same_chunk_aligned_interval_ignores_held_pixel_lock(lo, hi):
    data = _data()
    before = (data.hyperslice, data.loaded_chunks, data.chunk_source)

    def forbidden(*_args):
        pytest.fail('idempotent set_interval must not call backdrop')

    with data.lock:
        call = _start_call(
            lambda: data.set_interval(lo, hi, backdrop=forbidden)
        )
        finished_while_locked = call[1].wait(1)
    _join(call)
    assert finished_while_locked
    assert all(
        old is new
        for old, new in zip(
            before,
            (data.hyperslice, data.loaded_chunks, data.chunk_source),
            strict=True,
        )
    )
    np.testing.assert_array_equal(data.hyperslice, 7)
    assert data.loaded_chunks == {((0, 2), (0, 2))}
    assert data.chunk_source == {((0, 2), (0, 2)): 0}


def test_different_interval_still_waits_for_pixel_lock():
    data = _data()
    with data.lock:
        call = _start_call(lambda: data.set_interval((2, 2), (8, 8)))
        finished_while_locked = call[1].wait(0.05)
        assert data.interval == ((0, 0), (4, 4))
    _join(call)
    assert not finished_while_locked
    assert data.interval == ((2, 2), (8, 8))


def test_interval_and_covers_read_metadata_while_pixel_lock_is_held():
    data = _data()
    results = []
    with data.lock:
        call = _start_call(
            lambda: results.append(
                (
                    data.interval,
                    data.covers((1, 1), (4, 4)),
                    data.covers((0, 0), (5, 4)),
                )
            )
        )
        finished_while_locked = call[1].wait(1)
    _join(call)
    assert finished_while_locked
    assert results == [(((0, 0), (4, 4)), True, False)]


@pytest.mark.parametrize('operation', ['write', 'real_loaded_check', 'read'])
def test_pixel_operations_still_wait_for_pixel_lock(operation):
    data = _data()

    def operate():
        if operation == 'write':
            data.set_offset((slice(0, 2), slice(0, 2)), np.zeros((2, 2)))
        elif operation == 'read':
            np.asarray(data)
        else:
            data.is_region_loaded((0, 0), (4, 4))

    with data.lock:
        call = _start_call(operate)
        finished_while_locked = call[1].wait(0.05)
    _join(call)
    assert not finished_while_locked


def test_uninitialized_metadata_snapshot():
    data = VirtualData(np.zeros((4, 4)))
    assert data.interval is None
    assert not data.covers((0, 0), (4, 4))


def test_concurrent_commit_cannot_publish_mixed_bounds():
    class PausedCommitData(VirtualData):
        pause_commit = False

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == '_min_coord' and self.pause_commit:
                self.pause_commit = False
                commit_gap.set()
                if not finish_commit.wait(2):
                    raise RuntimeError('test did not release commit barrier')

    commit_gap = threading.Event()
    finish_commit = threading.Event()
    data = _data(PausedCommitData)
    old_snapshot = data.interval
    data.pause_commit = True
    writer = _start_call(lambda: data.set_interval((2, 2), (8, 8)))
    mixed_request = None
    try:
        assert commit_gap.wait(1)
        # The writer is paused between its two field assignments. Only the
        # previously committed tuple may be visible to metadata readers.
        assert data._min_coord == [2, 2]
        assert data._max_coord == [4, 4]
        assert data.interval is old_snapshot
        assert data.covers((0, 0), (4, 4))
        assert not data.covers((2, 2), (8, 8))
        data.set_interval((0, 0), (4, 4))  # valid old-commit linearization
        # This request matches the mixed fields, but neither committed
        # interval. It must not falsely take an idempotent fast path.
        mixed_request = _start_call(
            lambda: data.set_interval((2, 2), (4, 4))
        )
        assert not mixed_request[1].wait(0.05)
    finally:
        finish_commit.set()
        _join(writer)
        if mixed_request is not None:
            _join(mixed_request)
    assert old_snapshot == ((0, 0), (4, 4))
    assert data.interval == ((2, 2), (4, 4))
    assert data.hyperslice.shape == (2, 2)


def test_allocation_failure_keeps_last_commit_and_data(monkeypatch):
    data = _data()
    previous = (
        data.interval, data.hyperslice, data.loaded_chunks, data.chunk_source
    )

    def fail_allocation(*_args, **_kwargs):
        raise MemoryError('simulated allocation failure')

    monkeypatch.setattr(np, 'zeros', fail_allocation)
    with pytest.raises(MemoryError, match='simulated'):
        data.set_interval((2, 2), (8, 8))
    current = (
        data.interval, data.hyperslice, data.loaded_chunks, data.chunk_source
    )
    assert all(a is b for a, b in zip(previous, current, strict=True))
    assert data._min_coord == [0, 0]
    assert data._max_coord == [4, 4]
    data.set_interval((0, 0), (4, 4))


def test_bookkeeping_failure_does_not_partially_commit_geometry():
    class FailingChunkSet(set):
        def __iter__(self):
            raise MemoryError('simulated bookkeeping failure')

    data = _data()
    data.loaded_chunks = FailingChunkSet(data.loaded_chunks)
    previous_array = data.hyperslice
    previous_snapshot = data.interval
    with pytest.raises(MemoryError, match='bookkeeping'):
        data.set_interval((2, 2), (8, 8))
    assert data.interval is previous_snapshot
    assert data.hyperslice is previous_array
    assert data._min_coord == [0, 0]
    assert data._max_coord == [4, 4]
    assert data.translate == (0, 0)


def test_backdrop_reentry_does_not_treat_outer_pending_interval_as_committed():
    data = _data()
    nested_seen = []

    def backdrop(lo, hi):
        assert data.interval == ((0, 0), (4, 4))
        # The same as-yet-uncommitted target still represents a real change.
        data.set_interval(lo, hi)
        nested_seen.append(data.interval)
        assert data.hyperslice.shape == (6, 6)
        return np.full((6, 6), 5, dtype=np.uint16)

    data.set_interval((2, 2), (8, 8), backdrop=backdrop, backdrop_source=1)
    assert nested_seen == [((2, 2), (8, 8))]
    assert data.interval == ((2, 2), (8, 8))
    assert data.hyperslice.shape == (6, 6)
    np.testing.assert_array_equal(data.hyperslice[:2, :2], 7)
    # Like ordinary overlapping intervals, retain the newest committed
    # pixels (including provisional zeros), not an older outer backdrop.
    np.testing.assert_array_equal(data.hyperslice[2:, 2:], 0)


def test_backdrop_reentry_then_outer_failure_preserves_nested_commit(
    monkeypatch,
):
    data = _data()

    def backdrop(_lo, _hi):
        data.set_interval((6, 6), (10, 10))
        return np.zeros((6, 6), dtype=np.uint16)

    def fail_conversion(*_args, **_kwargs):
        raise MemoryError('simulated conversion failure')

    monkeypatch.setattr(np, 'ascontiguousarray', fail_conversion)
    with pytest.raises(MemoryError, match='conversion'):
        data.set_interval((2, 2), (8, 8), backdrop=backdrop)
    assert data.interval == ((6, 6), (10, 10))
    assert data._min_coord == [6, 6]
    assert data._max_coord == [10, 10]
    assert data.hyperslice.shape == (4, 4)


def test_backdrop_reentry_preserves_nested_real_pixels_and_loaded_flags():
    data = _data()
    real_key = ((6, 8), (6, 8))

    def backdrop(_lo, _hi):
        data.set_interval((6, 6), (10, 10))
        data.set_offset(
            (slice(6, 8), slice(6, 8)), np.full((2, 2), 99, dtype=np.uint16)
        )
        data.loaded_chunks.add(real_key)
        data.chunk_source[real_key] = 0
        return np.full((6, 6), 5, dtype=np.uint16)

    data.set_interval((2, 2), (8, 8), backdrop=backdrop, backdrop_source=1)
    assert data.interval == ((2, 2), (8, 8))
    assert data.is_region_loaded((6, 6), (8, 8))
    assert data.loaded_chunks == {real_key}
    assert data.chunk_source[real_key] == 0
    np.testing.assert_array_equal(data.hyperslice[4:6, 4:6], 99)
    np.testing.assert_array_equal(data.hyperslice[:4, :4], 5)


def test_snapshot_is_published_after_bookkeeping_and_pixels():
    class CheckedPublicationData(VirtualData):
        def __setattr__(self, name, value):
            if name == '_committed_interval' and value is not None:
                assert tuple(self._min_coord) == value[0]
                assert tuple(self._max_coord) == value[1]
                assert self.hyperslice.shape == tuple(
                    hi - lo for lo, hi in zip(*value, strict=True)
                )
                for key in self.loaded_chunks | self.chunk_source.keys():
                    assert all(
                        lo <= start < stop <= hi
                        for lo, hi, (start, stop) in zip(
                            *value, key, strict=True
                        )
                    )
            super().__setattr__(name, value)

    data = _data(CheckedPublicationData)
    data.set_interval((2, 2), (8, 8))
    assert data.interval == ((2, 2), (8, 8))
    assert data.loaded_chunks == set()
    assert data.chunk_source == {}

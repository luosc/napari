"""Deterministic late-worker tests without creating a GL context."""

from itertools import product
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest

from napari.experimental import _progressive_loading as progressive
from napari.experimental._virtual_data import VirtualData


class Signal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def emit(self, value):
        for callback in self.callbacks:
            callback(value)


class DeferredWorker:
    def __init__(self, function):
        self.function = function
        self.returned = Signal()
        self.errored = Signal()

    def start(self):
        pass

    def finish(self):
        self.returned.emit(self.function())


class Buffer:
    def __init__(self):
        self._progressive_transition = None
        self._stable_descriptor = None
        self._front = object()
        self._reshape_pending = False
        self.dirty = False
        self.progressive_fully_resident = False
        self.releases = 0
        self.presents = 0

    @property
    def progressive_active(self):
        return self._progressive_transition is not None

    def matches(self, node):
        return True

    def release_presents(self):
        self.releases += 1

    def present(self):
        self.presents += 1


@pytest.fixture
def repair(monkeypatch):
    vdata = VirtualData(da.ones((8, 8, 8), chunks=(4, 4, 4)))
    vdata.set_interval((0, 0, 0), (8, 8, 8))
    loader = object.__new__(progressive.ProgressiveLoader)
    loader._closed = False
    loader._generation = 7
    loader._repair_worker = None
    loader._repair_again = False
    loader._data = [vdata, vdata]
    loader._resident_level = 1
    loader._dbuf = Buffer()
    loader._layer = SimpleNamespace(
        visible=True, data_level=0,
        _slice_input=SimpleNamespace(displayed=(0, 1, 2)),
    )
    loader._viewer = SimpleNamespace(dims=SimpleNamespace(ndisplay=3))
    loader._active_progressive_texture = None
    loader._active = (0, (0, 0, 0), (8, 8, 8))
    loader._chunks_done = 0
    loader._chunks_total = 8
    state = SimpleNamespace(
        loader=loader, vdata=vdata, workers=[], fills=[], refreshes=[],
        interval=((0, 0, 0), (8, 8, 8)), backlog=0,
    )
    loader._level_interval = lambda _level: tuple(
        np.array(part) for part in state.interval
    )
    loader._get_display_node = lambda: object()
    loader._upload_backlog_bytes = lambda: state.backlog
    loader._texture_descriptor_3d = lambda _level, corners, _axes: {
        'origin': tuple(corners[0]),
        'shape': tuple(corners[1] - corners[0] + 1),
        'scale_factor': (1, 1, 1),
        'chunk_shape': (4, 4, 4),
    }
    loader._refresh = lambda **kwargs: state.refreshes.append(kwargs)
    loader._backdrop_fill_layered = (
        lambda *args, **kwargs: state.fills.append((args, kwargs)) or True
    )

    def factory(function):
        def create():
            worker = DeferredWorker(function)
            state.workers.append(worker)
            return worker
        return create

    monkeypatch.setattr(progressive, 'thread_worker', factory)

    def load_cpu():
        keys = progressive.chunk_slices(vdata)
        vdata.loaded_chunks.update(
            progressive._chunk_id(key) for key in product(*keys)
        )

    def load_gpu():
        load_cpu()
        loader._chunks_done = loader._chunks_total
        loader._active_progressive_texture = (loader._dbuf, id(loader._dbuf._front))
        loader._dbuf._stable_descriptor = loader._texture_descriptor_3d(
            0, np.array([[0, 0, 0], [7, 7, 7]]), (0, 1, 2)
        )

    state.load_cpu = load_cpu
    state.load_gpu = load_gpu
    return state


@pytest.mark.parametrize(
    'change',
    ['generation', 'interval', 'data', 'buffer', 'transition', 'level',
     'ndisplay', 'axes', 'hidden', 'closed'],
)
def test_late_repair_cannot_refresh_or_release_replacement(repair, change):
    loader = repair.loader
    old_buffer = loader._dbuf
    loader._repair_backdrop()
    worker = repair.workers[0]
    result = worker.function()  # hold its successful callback back
    if change == 'generation':
        loader._generation += 1
    elif change == 'interval':
        repair.interval = ((0, 0, 0), (4, 8, 8))
    elif change == 'data':
        loader._data = list(loader._data)
    elif change == 'buffer':
        loader._dbuf = Buffer()
    elif change == 'transition':
        loader._dbuf._progressive_transition = {'target': {}}
    elif change == 'level':
        loader._layer.data_level = 1
    elif change == 'ndisplay':
        loader._viewer.dims.ndisplay = 2
    elif change == 'axes':
        loader._layer._slice_input.displayed = (2, 1, 0)
    elif change == 'hidden':
        loader._layer.visible = False
    else:
        loader._closed = True
    worker.returned.emit(result)
    assert loader._repair_worker is None
    assert old_buffer.releases == loader._dbuf.releases == 0
    assert repair.refreshes == []


def test_replaced_worker_callback_cannot_clear_new_worker_or_followup(repair):
    loader = repair.loader
    loader._repair_backdrop()
    old_worker = repair.workers[0]
    replacement = object()
    loader._repair_worker = replacement
    loader._repair_again = True
    old_worker.returned.emit((True, False))
    assert loader._repair_worker is replacement
    assert loader._repair_again
    assert loader._dbuf.releases == 0
    assert repair.refreshes == []


def test_stale_repair_preserves_needed_latest_region_followup(repair):
    loader = repair.loader
    loader._repair_backdrop()
    old_worker = repair.workers[0]
    result = old_worker.function()
    loader._generation += 1
    repair.interval = ((0, 0, 0), (4, 8, 8))
    loader._repair_backdrop()
    assert loader._repair_again
    old_worker.returned.emit(result)
    assert len(repair.workers) == 2
    assert loader._repair_worker is repair.workers[1]
    assert loader._dbuf.releases == 0
    assert repair.refreshes == []


def test_cancel_invalidates_old_repair_followup(repair):
    loader = repair.loader
    loader._repair_backdrop()
    worker = repair.workers[0]
    result = worker.function()
    loader._repair_again = True
    loader._held_batches = []
    loader._upload_held_batches = []
    loader._limiter = loader._worker = loader._pbar = None
    loader._close_progress = lambda _pbar: None
    loader._schedule_upload_backpressure_reconcile = lambda: None
    loader._cancel_active()
    assert not loader._repair_again
    worker.returned.emit(result)
    assert loader._repair_worker is None
    assert len(repair.workers) == 1
    assert loader._dbuf.releases == 0
    assert repair.refreshes == []


def test_fully_loaded_gpu_target_does_not_start_repair(repair):
    repair.load_gpu()
    repair.loader._repair_again = True
    repair.loader._repair_backdrop()
    assert repair.workers == []
    assert repair.fills == []
    assert repair.refreshes == []
    assert not repair.loader._repair_again


@pytest.mark.parametrize('gpu_covered', [False, True])
def test_fetch_completing_before_repair_callback_checks_gpu_coverage(
    repair, gpu_covered
):
    loader = repair.loader
    loader._repair_backdrop()
    worker = repair.workers[0]
    result = worker.function()
    loader._repair_again = True
    repair.load_cpu()
    if gpu_covered:
        repair.load_gpu()
    worker.returned.emit(result)
    assert loader._repair_worker is None
    assert len(repair.workers) == 1
    assert not loader._repair_again
    assert loader._dbuf.releases == 1
    assert bool(repair.refreshes) is not gpu_covered


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_real_cpu_data_skips_gather_but_retains_unknown_gpu_refresh(repair, ndisplay):
    loader = repair.loader
    loader._viewer.dims.ndisplay = ndisplay
    repair.load_cpu()
    loader._repair_backdrop()
    repair.workers[0].finish()
    assert repair.fills == []
    assert repair.refreshes == [{'force': True}]


def test_geometry_descriptor_alone_is_not_gpu_coverage(repair):
    repair.load_gpu()
    repair.loader._active_progressive_texture = None
    assert not repair.loader._repair_gpu_region_complete(0, (0, 0, 0), (8, 8, 8))


def test_gpu_upload_backlog_keeps_required_refresh(repair):
    repair.load_gpu()
    repair.backlog = 1
    repair.loader._repair_backdrop()
    repair.workers[0].finish()
    assert repair.refreshes == [{'force': True}]


def test_progressive_fallback_drops_needless_repair_followup(repair):
    loader = repair.loader
    loader._dbuf._progressive_transition = {'target': {}}
    loader._repair_again = True
    loader._repair_backdrop()
    assert repair.workers == []
    assert not loader._repair_again

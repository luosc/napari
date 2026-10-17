import os
import sys
import threading
import time

import dask.array as da
import numpy as np
import pytest

qtpy = pytest.importorskip('qtpy', reason='requires Qt backend')

pytestmark = [
    pytest.mark.skipif(
        sys.platform == 'darwin' and os.environ.get('CI') == 'true',
        reason='Progressive loading tests hang on macOS CI (no real display)',
    ),
    pytest.mark.skipif(
        qtpy.API_NAME.startswith('PySide'),
        reason='QTimer wedge under pytest with PySide6; see #9067',
    ),
]

from napari.experimental import _progressive_loading  # noqa: E402
from napari.experimental._progressive_loading import (  # noqa: E402
    ProgressiveLoader,
    add_progressive_loading_image,
    chunk_priority_2D,
    chunk_priority_3D,
    chunk_slices,
)
from napari.experimental._virtual_data import VirtualData  # noqa: E402


@pytest.fixture
def multiscale_arrays():
    """A small in-memory multiscale pyramid backed by dask."""
    base = np.random.default_rng(0).integers(
        1,
        255,
        size=(256, 256),
        dtype=np.uint8,
    )
    levels = [base, base[::2, ::2].copy(), base[::4, ::4].copy()]
    return [da.from_array(level, chunks=(32, 32)) for level in levels]


# ---------- chunk geometry ----------


def test_chunk_slices_full(multiscale_arrays):
    vdata = VirtualData(multiscale_arrays[0])
    slices = chunk_slices(vdata)
    assert len(slices) == 2
    assert len(slices[0]) == 256 // 32
    assert slices[0][0] == slice(0, 32)
    assert slices[0][-1] == slice(224, 256)


def test_chunk_slices_interval(multiscale_arrays):
    vdata = VirtualData(multiscale_arrays[0])
    interval = ((40, 0), (100, 32))
    slices = chunk_slices(vdata, interval=interval)
    assert slices[0] == [slice(32, 64), slice(64, 96), slice(96, 128)]
    assert slices[1] == [slice(0, 32)]


def test_chunk_slices_accepts_raw_arrays(multiscale_arrays):
    slices = chunk_slices(multiscale_arrays[1])
    assert len(slices[0]) == 128 // 32


def test_chunk_priority_2d_center_first(multiscale_arrays):
    vdata = VirtualData(multiscale_arrays[0])
    keys = chunk_slices(vdata)
    queue = chunk_priority_2D(keys, (0, 0), (256, 256))
    assert len(queue) == 64
    first_center = np.array([(sl.start + sl.stop) / 2 for sl in queue[0]])
    last_center = np.array([(sl.start + sl.stop) / 2 for sl in queue[-1]])
    view_center = np.array([128, 128])
    assert np.linalg.norm(first_center - view_center) <= np.linalg.norm(
        last_center - view_center,
    )


def test_chunk_priority_2d_empty():
    assert chunk_priority_2D([[], []], (0, 0), (0, 0)) == []


def test_packed_batch_splits_large_or_sparse_unions():
    mib = 1024**2
    key0 = (slice(0, 16), slice(0, 512), slice(0, 512))
    adjacent = (slice(16, 32), slice(0, 512), slice(0, 512))
    far = (slice(96, 109), slice(4096, 4608), slice(4096, 4608))

    assert not _progressive_loading._batch_would_overpack(
        [key0],
        adjacent,
        itemsize=2,
        max_bytes=256 * mib,
        max_amplification=2.0,
    )
    assert _progressive_loading._batch_would_overpack(
        [key0],
        far,
        itemsize=2,
        max_bytes=256 * mib,
        max_amplification=2.0,
    )
    assert _progressive_loading._batch_would_overpack(
        [key0],
        adjacent,
        itemsize=2,
        max_bytes=8 * mib,
        max_amplification=2.0,
    )


def test_batch_upload_nbytes_handles_packed_texture_region():
    vdata = type('VirtualDataStub', (), {'dtype': np.dtype('uint16')})()
    keys = [(slice(0, 2), slice(0, 3), slice(0, 4))]
    block = np.empty((2, 3, 4), dtype=np.uint16)

    assert _progressive_loading._batch_upload_nbytes(
        vdata,
        (keys, ([0, 0, 0], [2, 3, 4], block)),
    ) == block.nbytes
    assert (
        _progressive_loading._batch_upload_nbytes(vdata, keys)
        == block.nbytes
    )


def test_oriented_camera_half_extent_covers_rotated_screen_plane():
    aligned = _progressive_loading._oriented_camera_half_extent(
        (1, 0, 0),
        (0, 1, 0),
        1.0,
        (1, 1, 1),
    )
    np.testing.assert_allclose(aligned, (0.3, 1.0, 1.0))

    diagonal = 1 / np.sqrt(2)
    rotated = _progressive_loading._oriented_camera_half_extent(
        (diagonal, diagonal, 0),
        (0, 0, 1),
        1.0,
        (1, 1, 1),
    )
    np.testing.assert_allclose(
        rotated,
        ((1.0 + 0.3) * diagonal, (1.0 + 0.3) * diagonal, 1.0),
    )


def test_oriented_camera_half_extent_uses_viewport_aspect_ratio():
    extent = _progressive_loading._oriented_camera_half_extent(
        (1, 0, 0),
        (0, 1, 0),
        (2.0, 5.0),
        (1, 1, 1),
    )
    # view=z/y/x ordering here: depth uses the larger screen half-extent,
    # up uses height, and right uses width.
    np.testing.assert_allclose(extent, (1.5, 2.0, 5.0))


def test_canvas_pixel_metrics_reports_physical_device_ratio():
    class CanvasModel:
        size = (1080, 1920)

    class SceneCanvas:
        # Vispy order is width, height.
        physical_size = (3840, 2160)

    class QtCanvas:
        _scene_canvas = SceneCanvas()

    class QtViewer:
        canvas = QtCanvas()

    class Window:
        _qt_viewer = QtViewer()

    class Viewer:
        canvas = CanvasModel()
        window = Window()

    logical, physical, ratio = _progressive_loading._canvas_pixel_metrics(
        Viewer()
    )
    np.testing.assert_array_equal(logical, (1080, 1920))
    np.testing.assert_array_equal(physical, (2160, 3840))
    assert ratio == 2.0


def test_chunk_priority_3d_orders_by_depth():
    arr = da.zeros((64, 64, 64), chunks=(16, 16, 16), dtype=np.uint8)
    vdata = VirtualData(arr)
    keys = chunk_slices(vdata)
    queue = chunk_priority_3D(
        keys,
        (0, 0, 0),
        (64, 64, 64),
        camera_center=(32, 32, 32),
        view_direction=(1, 0, 0),
    )
    assert len(queue) == 64
    # strictly front-to-back: the chunk closest to the viewer loads first,
    # and depth along the view direction never decreases
    assert queue[0][0].start == 0
    depths = [key[0].start for key in queue]
    assert depths == sorted(depths)


# ---------- viewer integration ----------


def _wait_for_idle_loader(qtbot, loader, timeout=30000):
    """Wait until the loader has no in-flight fetch workers."""

    def idle():
        return (
            loader._worker is None
            and loader._resident_worker is None
            and getattr(loader, '_repair_worker', None) is None
        )

    qtbot.waitUntil(idle, timeout=timeout)


def test_add_progressive_loading_image(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)

    # a single multiscale layer; the layer list is not polluted
    assert len(viewer.layers) == 1
    assert layer.multiscale
    assert len(layer.data) == len(multiscale_arrays)

    loader = layer.metadata['progressive_loader']
    assert isinstance(loader, ProgressiveLoader)
    _wait_for_idle_loader(qtbot, loader)

    # the coarsest level is fully resident with real data
    coarsest = loader._data[len(loader._data) - 1]
    np.testing.assert_array_equal(
        coarsest.hyperslice,
        np.asarray(multiscale_arrays[-1]),
    )
    loader.close()


def test_progressive_loading_data_matches_source(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    level = layer.data_level
    vdata = loader._data[level]
    interval = vdata.interval
    assert interval is not None
    key = tuple(slice(mn, mx) for mn, mx in zip(*interval, strict=True))
    np.testing.assert_array_equal(
        np.asarray(vdata[key]),
        np.asarray(multiscale_arrays[level][key]),
    )
    loader.close()


def test_locked_data_level_is_loaded(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0
    _wait_for_idle_loader(qtbot, loader)

    vdata = loader._data[0]
    assert vdata.interval is not None
    assert len(vdata.loaded_chunks) > 0
    np.testing.assert_array_equal(
        np.asarray(vdata[0:256, 0:256]),
        np.asarray(multiscale_arrays[0]),
    )
    loader.close()


def test_removing_layer_closes_loader(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']

    viewer.layers.remove(layer)
    assert loader._closed
    assert loader._worker is None
    # cancellation is cooperative: give in-flight fetch threads a moment
    # to drain before teardown checks for live thread pools
    qtbot.wait(300)


def test_fetch_pass_is_cancelled_on_view_change(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    generation = loader._generation
    layer.locked_data_level = 0
    layer.locked_data_level = 1
    # each view change bumps the generation (after the debounced check
    # runs) so stale chunks from cancelled passes are dropped
    qtbot.waitUntil(lambda: loader._generation > generation, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_contrast_limits_estimated(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    low, high = layer.contrast_limits
    assert low < high
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_interval_clamped_to_memory_budget(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    from napari.experimental._virtual_data import MultiScaleVirtualData

    viewer = make_napari_viewer()
    data = MultiScaleVirtualData(multiscale_arrays)
    layer = viewer.add_image(
        data._data,
        multiscale=True,
        contrast_limits=(0, 255),
    )
    loader = ProgressiveLoader(viewer, layer, data, interval_max_bytes=4096)
    layer.metadata['progressive_loader'] = loader
    min_coord, max_coord = loader._level_interval(0)
    extent = np.asarray(max_coord) - np.asarray(min_coord)
    assert np.prod(extent) <= 4096
    loader.close()


# ---------- 3D automatic level selection ----------


@pytest.fixture
def multiscale_3d_arrays():
    base = np.random.default_rng(0).integers(
        1,
        255,
        size=(64, 64, 64),
        dtype=np.uint8,
    )
    levels = [base, base[::2, ::2, ::2].copy(), base[::4, ::4, ::4].copy()]
    return [da.from_array(level, chunks=(16, 16, 16)) for level in levels]


def test_auto_level_3d_follows_zoom(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    # zoomed far out: coarsest level
    viewer.scene.camera.zoom = 0.01
    qtbot.waitUntil(lambda: layer.data_level == 2, timeout=10000)
    # the resolution selector still reads "Auto" to the user: the level
    # was driven without emitting locked_data_level events
    assert not loader._user_locked
    _wait_for_idle_loader(qtbot, loader)

    # zoomed in: finest level
    viewer.scene.camera.zoom = 50.0
    qtbot.waitUntil(lambda: layer.data_level == 0, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    assert len(loader._data[0].loaded_chunks) > 0
    loader.close()


def test_auto_level_switch_waits_and_keeps_only_latest_target(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A busy texture transaction must not queue intermediate levels."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    current = int(layer.data_level)
    first, latest = [
        level for level in range(len(multiscale_3d_arrays)) if level != current
    ]
    target = {'level': first}
    busy = {'value': True}
    monkeypatch.setattr(
        loader,
        '_camera_bbox_level0',
        lambda _displayed: np.array([[0, 0, 0], [64, 64, 64]]),
    )
    monkeypatch.setattr(
        loader,
        '_zoom_target_level_3d',
        lambda: target['level'],
    )
    monkeypatch.setattr(
        loader,
        '_level_switch_busy',
        lambda: busy['value'],
    )
    monkeypatch.setattr(loader, '_serialize_level_switches', lambda: True)

    assert not loader._apply_auto_level()
    assert int(layer.data_level) == current
    assert loader._pending_auto_level == first

    target['level'] = latest
    assert not loader._apply_auto_level()
    assert int(layer.data_level) == current
    assert loader._pending_auto_level == latest

    busy['value'] = False
    monkeypatch.setattr(loader, '_claim_level_switch', lambda: True)
    assert loader._apply_auto_level()
    assert int(layer.data_level) == latest
    assert loader._pending_auto_level is None
    loader.close()


def test_auto_level_adopts_startup_level_without_claiming_gate(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """An unchanged startup level cannot wait for a nonexistent upload."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._release_level_switch()
    current = int(layer.data_level)
    loader._auto_locked = None
    layer._locked_data_level = None
    monkeypatch.setattr(
        loader,
        '_camera_bbox_level0',
        lambda _displayed: np.array([[0, 0, 0], [64, 64, 64]]),
    )
    monkeypatch.setattr(loader, '_zoom_target_level_3d', lambda: current)
    monkeypatch.setattr(
        loader,
        '_claim_level_switch',
        lambda: pytest.fail('gate claimed for an unchanged startup level'),
    )

    assert loader._apply_auto_level()
    assert loader._auto_locked == current
    assert layer._locked_data_level == current
    assert not loader._level_switch_claimed
    loader.close()


def test_auto_level_switch_gate_is_shared_by_viewer(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """Two visible channels cannot stage large level rewrites together."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    first_layer = add_progressive_loading_image(
        multiscale_3d_arrays,
        viewer=viewer,
        name='first',
    )
    second_layer = add_progressive_loading_image(
        multiscale_3d_arrays,
        viewer=viewer,
        name='second',
    )
    first = first_layer.metadata['progressive_loader']
    second = second_layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, first)
    _wait_for_idle_loader(qtbot, second)
    first._release_level_switch()
    second._release_level_switch()

    class Limiter:
        def __init__(self):
            self.pauses = 0
            self.resumes = 0

        def pause(self):
            self.pauses += 1

        def resume(self):
            self.resumes += 1

        def cancel(self):
            pass

    first._limiter = Limiter()
    second._limiter = Limiter()

    assert first._claim_level_switch()
    assert first._limiter.pauses == 1
    assert second._limiter.pauses == 1
    assert not second._claim_level_switch()
    second._pending_auto_level = 0
    first._release_level_switch()
    assert first._level_switch_owner() is None
    assert second._level_retry_timer.isActive()
    assert first._limiter.resumes == 0
    assert second._limiter.resumes == 0
    second._level_retry_timer.stop()
    second._pending_auto_level = None
    assert second._claim_level_switch()
    second._release_level_switch()
    assert first._limiter.resumes == 1
    assert second._limiter.resumes == 1

    first.close()
    second.close()


def test_auto_level_gate_waits_for_target_texture_shape(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A temporary thin async slice cannot release the texture gate."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._release_level_switch()
    assert loader._claim_level_switch()
    loader._level_switch_staged = True
    monkeypatch.setattr(loader, '_level_switch_busy', lambda: False)
    ready = {'value': False}
    monkeypatch.setattr(
        loader,
        '_level_switch_shape_ready',
        lambda: ready['value'],
    )

    loader._maybe_release_level_switch()
    assert loader._level_switch_claimed

    ready['value'] = True
    loader._maybe_release_level_switch()
    assert not loader._level_switch_claimed
    loader.close()


def test_upload_backpressure_pauses_and_resumes_all_channels(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layers = [
        add_progressive_loading_image(
            multiscale_3d_arrays,
            viewer=viewer,
            name=name,
        )
        for name in ('first', 'second')
    ]
    loaders = [layer.metadata['progressive_loader'] for layer in layers]
    for loader in loaders:
        _wait_for_idle_loader(qtbot, loader)
        loader._release_level_switch()

    class Limiter:
        def __init__(self):
            self.pauses = 0
            self.resumes = 0

        def pause(self):
            self.pauses += 1

        def resume(self):
            self.resumes += 1

        def cancel(self):
            pass

    for loader in loaders:
        loader._limiter = Limiter()

    first, second = loaders
    first._engage_upload_backpressure()
    assert first._upload_backpressure_active()
    assert first._limiter.pauses == 1
    assert second._limiter.pauses == 1
    first._end_hold()
    assert first._limiter.resumes == 0
    monkeypatch.setattr(first, '_upload_backlog_bytes', lambda: 0)
    first._release_upload_backpressure()
    assert not first._upload_backpressure_active()
    assert first._limiter.resumes == 1
    assert second._limiter.resumes == 1

    first.close()
    second.close()


def test_upload_backpressure_replays_bounded_window_round_robin(
    monkeypatch,
):
    class Viewer:
        pass

    viewer = Viewer()
    viewer.layers = []
    loaders = []
    for _name in ('first', 'second'):
        # Exercise the real scheduler methods without constructing a full
        # OpenGL viewer; only the state those methods own is initialized.
        loader = object.__new__(ProgressiveLoader)
        loader._viewer = viewer
        loader._closed = False
        loader._generation = 3
        loader._hold_until = 0.0
        loader._pending_auto_level = None
        loader._upload_held_batches = []
        loader._resident_limiter = None
        loader._get_display_node = lambda: None
        viewer.layers.append(
            type(
                'LayerStub',
                (),
                {'metadata': {'progressive_loader': loader}},
            )()
        )
        loaders.append(loader)

    class Limiter:
        def __init__(self):
            self.pauses = 0
            self.resumes = 0

        def pause(self):
            self.pauses += 1

        def resume(self):
            self.resumes += 1

        def cancel(self):
            pass

    callbacks = []

    class QueuedTimer:
        @staticmethod
        def singleShot(_delay, callback):
            callbacks.append(callback)

    monkeypatch.setattr(_progressive_loading, 'QTimer', QueuedTimer)
    monkeypatch.setattr(
        _progressive_loading,
        'DEFAULT_UPLOAD_REPLAY_WINDOW_BYTES',
        2,
    )
    monkeypatch.setattr(
        _progressive_loading,
        '_batch_upload_nbytes',
        lambda _vdata, _batch: 1,
    )
    backlog = {'bytes': 0}
    order = []

    def handler(name):
        def on_chunks(
            _generation,
            _vdata,
            batch,
            *,
            _from_upload_replay=False,
        ):
            assert _from_upload_replay
            order.append((name, batch))
            # Simulate the admitted batch reaching the GLIR queue. No next
            # replay may be scheduled until the test reports a drain.
            backlog['bytes'] = 1

        return on_chunks

    first, second = loaders
    for name, loader in zip(('first', 'second'), loaders, strict=True):
        loader._limiter = Limiter()
        monkeypatch.setattr(
            loader,
            '_upload_backlog_bytes',
            lambda state=backlog: state['bytes'],
        )
        monkeypatch.setattr(loader, '_on_chunks', handler(name))

    marker = object()
    first._upload_held_batches = [
        (first._generation - 1, marker, ['stale']),
        (first._generation, marker, ['first-1']),
        (first._generation, marker, ['first-2']),
    ]
    second._upload_held_batches = [
        (second._generation, marker, ['second-1']),
        (second._generation, marker, ['second-2']),
    ]

    first._engage_upload_backpressure()
    first._release_upload_backpressure()
    assert len(callbacks) == 1
    assert first._limiter.resumes == 0
    assert second._limiter.resumes == 0

    for expected in (
        [('first', ['first-1']), ('second', ['second-1'])],
        [('first', ['first-2']), ('second', ['second-2'])],
    ):
        callback = callbacks.pop(0)
        callback()
        assert order[-2:] == expected
        assert not callbacks
        assert first._upload_backpressure_active()
        backlog['bytes'] = 0
        first._release_upload_backpressure()

    assert not callbacks
    assert not first._upload_backpressure_active()
    assert [name for name, _batch in order] == [
        'first',
        'second',
        'first',
        'second',
    ]
    assert first._limiter.pauses == 1
    assert second._limiter.pauses == 1
    assert first._limiter.resumes == 1
    assert second._limiter.resumes == 1

    from napari.experimental import _glir_metering

    for loader in loaders:
        _glir_metering.remove_drain_callback(loader._on_uploads_drained)


def test_cancelled_uploads_resume_without_another_camera_event(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """The last drain can precede cancellation and release of the gate."""
    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._release_level_switch()
    monkeypatch.setattr(loader, '_upload_backlog_bytes', lambda: 0)
    assert loader._claim_level_switch()
    loader._upload_held_batches = [(loader._generation, object(), [])]
    loader._engage_upload_backpressure()
    loader._on_uploads_drained()
    assert loader._upload_backpressure_active()

    loader._cancel_active()
    limiter = loader._make_limiter()
    loader._limiter = limiter
    assert not limiter._go.is_set()
    qtbot.wait(10)
    assert loader._upload_backpressure_active()  # gate still closed
    assert not limiter._go.is_set()

    loader._release_level_switch()
    qtbot.waitUntil(lambda: limiter._go.is_set(), timeout=1000)
    assert not loader._upload_backpressure_active()
    assert not loader._upload_held_batches
    loader.close()


def test_cancellation_reconcile_keeps_real_uploads_paused(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
    monkeypatch,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    backlog = {'bytes': 1}
    monkeypatch.setattr(
        loader, '_upload_backlog_bytes', lambda: backlog['bytes']
    )
    loader._engage_upload_backpressure()
    loader._cancel_active()
    limiter = loader._make_limiter()
    loader._limiter = limiter
    qtbot.wait(10)
    assert loader._upload_backpressure_active()
    assert not limiter._go.is_set()
    backlog['bytes'] = 0
    loader._on_uploads_drained()
    assert limiter._go.is_set()
    loader.close()


def test_progressive_target_replays_cpu_resident_chunks(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """Cancelling GPU uploads does not make cached CPU chunks dispensable."""
    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    level = int(layer.data_level)
    lo, hi = loader._level_interval(level)
    assert loader._stage_queue(level) == []
    cached_keys = loader._stage_queue(level, include_loaded=True)
    assert cached_keys

    class EmptyTarget:
        progressive_active = True
        progressive_seeded_full = False
        _back = object()
        _suppress_full = False

    original_dbuf = loader._dbuf
    target = EmptyTarget()
    loader._dbuf = target
    loader._double_buffer = False
    started = []
    monkeypatch.setattr(loader, '_degrade_render_quality', lambda: None)
    monkeypatch.setattr(
        loader, '_start_stage', lambda *args: started.append(args)
    )
    loader._start_fetch(level, lo, hi)
    assert started
    assert loader._stages == [(level, cached_keys)]
    assert loader._chunks_total == len(cached_keys)
    assert loader._chunks_done == 0
    assert loader._active_progressive_texture == (target, id(target._back))
    loader._dbuf = original_dbuf
    loader.close()


def test_fetch_chunks_replays_cached_data_without_source_reads():
    class Source:
        dtype = np.dtype('uint8')

        def __getitem__(self, key):
            reads.append(key)
            return np.ones(4, dtype=self.dtype)

    reads = []
    applied = []
    keys = [(slice(0, 4),), (slice(4, 8),)]
    batches = list(
        _progressive_loading._fetch_chunks.__wrapped__(
            Source(),
            keys,
            is_loaded=lambda key: key == keys[0],
            apply=lambda key, _chunk: applied.append(key),
            pack=lambda batch: (list(batch), 'packed from RAM'),
        )
    )
    assert reads == [keys[1]]
    assert applied == [keys[1]]
    assert [key for batch, _block in batches for key in batch] == keys


def test_cached_progressive_target_finishes_without_source_reads(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A new empty texture is fully populated from previously cached chunks."""
    _viewer, layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()
    level = int(layer.data_level)
    expected_step = (
        loader._saved_step[1]
        if loader._saved_step is not None
        else float(node.relative_step_size)
    )
    vdata = loader._data[level]
    lo, hi = loader._level_interval(level)
    descriptor = loader._texture_descriptor_3d(
        level, layer.corner_pixels, layer._slice_input.displayed
    )
    assert descriptor is not None
    assert loader._stage_queue(level) == []

    class NoSourceReads:
        def __getattr__(self, name):
            return getattr(source, name)

        def __getitem__(self, _key):
            pytest.fail('CPU-resident chunk fetched from the source again')

    source = vdata.array
    monkeypatch.setattr(vdata, 'array', NoSourceReads())
    monkeypatch.setattr(loader, '_upload_backlog_bytes', lambda: 0)
    monkeypatch.setattr(dbuf, '_uploads_settled_for', lambda _ids: True)
    assert dbuf.prepare_progressive_reshape(descriptor, descriptor)
    assert dbuf.start_progressive_reshape(dbuf.shape, vdata.dtype)
    dbuf.capture_transform()
    assert dbuf.activate_progressive_reshape()
    assert dbuf.progressive_residency_fraction == 0
    # A same-ROI async texture replacement must invalidate the old pass,
    # even though its view key and all CPU chunks are unchanged.
    loader._active = (level, tuple(lo), tuple(hi))
    loader._check()
    qtbot.waitUntil(
        lambda: loader._worker is None and not dbuf.progressive_active,
        timeout=5000,
    )
    assert loader._chunks_done == loader._chunks_total > 0
    assert node._progressive_texture_state is None
    assert loader._saved_step is None
    assert float(node.relative_step_size) == pytest.approx(expected_step)
    loader.close()


def test_resize_settle_only_requests_repaint_for_unchanged_tile(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._needs_final_reconcile = False
    loader._level_switch_quiet_until = 0
    loader._resize_pending = True
    layer._defer_locked_tile_updates_3d = True
    calls = []
    monkeypatch.setattr(loader, '_apply_auto_level', lambda: True)
    monkeypatch.setattr(loader, '_update_node', lambda: calls.append('repaint'))
    monkeypatch.setattr(
        loader, '_refresh', lambda **kwargs: calls.append('refresh')
    )
    monkeypatch.setattr(
        layer, 'refresh', lambda **kwargs: calls.append('layer refresh')
    )
    loader._check()
    assert calls == ['repaint']
    assert not loader._resize_pending
    assert not layer._defer_locked_tile_updates_3d
    loader.close()


def test_auto_level_waits_for_quiet_window(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """Continuous zoom input must not commit an intermediate level."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    calls = []
    monkeypatch.setattr(loader, '_serialize_level_switches', lambda: True)
    monkeypatch.setattr(
        loader,
        '_apply_auto_level',
        lambda: calls.append(True) or True,
    )

    loader._level_switch_quiet_until = time.monotonic() + 1.0
    loader._check()
    assert calls == []
    assert loader._level_retry_timer.isActive()

    loader._level_retry_timer.stop()
    loader._level_switch_quiet_until = 0.0
    loader._check()
    assert calls == [True]
    loader.close()


def test_auto_level_resolves_before_replaying_held_batches(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A superseded generation is cancelled before its held GPU patches."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    calls = []
    monkeypatch.setattr(
        loader,
        '_apply_auto_level',
        lambda: calls.append('auto') or False,
    )
    monkeypatch.setattr(loader, '_end_hold', lambda: calls.append('end'))

    loader._level_switch_quiet_until = 0.0
    loader._check()

    assert calls == ['auto', 'end']
    loader.close()


def test_auto_level_switch_defers_backdrop_gather(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """The Qt-thread level commit only prepares a cheap empty interval."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    target = next(
        level
        for level in range(len(multiscale_3d_arrays))
        if level != int(layer.data_level)
    )
    calls = []
    monkeypatch.setattr(
        loader,
        '_camera_bbox_level0',
        lambda _displayed: np.array([[0, 0, 0], [64, 64, 64]]),
    )
    monkeypatch.setattr(loader, '_zoom_target_level_3d', lambda: target)
    monkeypatch.setattr(loader, '_serialize_level_switches', lambda: False)
    monkeypatch.setattr(
        loader._data,
        'set_interval',
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(layer, 'refresh', lambda **_kwargs: None)

    assert loader._apply_auto_level()
    assert len(calls) == 1
    assert calls[0][0][0] == target
    assert calls[0][1] == {}
    loader.close()


def test_anisotropic_tile_extent_preserves_small_axis():
    from napari.experimental._progressive_loading import (
        _anisotropic_tile_extent,
    )

    extent = _anisotropic_tile_extent(
        np.array([109, 25830, 22318]),
        8 * 1024**3,
        4,
        16384,
    )

    assert extent[0] == 109
    assert 4400 <= extent[1] <= 4450
    assert extent[1] == extent[2]
    assert int(np.prod(extent, dtype=np.int64)) * 4 <= 8 * 1024**3


def test_viewport_tile_extent_uses_wide_texture_capacity():
    from napari.layers._scalar_field.scalar_field import (
        _viewport_tile_extent_3d,
    )

    extent = _viewport_tile_extent_3d(
        np.array([8, 256, 256]),
        np.array([8, 32, 100]),
        1.25,
        8 * 64 * 64,
        1,
        16384,
    )

    # The old balanced 8x64x64 tile did not cover the 100-pixel-wide
    # viewport even though a viewport-shaped allocation fits exactly.
    assert np.all(extent >= [8, 32, 100])
    assert int(np.prod(extent, dtype=np.int64)) <= 8 * 64 * 64


def test_auto_level_accepts_wide_viewport_that_fits_texture_budget(
    qtbot,
    make_napari_viewer,
    monkeypatch,
):
    base = da.zeros((8, 256, 256), chunks=(4, 16, 16), dtype=np.uint8)
    levels = [base, base[:, ::2, ::2]]
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(
        levels,
        viewer=viewer,
        tile_max_bytes_3d=8 * 64 * 64,
        interval_max_bytes=8 * 64 * 64,
        max_pixel_size_3d=0.01,
    )
    loader = layer.metadata['progressive_loader']
    bbox = np.array([[0, 0, 0], [8, 32, 100]])
    monkeypatch.setattr(loader, '_camera_bbox_level0', lambda _axes: bbox)

    assert loader._zoom_target_level_3d() == 0
    assert loader._last_lod_diagnostic['selected_target'] == 0
    corners = layer._corners_for_locked_level(0, [0, 1, 2], bbox)
    extent = corners[1] - corners[0] + 1
    assert np.all(extent >= [8, 32, 100])
    loader.close()


def test_canvas_resize_defers_locked_tile_updates(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(
        multiscale_3d_arrays,
        viewer=viewer,
    )
    loader = layer.metadata['progressive_loader']

    loader._on_canvas_resize()
    assert loader._resize_pending
    assert layer._defer_locked_tile_updates_3d
    assert loader._holding

    loader._debounce_timer.stop()
    loader._level_switch_quiet_until = 0.0
    loader._check()
    assert not loader._resize_pending
    assert not layer._defer_locked_tile_updates_3d
    loader.close()


def test_camera_quiet_window_does_not_expand_old_lod(
    qtbot, make_napari_viewer, multiscale_3d_arrays, monkeypatch
):
    """Zoom-out must select its new LOD before an old-level full reslice."""
    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._auto_locked = layer._locked_data_level = layer._data_level = 0
    loader._double_buffer = False
    loader._needs_final_reconcile = False
    bbox = np.array([[0, 0, 0], [64, 64, 64]])
    monkeypatch.setattr(loader, '_camera_bbox_level0', lambda _axes: bbox)
    monkeypatch.setattr(loader, '_zoom_target_level_3d', lambda: 2)
    monkeypatch.setattr(loader, '_serialize_level_switches', lambda: True)
    monkeypatch.setattr(loader, '_level_switch_busy', lambda: False)
    monkeypatch.setattr(loader, '_claim_level_switch', lambda: True)
    monkeypatch.setattr(loader, '_ensure_resident', lambda: None)
    monkeypatch.setattr(loader, '_start_fetch', lambda *_args: None)
    monkeypatch.setattr(loader, '_update_node', lambda: None)
    refreshes = []
    monkeypatch.setattr(
        layer, 'refresh', lambda **_kwargs: refreshes.append(layer.data_level)
    )

    loader._on_interaction()
    loader._debounce_timer.stop()
    # This is the draw that previously expanded L2 to 109x4448x4448
    # (4.313 GB) before its pending L3 switch. No large allocation is
    # necessary to test the same scalar-field reslice gate.
    old_corners = layer.corner_pixels.copy()
    layer._update_level_and_corners(bbox, (64, 64, 64), (0, 1, 2))
    np.testing.assert_array_equal(layer.corner_pixels, old_corners)
    assert refreshes == []
    assert layer._defer_locked_tile_updates_3d
    loader._check()
    assert refreshes == []

    loader._level_retry_timer.stop()
    loader._level_switch_quiet_until = 0
    loader._check()
    assert refreshes == [2]
    assert layer.data_level == 2
    assert not loader._camera_retile_pending
    assert not layer._defer_locked_tile_updates_3d
    loader.close()


@pytest.mark.parametrize('gesture', ['pan', 'rotate'])
def test_same_level_camera_retiles_after_quiet(
    qtbot, make_napari_viewer, multiscale_3d_arrays, monkeypatch, gesture
):
    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._needs_final_reconcile = False
    old_corners = layer.corner_pixels.copy()
    moved = old_corners + 2
    bbox = np.array([[0, 0, 0], [64, 64, 64]])
    monkeypatch.setattr(loader, '_apply_auto_level', lambda: True)
    monkeypatch.setattr(loader, '_ensure_resident', lambda: None)
    monkeypatch.setattr(loader, '_start_fetch', lambda *_args: None)
    monkeypatch.setattr(layer, '_corners_for_locked_level', lambda *_args: moved)
    monkeypatch.setattr(layer, '_locked_tile_moved', lambda *_args: True)
    refreshed = []
    monkeypatch.setattr(layer, 'refresh', lambda **_kwargs: refreshed.append(True))

    def draw():
        layer._update_level_and_corners(bbox, (64, 64, 64), (0, 1, 2))

    monkeypatch.setattr(loader, '_update_node', draw)
    if gesture == 'pan':
        viewer.scene.camera.center = (1, 2, 3)
    else:
        viewer.scene.camera.angles = (10, 20, 30)
    loader._on_interaction()
    loader._debounce_timer.stop()
    draw()
    assert refreshed == []
    np.testing.assert_array_equal(layer.corner_pixels, old_corners)
    loader._level_switch_quiet_until = 0
    loader._check()
    assert refreshed == [True]
    np.testing.assert_array_equal(layer.corner_pixels, moved)
    assert not layer._defer_locked_tile_updates_3d
    loader.close()


def test_busy_lod_gate_keeps_camera_and_resize_holds(
    qtbot, make_napari_viewer, multiscale_3d_arrays, monkeypatch
):
    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._needs_final_reconcile = False
    loader._on_canvas_resize()
    loader._debounce_timer.stop()
    loader._level_switch_quiet_until = 0
    monkeypatch.setattr(loader, '_apply_auto_level', lambda: False)
    loader._check()
    assert loader._resize_pending and loader._camera_retile_pending
    assert layer._defer_locked_tile_updates_3d
    monkeypatch.setattr(loader, '_apply_auto_level', lambda: True)
    loader._check()
    assert not loader._resize_pending and not loader._camera_retile_pending
    assert not layer._defer_locked_tile_updates_3d
    loader.close()


@pytest.mark.parametrize('release', ['hidden', 'user_lock', '2d', 'close'])
def test_camera_retile_hold_released_on_ownership_change(
    qtbot, make_napari_viewer, multiscale_3d_arrays, release
):
    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._on_interaction()
    assert layer._defer_locked_tile_updates_3d
    if release == 'hidden':
        layer.visible = False
    elif release == 'user_lock':
        layer.locked_data_level = (layer.data_level + 1) % 3
    elif release == '2d':
        viewer.dims.ndisplay = 2
        loader._check()
    else:
        loader.close()
    assert not layer._defer_locked_tile_updates_3d
    assert not loader._camera_retile_pending
    loader.close()


def test_auto_level_uses_anisotropic_tile_capacity(
    qtbot,
    make_napari_viewer,
    monkeypatch,
):
    """A shallow volume must not use the old isotropic cube threshold."""
    base = da.zeros((8, 128, 128), chunks=(4, 16, 16), dtype=np.uint8)
    levels = [base, base[:, ::2, ::2], base[:, ::4, ::4]]
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(
        levels,
        viewer=viewer,
        tile_max_bytes_3d=8 * 64 * 64,
        interval_max_bytes=8 * 64 * 64,
        max_pixel_size_3d=0.01,
    )
    loader = layer.metadata['progressive_loader']
    monkeypatch.setattr(
        loader,
        '_camera_bbox_level0',
        lambda _displayed: np.array([[0, 0, 0], [8, 60, 60]]),
    )

    # The old cube-root cap was 32 and rejected level 0.  Water-filling
    # retains all 8 Z planes and permits a 64x64 XY tile, so level 0 fits.
    assert loader._tile_extent_3d == 32
    np.testing.assert_array_equal(
        loader._level_tile_extent_3d(0, [0, 1, 2]),
        [8, 64, 64],
    )
    assert loader._zoom_target_level_3d() == 0
    loader.close()


def test_diagnostic_snapshot_reports_auto_level_state(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    snapshot = loader.diagnostic_snapshot()

    assert snapshot['closed'] is False
    assert snapshot['layer'] == layer.name
    assert snapshot['ndisplay'] == 3
    assert snapshot['data_level'] == layer.data_level
    assert snapshot['computed_target_level_3d'] in range(
        len(multiscale_3d_arrays),
    )
    assert len(snapshot['scale_factors']) == len(multiscale_3d_arrays)
    assert snapshot['level_interval']
    assert snapshot['texture_shape'] is None or snapshot['texture_shape']

    loader.close()
    assert loader.diagnostic_snapshot() == {'closed': True}


def test_auto_level_3d_respects_user_pin(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 2
    assert loader._user_locked
    viewer.scene.camera.zoom = 50.0
    loader._check()
    # auto mode must not override the user's pin
    assert layer.data_level == 2
    _wait_for_idle_loader(qtbot, loader)

    # back to Auto: zoom-driven selection resumes
    layer.locked_data_level = None
    assert not loader._user_locked
    qtbot.waitUntil(lambda: layer.data_level == 0, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_auto_level_3d_released_in_2d(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    viewer.scene.camera.zoom = 50.0
    qtbot.waitUntil(lambda: loader._auto_locked is not None, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)

    viewer.dims.ndisplay = 2
    qtbot.waitUntil(lambda: loader._auto_locked is None, timeout=10000)
    # napari's own 2D level selection is back in control
    assert layer._locked_data_level is None
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_auto_level_3d_can_be_disabled(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(
        multiscale_3d_arrays,
        viewer=viewer,
        auto_level_3d=False,
    )
    loader = layer.metadata['progressive_loader']
    viewer.scene.camera.zoom = 50.0
    loader._check()
    # napari's 3D behavior: coarsest level
    assert layer.data_level == len(multiscale_3d_arrays) - 1
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_zoom_target_level_respects_memory_budget(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    from napari.experimental._virtual_data import MultiScaleVirtualData

    data = MultiScaleVirtualData(multiscale_3d_arrays)
    layer = viewer.add_image(
        data._data,
        multiscale=True,
        contrast_limits=(0, 255),
    )
    loader = ProgressiveLoader(viewer, layer, data, interval_max_bytes=20**3)
    layer.metadata['progressive_loader'] = loader
    # zoomed OUT, the viewport covers the whole volume: level 0 (64^3,
    # tiled to 32^3 minimum) and level 1 (32^3) exceed the byte budget;
    # level 2 (16^3) fits. (Zoomed in, the viewport bound can make finer
    # levels affordable - see test_zoom_target_respects_chunk_budget.)
    viewer.scene.camera.zoom = 0.1
    assert loader._zoom_target_level_3d() == 2
    loader.close()


def test_chunk_priority_3d_degenerate_camera():
    """NaN/zero camera state must not produce NaN priorities or warnings.

    Regression test: before the 3D camera is fully initialized (e.g. the
    window has not been shown yet), view_direction can be zero and
    center/zoom non-finite, which corrupted the chunk sort order.
    """
    import warnings

    arr = da.zeros((64, 64, 64), chunks=(16, 16, 16), dtype=np.uint8)
    vdata = VirtualData(arr)
    keys = chunk_slices(vdata)
    degenerate_cameras = [
        {'camera_center': (0, 0, 0), 'view_direction': (0, 0, 0)},
        {
            'camera_center': (np.nan, np.nan, np.nan),
            'view_direction': (1, 0, 0),
        },
        {
            'camera_center': (np.inf, 0, 0),
            'view_direction': (1, 0, 0),
        },
        # huge-but-finite center: overflows the priority arithmetic
        {
            'camera_center': (1e308, -1e308, 1e308),
            'view_direction': (1, 0, 0),
        },
    ]
    for camera in degenerate_cameras:
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            queue = chunk_priority_3D(keys, (0, 0, 0), (64, 64, 64), **camera)
        assert len(queue) == 64
        # fallback ordering: the most central chunks come first
        first_center = np.array([(sl.start + sl.stop) / 2 for sl in queue[0]])
        assert np.all(np.abs(first_center - 32) <= 16)


def test_zoom_target_level_3d_uninitialized_camera(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """A NaN/zero zoom (camera not yet initialized) selects the coarsest
    level instead of falling through to the finest.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    coarsest = len(multiscale_3d_arrays) - 1

    # shim the camera: assigning NaN/zero zoom to a real camera breaks
    # napari's own transforms, but a real camera can hold such values
    # transiently before the window is first shown
    from types import SimpleNamespace

    real_viewer = loader._viewer
    for bad_zoom in (float('nan'), float('inf'), 0.0):
        loader._viewer = SimpleNamespace(
            scene=SimpleNamespace(camera=SimpleNamespace(zoom=bad_zoom)),
            dims=real_viewer.dims,
        )
        assert loader._zoom_target_level_3d() == coarsest
    loader._viewer = real_viewer

    # camera in a valid state: zoom-driven selection resumes
    viewer.scene.camera.zoom = 50.0
    qtbot.waitUntil(lambda: layer.data_level == 0, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_auto_level_3d_survives_selector_echo(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """The resolution-selector widget may echo the auto-driven level back
    through the public setter; this must not suspend auto mode.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    viewer.scene.camera.zoom = 0.01
    qtbot.waitUntil(lambda: loader._auto_locked is not None, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)

    # simulate the widget writing the current (auto) value back
    layer.locked_data_level = loader._auto_locked
    assert not loader._user_locked

    # auto mode still follows the zoom afterwards
    viewer.scene.camera.zoom = 50.0
    qtbot.waitUntil(lambda: layer.data_level == 0, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


# ---------- never-empty canvas (backdrop across level switches) ----------


def test_backdrop_prefers_nearest_loaded_level(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """A level switch should source its backdrop from the level that was
    just displayed, not always the coarsest level.
    """
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    # fully load level 1 (wait for chunks: the fetch pass itself only
    # starts after the debounced check fires)
    layer.locked_data_level = 1
    qtbot.waitUntil(
        lambda: len(loader._data[1].loaded_chunks) > 0,
        timeout=10000,
    )
    _wait_for_idle_loader(qtbot, loader)

    min_coord = np.zeros(2, dtype=np.int64)
    max_coord = np.asarray(loader._data[0].shape, dtype=np.int64)
    assert loader._backdrop_level(0, min_coord, max_coord) == 1
    loader.close()


def test_level_switch_keeps_canvas_filled(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """Right after switching to a not-yet-fetched level, the level's data
    must already contain (upsampled) content from a previously displayed
    level — the canvas is never empty while chunks stream in.
    """
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0
    # as soon as the interval exists (set by the fast backdrop path or the
    # fetch pass), it must be filled with backdrop content — without
    # waiting for the fetch to complete
    qtbot.waitUntil(
        lambda: loader._data[0].interval is not None,
        timeout=10000,
    )
    hyperslice = loader._data[0].hyperslice
    # source data has no zeros, so any zeros would be unfilled regions
    assert (hyperslice == 0).mean() < 0.05
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


# ---------- 3D sub-volume tiles ----------


def test_corners_for_locked_level_subvolume(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """With _max_tile_extent_3d set, a locked 3D level larger than the
    extent renders a centered sub-volume tile instead of the full level.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = viewer.add_image(
        list(multiscale_3d_arrays),
        multiscale=True,
        contrast_limits=(0, 255),
    )
    displayed = layer._slice_input.displayed

    # default: full extent
    corners = layer._corners_for_locked_level(0, displayed)
    assert (corners[1] - corners[0] + 1).max() == 64

    layer._max_tile_extent_3d = 32
    bbox = np.array([[40, 40, 40], [40, 40, 40]])
    corners = layer._corners_for_locked_level(0, displayed, bbox)
    extent = corners[1] - corners[0] + 1
    np.testing.assert_array_equal(extent[list(displayed)], 32)
    center = corners.mean(axis=0)[list(displayed)]
    np.testing.assert_allclose(center, 39.5, atol=1)

    # Rotation changes fetch priority, not the tile's viewport-centered
    # coverage. The former near-face bias moved this tile by 35% of its
    # extent and excluded the opposite side of the screen.
    rotated = layer._corners_for_locked_level(
        0,
        displayed,
        bbox,
        view_direction=np.array([0.0, 1.0, 0.0]),
    )
    np.testing.assert_array_equal(rotated, corners)

    # small level: unaffected
    corners = layer._corners_for_locked_level(2, displayed, bbox)
    assert (corners[1] - corners[0] + 1)[list(displayed)].max() == 16


def test_unlocked_3d_view_tiled_when_capped(
    qtbot,
    make_napari_viewer,
):
    """Vanilla (unlocked) 3D rendering also respects the tile caps.

    A huge coarsest level rendered at full extent produces a texture
    the GL driver refuses to load, which draws as the zero texture — a
    black canvas. With the caps set (progressive loading), the unlocked
    3D path must tile like the locked one; without them (vanilla
    napari) it keeps the full extent.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    base = np.zeros((512, 512, 512), dtype=np.uint8)
    levels = [base, base[::2, ::2, ::2]]
    layer = viewer.add_image(levels, multiscale=True)
    displayed = list(layer._slice_input.displayed)
    bbox = np.array([[0.0, 0.0, 0.0], [511.0, 511.0, 511.0]])

    # vanilla: no caps -> full coarsest extent (unchanged behavior)
    layer._update_level_and_corners(bbox, (1, 1), displayed)
    extent = (
        layer.corner_pixels[1, displayed]
        - layer.corner_pixels[0, displayed]
        + 1
    )
    assert extent.max() == 256

    # capped (as progressive loading configures): a bounded tile
    layer._max_tile_extent_3d = 64
    layer._tile_max_bytes_3d = 64**3
    layer._interval_max_bytes_3d = 64**3
    layer._update_level_and_corners(bbox, (1, 1), displayed)
    extent = (
        layer.corner_pixels[1, displayed]
        - layer.corner_pixels[0, displayed]
        + 1
    )
    assert np.all(extent <= 64)


def test_corners_full_level_respects_gl_texture_limit(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """The "level fits the memory budget, render it whole" shortcut must
    not return corners whose axes exceed the driver's 3D texture limit —
    the allocation fails and the canvas renders black."""
    monkeypatch.setattr(
        'napari._vispy.utils.gl.get_max_texture_sizes',
        lambda: (16384, 32),
    )
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = viewer.add_image(
        list(multiscale_3d_arrays),
        multiscale=True,
        contrast_limits=(0, 255),
    )
    layer._max_tile_extent_3d = 32
    layer._tile_max_bytes_3d = 32**3
    # generous memory budget: without the axis check, level 0 (64^3)
    # would be returned whole despite exceeding the 32-texel GL limit
    layer._interval_max_bytes_3d = 10**9
    displayed = layer._slice_input.displayed
    corners = layer._corners_for_locked_level(0, displayed)
    extent = (corners[1] - corners[0] + 1)[list(displayed)]
    assert np.all(extent <= 32)


def test_locked_tile_hysteresis(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = viewer.add_image(
        list(multiscale_3d_arrays),
        multiscale=True,
        contrast_limits=(0, 255),
    )
    layer._max_tile_extent_3d = 32
    displayed = layer._slice_input.displayed
    bbox = np.array([[32, 32, 32], [32, 32, 32]])
    corners = layer._corners_for_locked_level(0, displayed, bbox)
    layer.corner_pixels = corners

    # small movement (< extent/4): no re-slice
    near = layer._corners_for_locked_level(
        0,
        displayed,
        np.array([[36, 36, 36]] * 2),
    )
    assert not layer._locked_tile_moved(near, displayed)
    # large movement: re-slice
    far = layer._corners_for_locked_level(
        0,
        displayed,
        np.array([[60, 60, 60]] * 2),
    )
    assert layer._locked_tile_moved(far, displayed)


def test_progressive_loading_3d_subvolume_tile(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """The finest level of a volume larger than the tile budget is
    selectable and loads only the tile's chunks.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(
        multiscale_3d_arrays,
        viewer=viewer,
        # 32^3 voxels (uint8): level 0 (64^3) must be tiled
        interval_max_bytes=32**3,
    )
    loader = layer.metadata['progressive_loader']
    assert loader._tile_extent_3d == 32
    assert layer._max_tile_extent_3d == 32
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0
    qtbot.waitUntil(
        lambda: len(loader._data[0].loaded_chunks) > 0,
        timeout=10000,
    )
    _wait_for_idle_loader(qtbot, loader)

    extent = layer.corner_pixels[1] - layer.corner_pixels[0] + 1
    displayed = list(layer._slice_input.displayed)
    assert np.all(extent[displayed] <= 32)
    interval = loader._data[0].interval
    interval_extent = np.array(interval[1]) - np.array(interval[0])
    # the resident interval covers the tile, not the whole level
    assert np.all(interval_extent <= 48)  # tile + chunk alignment slack
    # tile content matches the source data
    key = tuple(slice(mn, mx) for mn, mx in zip(*interval, strict=True))
    np.testing.assert_array_equal(
        np.asarray(loader._data[0][key]),
        np.asarray(multiscale_3d_arrays[0][key]),
    )
    loader.close()


def test_chunk_priority_3d_closest_visible_first():
    """Among chunks at the same depth, on-axis chunks lead; across depths,
    closer-to-viewer always wins.
    """
    arr = da.zeros((64, 64, 64), chunks=(16, 16, 16), dtype=np.uint8)
    keys = chunk_slices(VirtualData(arr))
    queue = chunk_priority_3D(
        keys,
        (0, 0, 0),
        (64, 64, 64),
        camera_center=(32, 32, 32),
        view_direction=(1, 0, 0),
    )
    # first chunk: front slab, on the center line
    first = queue[0]
    assert first[0].start == 0
    assert first[1] == slice(16, 32) or first[1] == slice(32, 48)
    assert first[2] == slice(16, 32) or first[2] == slice(32, 48)


def test_auto_label_shows_current_level(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """The resolution selector's Auto entry indicates the rendered level."""
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    control = viewer.window._qt_viewer.controls.widgets[layer]
    combo = control._multiscale_level_control.level_combobox
    assert combo.itemText(0) == f'Auto ({layer.data_level})'

    layer.locked_data_level = 0
    qtbot.waitUntil(lambda: combo.itemText(0) == 'Auto (0)', timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


# ---------- deep pyramids (zoomed-out economics, world-size limits) ----------


def test_zoom_target_respects_chunk_budget(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """Auto level selection coarsens until the viewport tile can be
    fetched within max_chunks_per_pass.
    """
    from napari.experimental._virtual_data import MultiScaleVirtualData

    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    data = MultiScaleVirtualData(multiscale_3d_arrays)
    layer = viewer.add_image(
        data._data,
        multiscale=True,
        contrast_limits=(0, 255),
    )
    loader = ProgressiveLoader(
        viewer,
        layer,
        data,
        max_chunks_per_pass=8,
        auto_level_3d=True,
    )
    layer.metadata['progressive_loader'] = loader
    _wait_for_idle_loader(qtbot, loader)
    # Prevent new fetch passes without destroying the viewer reference
    # (_zoom_target_level_3d needs self._viewer alive for camera state).
    loader._closed = True
    viewer.scene.camera.zoom = 0.1  # zoomed out: viewport covers the volume
    target = loader._zoom_target_level_3d()
    # level 0 = 4^3 = 64 chunks > 8; level 1 = 2^3 = 8 chunks fits
    assert target >= 1
    loader._closed = False
    loader.close()


def test_fill_unloaded_from_repairs_backdrop():
    """Backdrop repair fills only chunks without real data."""
    from napari.experimental._virtual_data import MultiScaleVirtualData

    base = np.full((64, 64), 7, dtype=np.uint8)
    coarse = np.full((32, 32), 9, dtype=np.uint8)
    msvd = MultiScaleVirtualData(
        [
            da.from_array(base, chunks=(16, 16)),
            da.from_array(coarse, chunks=(16, 16)),
        ],
    )
    # resident coarse level fully loaded
    msvd[1].set_interval((0, 0), (32, 32))
    msvd[1].set_offset((slice(0, 32), slice(0, 32)), coarse)
    msvd[1].loaded_chunks.add(((0, 16), (0, 16)))

    # fine level: interval initialized to zeros (the race), one real chunk
    msvd[0].set_interval((0, 0), (64, 64))
    msvd[0].set_offset((slice(0, 16), slice(0, 16)), base[:16, :16])
    msvd[0].loaded_chunks.add(((0, 16), (0, 16)))

    assert msvd.fill_unloaded_from(0, 1)
    hyperslice = msvd[0].hyperslice
    # the loaded chunk keeps its real data
    assert (hyperslice[:16, :16] == 7).all()
    # everything else now shows the upsampled coarse value
    assert (hyperslice[16:, 16:] == 9).all()
    assert (hyperslice[:16, 16:] == 9).all()


def test_huge_world_auto_normalized(qtbot, make_napari_viewer):
    """Pyramids whose extent exceeds float32 rendering precision get a
    normalizing layer scale (3D rendering goes blank past 2**22).
    """
    base_shape = 2**23
    levels = []
    size = base_shape
    while size >= 64:
        levels.append(
            da.zeros((size, size), chunks=(min(size, 64),) * 2, dtype='u1'),
        )
        size //= 2
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(
        levels,
        viewer=viewer,
        contrast_limits=(0, 255),
    )
    world_extent = base_shape * layer.scale[0]
    assert world_extent <= 2**21
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_close_restores_synchronous_slicing(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """Async slicing is a viewer-wide switch, so closing the last
    progressive layer has to put it back.

    Left on, a slice response emitted from the slicing thread while the
    viewer is torn down strands a superqt ``CallCallable`` — held by a
    global list — that owns ``QtViewer._on_slice_ready``, leaking the
    whole QtViewer.
    """
    from napari.settings import get_settings

    viewer = make_napari_viewer()
    assert not get_settings().experimental.async_
    assert viewer._layer_slicer._force_sync

    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    assert get_settings().experimental.async_
    assert not viewer._layer_slicer._force_sync
    _wait_for_idle_loader(qtbot, loader)

    loader.close()
    assert not get_settings().experimental.async_
    assert viewer._layer_slicer._force_sync


def test_close_drains_pending_slice_callback(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """Closing the last loader releases queued main-thread callbacks."""
    from types import SimpleNamespace

    from superqt.utils._ensure_thread import CallCallable

    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    qt_viewer = viewer.window._qt_viewer

    # Calling the decorated slot off the GUI thread posts a CallCallable
    # whose args retain qt_viewer until its MetaCall is delivered.
    thread = threading.Thread(
        target=qt_viewer._on_slice_ready,
        args=(SimpleNamespace(value={}),),
    )
    thread.start()
    thread.join()
    assert any(qt_viewer in call._args for call in CallCallable.instances)

    loader.close()

    assert all(qt_viewer not in call._args for call in CallCallable.instances)


def test_async_slicing_kept_while_another_progressive_layer_lives(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """Only the last progressive layer to go restores sync slicing."""
    from napari.settings import get_settings

    viewer = make_napari_viewer()
    first = add_progressive_loading_image(
        multiscale_arrays, viewer=viewer, name='first'
    )
    second = add_progressive_loading_image(
        [level.copy() for level in multiscale_arrays],
        viewer=viewer,
        name='second',
    )
    loaders = [lyr.metadata['progressive_loader'] for lyr in (first, second)]
    for loader in loaders:
        _wait_for_idle_loader(qtbot, loader)

    loaders[0].close()
    viewer.layers.remove(first)
    assert get_settings().experimental.async_
    assert not viewer._layer_slicer._force_sync

    loaders[1].close()
    assert not get_settings().experimental.async_
    assert viewer._layer_slicer._force_sync


def test_backdrop_fill_after_close_is_a_noop(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """close() drops the pyramid, so a late fill must bail, not raise."""
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    loader.close()
    assert len(loader._data) == 0
    assert loader._backdrop_fill_layered(0, (0, 0), (32, 32)) is False


def test_repair_worker_survives_close_mid_gather(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """A backdrop repair already running when the layer goes away must
    still finish cleanly.

    ``repair`` is a plain function worker, so ``quit()`` only sets an
    abort flag that nothing polls — teardown cannot stop the gather. It
    used to read ``self._data``, which ``close()`` had replaced with an
    empty list, raising ``AttributeError: 'list' object has no attribute
    '_scale_factors'`` from the worker thread.
    """
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    layer.locked_data_level = 0
    _wait_for_idle_loader(qtbot, loader)
    assert layer.data_level != loader._resident_level
    # Real-loaded regions no longer run a backdrop gather. Make this test's
    # target genuinely need repair before holding that gather past close().
    with loader._data[layer.data_level].lock:
        loader._data[layer.data_level].loaded_chunks.clear()

    # Hold the gather open past close(), from inside the fill (so its
    # empty-pyramid guard has already passed) and only on the worker
    # thread — blocking the GUI thread here would deadlock the release.
    main_thread = threading.current_thread()
    entered = threading.Event()
    release = threading.Event()
    real_backdrop_level = loader._backdrop_level

    def blocking_backdrop_level(*args, **kwargs):
        if threading.current_thread() is not main_thread:
            entered.set()
            release.wait(10)
        return real_backdrop_level(*args, **kwargs)

    loader._backdrop_level = blocking_backdrop_level

    loader._repair_backdrop()
    worker = loader._repair_worker
    assert worker is not None
    errors: list = []
    finished: list = []
    worker.errored.connect(errors.append)
    worker.finished.connect(lambda: finished.append(True))
    qtbot.waitUntil(entered.is_set, timeout=10000)

    loader.close()
    assert len(loader._data) == 0

    release.set()
    qtbot.waitUntil(lambda: bool(finished), timeout=10000)
    assert errors == []


def test_huge_world_normalization_compensates_offsets():
    """The normalizing factor shrinks the world about the origin: a layer
    placed by translate/affine keeps its position, not just its size.
    """
    from napari.experimental._progressive_loading import (
        _normalize_scale_for_float32,
    )

    class _Data:
        shape = (2**23, 2**23)
        ndim = 2

    affine = np.array([[1.0, 0.2, 400.0], [0.0, 1.0, -800.0], [0.0, 0.0, 1.0]])
    kwargs = {
        'translate': (1000.0, -2000.0),
        'rotate': np.eye(2),
        'affine': affine,
    }
    _normalize_scale_for_float32(_Data(), kwargs, 'image')

    factor = kwargs['scale'][0]
    assert 0 < factor < 1
    np.testing.assert_allclose(
        kwargs['translate'], (1000.0 * factor, -2000.0 * factor)
    )
    # only the affine's offset column moves; its linear part is scale-free
    np.testing.assert_allclose(kwargs['affine'][:2, :2], affine[:2, :2])
    np.testing.assert_allclose(
        kwargs['affine'][:2, 2], (400.0 * factor, -800.0 * factor)
    )
    np.testing.assert_allclose(kwargs['rotate'], np.eye(2))
    # the caller's affine array is copied, not mutated in place
    assert affine[0, 2] == 400.0


def test_huge_world_normalization_skips_rgb_axis():
    """An RGB layer has one fewer world axis than its data array, so the
    normalizing scale must not gain a channel entry.
    """
    from napari.experimental._progressive_loading import (
        _normalize_scale_for_float32,
    )

    class _Data:
        shape = (2**23, 2**23, 3)
        ndim = 3

    kwargs = {'rgb': True, 'translate': (0.0, 0.0)}
    _normalize_scale_for_float32(_Data(), kwargs, 'image')
    assert len(kwargs['scale']) == 2


def test_explicit_scale_leaves_offsets_untouched():
    """An explicit scale opts out of normalization entirely."""
    from napari.experimental._progressive_loading import (
        _normalize_scale_for_float32,
    )

    class _Data:
        shape = (2**23, 2**23)
        ndim = 2

    kwargs = {'scale': (1.0, 1.0), 'translate': (1000.0, -2000.0)}
    _normalize_scale_for_float32(_Data(), kwargs, 'image')

    assert kwargs['scale'] == (1.0, 1.0)
    assert kwargs['translate'] == (1000.0, -2000.0)


def test_texture_patching_used_in_3d(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """3D chunk arrivals go to the GPU as partial texture updates rather
    than full re-slice + re-upload refreshes.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0
    qtbot.waitUntil(
        lambda: len(loader._data[0].loaded_chunks) > 0,
        timeout=10000,
    )
    _wait_for_idle_loader(qtbot, loader)
    assert loader._texture_patches > 0
    # patched texture content still matches the source at the end (the
    # final reconcile re-slices through the normal pipeline)
    np.testing.assert_array_equal(
        np.asarray(loader._data[0][0:64, 0:64, 0:64]),
        np.asarray(multiscale_3d_arrays[0]),
    )
    loader.close()


def test_texture_patching_used_in_2d(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """2D chunk arrivals go to the GPU as partial texture updates rather
    than full re-slice + re-upload refreshes.
    """
    # shown viewer: 2D patching writes into the visual's existing
    # texture, and unshown canvases never draw, so the texture would
    # stay an unbuilt placeholder and every patch would fall back
    viewer = make_napari_viewer(show=True)
    # paced fetch: the pass spans several batches, so some arrive after
    # the first draw has built the 2D texture
    layer = add_progressive_loading_image(
        multiscale_arrays,
        viewer=viewer,
        max_bytes_per_second=100_000,
    )
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0

    def patched():
        viewer.screenshot(canvas_only=True, flash=False)
        return loader._texture_patches > 0

    qtbot.waitUntil(patched, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    # the 2D double buffer engaged: patches staged into the back
    # texture, the shader samples the front, the pair is distinct
    from napari.experimental._texture_swap import DoubleBufferedImageTexture

    assert isinstance(loader._dbuf, DoubleBufferedImageTexture)
    node = loader._get_display_node(2)
    assert loader._dbuf.matches(node)
    assert node._texture is loader._dbuf._front
    assert loader._dbuf._front is not loader._dbuf._back
    # patched texture content still matches the source at the end (the
    # final reconcile re-slices through the normal pipeline)
    np.testing.assert_array_equal(
        np.asarray(loader._data[0][0:256, 0:256]),
        np.asarray(multiscale_arrays[0]),
    )
    loader.close()


def test_texture_patching_used_for_nd_data_in_2d(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """2D slices of higher-dimensional data (e.g. z-stacks, timelapses)
    patch the texture too: chunks intersecting the displayed plane
    upload the plane's sub-box; others are absorbed without a refresh.
    """
    viewer = make_napari_viewer(show=True)
    layer = add_progressive_loading_image(
        multiscale_3d_arrays,
        viewer=viewer,
        max_bytes_per_second=200_000,
    )
    loader = layer.metadata['progressive_loader']
    assert viewer.dims.ndisplay == 2
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0

    def patched():
        viewer.screenshot(canvas_only=True, flash=False)
        return loader._texture_patches > 0

    qtbot.waitUntil(patched, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    # the pass only fetches the current z slab (the interval restricts
    # non-displayed dims); the rendered plane must match the source
    z = int(
        np.round(
            layer._data_slice.point[0] / layer.downsample_factors[0][0],
        ),
    )
    np.testing.assert_array_equal(
        np.asarray(loader._data[0][z, 0:64, 0:64]),
        np.asarray(multiscale_3d_arrays[0][z]),
    )
    loader.close()


@pytest.mark.parametrize('dtype', [np.float32, np.int16, np.uint16])
def test_texture_patching_other_dtypes(
    qtbot,
    make_napari_viewer,
    dtype,
):
    """Non-uint8 dtypes patch too. The double buffer must not be
    permanently disabled by an early build against vispy's unresolved
    placeholder texture, and patches must convert to the dtype napari
    actually uploads (e.g. int16 -> float32).
    """
    base = (np.random.default_rng(0).random((256, 256)) * 100).astype(
        dtype,
    )
    arrays = [
        da.from_array(lv, chunks=(32, 32))
        for lv in (base, base[::2, ::2].copy())
    ]
    viewer = make_napari_viewer(show=True)
    layer = add_progressive_loading_image(
        arrays,
        viewer=viewer,
        max_bytes_per_second=100_000,
    )
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0

    def patched():
        viewer.screenshot(canvas_only=True, flash=False)
        return loader._texture_patches > 0

    qtbot.waitUntil(patched, timeout=10000)
    assert loader._double_buffer, 'double buffering was disabled'
    _wait_for_idle_loader(qtbot, loader)
    np.testing.assert_array_equal(
        np.asarray(loader._data[0][0:256, 0:256]),
        base,
    )
    loader.close()


def test_progress_updates_deferred(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """Chunk handlers never push Qt progress updates synchronously.

    The Qt progress bar runs ``processEvents()`` on every update, which
    would re-enter the event loop inside the chunk handler; updates must
    accumulate and flush from a zero-delay timer instead.
    """
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    class FakeBar:
        def __init__(self):
            self.count = 0

        def update(self, n):
            self.count += n

        def close(self):
            pass

    bar = FakeBar()
    loader._pbar = bar
    loader._pbar_pending = 0  # drop counts left over from initial load
    loader._pbar_last_flush = 0.0
    loader._advance_progress(3)
    # nothing flushed inside the caller
    assert bar.count == 0
    assert loader._pbar_pending == 3
    qtbot.waitUntil(lambda: bar.count == 3, timeout=2000)
    assert loader._pbar_pending == 0
    loader._pbar = None
    loader.close()


# ---------- fetch rate limiting ----------


def test_rate_limiter_paces_bytes_per_second():
    import time as _time

    from napari.experimental._progressive_loading import _FetchRateLimiter

    limiter = _FetchRateLimiter(bytes_per_second=1e6)  # 1 MB/s
    start = _time.monotonic()
    # 5 x 100 KB: first acquire is free, the rest are paced -> >= ~0.4s
    for _ in range(5):
        limiter.acquire(100_000)
    elapsed = _time.monotonic() - start
    assert elapsed >= 0.35
    assert elapsed < 2.0


def test_rate_limiter_cancel_wakes_sleepers():
    import threading as _threading
    import time as _time

    from napari.experimental._progressive_loading import _FetchRateLimiter

    limiter = _FetchRateLimiter(bytes_per_second=1.0)  # absurdly slow
    limiter.acquire(10)  # next acquire would sleep ~10s
    done = _threading.Event()

    def sleeper():
        limiter.acquire(10)
        done.set()

    t = _threading.Thread(target=sleeper, daemon=True)
    t.start()
    _time.sleep(0.05)
    limiter.cancel()
    assert done.wait(1.0), 'cancel() did not wake the sleeping acquire'
    # cancelled limiter no longer paces at all
    start = _time.monotonic()
    limiter.acquire(10**9)
    assert _time.monotonic() - start < 0.1


def test_key_nbytes():
    from napari.experimental._progressive_loading import _key_nbytes

    key = (slice(0, 4), slice(8, 16), slice(0, 32))
    assert _key_nbytes(key, 2) == 4 * 8 * 32 * 2


def test_fetch_chunks_respects_limiter(multiscale_arrays):
    import time as _time

    from napari.experimental._progressive_loading import (
        _fetch_chunks,
        _FetchRateLimiter,
    )

    vdata = VirtualData(multiscale_arrays[2])  # 64x64 uint8
    vdata.set_interval((0, 0), (64, 64))
    keys = [
        (slice(i, i + 32), slice(j, j + 32)) for i in (0, 32) for j in (0, 32)
    ]  # 4 chunks x 1 KB
    limiter = _FetchRateLimiter(bytes_per_second=8_192)  # 8 chunks/s
    start = _time.monotonic()
    batches = list(
        _fetch_chunks.__wrapped__(
            vdata.array,
            keys,
            num_workers=2,
            limiter=limiter,
        ),
    )
    elapsed = _time.monotonic() - start
    fetched = [key for batch in batches for key in batch]
    assert sorted(map(str, fetched)) == sorted(map(str, keys))
    # 4 KB at 8 KB/s with the first chunk free -> >= ~0.375s
    assert elapsed >= 0.3


def test_loader_unlimited_by_default(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    assert loader._max_bytes_per_second is None
    # a limiter is still created (it doubles as the interaction-hold
    # gate) but performs no rate pacing
    assert loader._make_limiter().bytes_per_second is None
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


# ---------- interaction hold ----------


def test_rate_limiter_pause_blocks_until_resume():
    import threading as _threading
    import time as _time

    from napari.experimental._progressive_loading import _FetchRateLimiter

    limiter = _FetchRateLimiter()  # unlimited rate, gate only
    limiter.pause()
    passed = _threading.Event()

    def worker():
        limiter.acquire(1)
        passed.set()

    t = _threading.Thread(target=worker, daemon=True)
    t.start()
    _time.sleep(0.05)
    assert not passed.is_set(), 'paused limiter let a fetch through'
    limiter.resume()
    assert passed.wait(1.0), 'resume() did not release the worker'


def test_rate_limiter_cancel_releases_paused_worker():
    import threading as _threading
    import time as _time

    from napari.experimental._progressive_loading import _FetchRateLimiter

    limiter = _FetchRateLimiter()
    limiter.pause()
    passed = _threading.Event()
    t = _threading.Thread(
        target=lambda: (limiter.acquire(1), passed.set()),
        daemon=True,
    )
    t.start()
    _time.sleep(0.05)
    limiter.cancel()
    assert passed.wait(1.0), 'cancel() did not release a paused worker'


def test_interaction_hold_buffers_batches_and_refreshes(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    import time as _time

    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    assert not loader._holding
    loader._on_interaction()
    assert loader._holding

    # chunk batches arriving during the hold are buffered, not patched
    generation = loader._generation
    vdata = loader._data[int(layer.data_level)]
    loader._on_chunks(generation, vdata, [])
    assert loader._held_batches == [(generation, vdata, [])]

    # throttled refreshes are deferred; forced ones still run
    loader._held_refresh = False
    loader._refresh()
    assert loader._held_refresh

    # the debounced check ends the hold and replays the buffer
    loader._check()
    assert not loader._holding
    assert loader._held_batches == []
    assert not loader._held_refresh
    assert loader._hold_until == 0.0
    # repeated interaction re-arms the hold
    loader._on_interaction()
    assert loader._holding
    assert loader._hold_until > _time.monotonic()
    loader._end_hold()
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_interaction_hold_pauses_fetch_limiter(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._limiter = loader._make_limiter()
    loader._on_interaction()
    assert not loader._limiter._go.is_set()
    loader._end_hold()
    assert loader._limiter._go.is_set()
    loader._limiter = None
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_glir_hold_defers_all_uploads(monkeypatch):
    import time as _time

    from vispy.gloo import glir

    from napari.experimental import _glir_metering as gm

    class FakeParser:
        def __init__(self):
            self._objects = {}
            self.executed = []

        def _parse(self, command):
            self.executed.append(command)

        def parse(self, commands):
            for c in commands:
                self._parse(c)

    parser = FakeParser()
    parser._objects[1] = glir.GlirTexture3D.__new__(glir.GlirTexture3D)
    try:
        assert gm.install(frame_budget_bytes=64 * 2**20, slab_bytes=2**20)
        gm.hold_uploads_until(_time.monotonic() + 60.0)
        queue = glir.GlirQueue()
        data = np.zeros((4, 64, 64), dtype=np.uint8)
        queue.command('DATA', 1, (0, 0, 0), data)
        queue.command('UNIFORM', 7, 'u_x', 'float', 1.0)
        queue.flush(parser)
        # the upload was held but other commands ran
        assert [c[0] for c in parser.executed] == ['UNIFORM']
        state = gm._states[parser]
        assert sum(c[3].nbytes for c in state.carry) == data.nbytes
        # hold expiry releases the carry on the next flush
        gm._upload_hold_until = 0.0
        state.reset_budget()
        queue.flush(parser)
        assert state.carry == []
        assert (
            sum(c[3].nbytes for c in parser.executed if c[0] == 'DATA')
            == data.nbytes
        )
    finally:
        gm._upload_hold_until = 0.0
        gm.uninstall()


# ---------- double-buffered texture streaming ----------


def test_double_buffer_swaps_and_content_correct(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """Chunk patches stream into the back texture and present() swaps;
    the rendered result still matches the source exactly.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    layer.locked_data_level = 0
    qtbot.waitUntil(
        lambda: len(loader._data[0].loaded_chunks) > 0,
        timeout=10000,
    )
    _wait_for_idle_loader(qtbot, loader)
    assert loader._texture_patches > 0
    assert loader._dbuf is not None, 'double buffer never engaged'
    node = loader._get_volume_node()
    assert loader._dbuf.matches(node)
    # patch log fully drained once idle (presents are drain-gated now,
    # and an unshown viewer has no draw events to spend the upload
    # budget — explicitly simulate that queue drain).
    _settle_dbuf(qtbot, loader._dbuf)
    # A completed progressive transition may keep one texture, saving VRAM.
    assert node._texture is loader._dbuf._front
    assert not loader._dbuf.progressive_active
    assert not loader._dbuf.dirty
    # data correctness end to end (final reconcile path)
    np.testing.assert_array_equal(
        np.asarray(loader._data[0][0:64, 0:64, 0:64]),
        np.asarray(multiscale_3d_arrays[0]),
    )
    loader.close()


def _settle_dbuf(qtbot, dbuf):
    """Complete any reshape/rewrite still staged after engagement.

    A headless canvas never draws, so the GLIR command queue is never
    flushed and the pre-flush present gate stays closed.  Bypass only
    that queue measurement and present until the pair is clean, so tests
    start from a swapped, non-dirty front.  Production deadlines must not
    bypass incomplete texture uploads.
    """

    queued_upload_bytes = dbuf._queued_upload_bytes
    dbuf._queued_upload_bytes = lambda *_: 0

    def clean():
        dbuf._stage_deadline = 0.0
        dbuf._reshape_deadline = 0.0
        dbuf.present()
        return not dbuf.dirty and not dbuf._reshape_pending

    try:
        qtbot.waitUntil(clean, timeout=10000)
    finally:
        dbuf._queued_upload_bytes = queued_upload_bytes


def _engaged_3d_dbuf(qtbot, make_napari_viewer, arrays):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    layer.locked_data_level = 0
    qtbot.waitUntil(lambda: loader._dbuf is not None, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    _settle_dbuf(qtbot, loader._dbuf)
    loader._dbuf._suppress_full = False
    return viewer, layer, loader


def test_transform_applied_at_swap_not_before(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A full rewrite's matrix change rides along with the texture swap.

    Mimics what a moved-tile re-slice does: ``node.set_data`` (staged
    into the back texture) followed by the vispy layer's matrix update
    in the same emission. Until the swap, the node must keep the matrix
    matching the still-rendered front content; at the swap the captured
    matrix applies.
    """
    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    # a headless canvas never flushes GLIR, so the pre-flush gate would
    # only open at the deadline; it is not the subject here
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)
    node = loader._get_volume_node()
    transform = node.transform
    old_matrix = np.array(transform.matrix, copy=True)

    dbuf._suppress_full = False
    vol = np.full(dbuf.shape, 7, dtype=np.uint8)
    node.set_data(vol)  # staged full rewrite; transform hold begins
    new_matrix = old_matrix.copy()
    new_matrix[-1, 0] += 50  # the new tile origin napari would apply
    transform.matrix = new_matrix
    loader._on_set_data()  # capture runs inside the emission

    # front still renders: matrix restored to match its content
    assert np.array_equal(np.asarray(transform.matrix), old_matrix)
    assert dbuf.dirty

    qtbot.waitUntil(
        lambda: (
            dbuf.present()
            or np.array_equal(np.asarray(transform.matrix), new_matrix)
        ),
        timeout=5000,
    )
    # the swap applied the captured matrix atomically with the content
    assert np.array_equal(np.asarray(transform.matrix), new_matrix)
    assert dbuf._held_matrix is None
    assert dbuf._pending_matrix is None
    loader.close()


def test_progressive_reshape_publishes_resident_chunks_over_fallback(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A cross-LOD target is drawable before its whole texture is ready."""
    from napari.experimental import _texture_swap

    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()
    transform = node.transform
    old_matrix = np.array(transform.matrix, copy=True)
    old_shape = tuple(int(v) for v in dbuf.shape)
    target_shape = tuple(max(1, v // 2) for v in old_shape)
    fallback = {
        'origin': (0, 0, 0),
        'shape': old_shape,
        'scale_factor': (1, 1, 1),
        'chunk_shape': (16, 16, 16),
    }
    target = {
        'origin': (0, 0, 0),
        'shape': target_shape,
        'scale_factor': (2, 2, 2),
        'chunk_shape': (8, 8, 8),
    }
    monkeypatch.setattr(
        _texture_swap, 'PROGRESSIVE_EAGER_SEED_MAX_BYTES', 0
    )

    assert dbuf.prepare_progressive_reshape(fallback, target)
    assert dbuf.start_progressive_reshape(target_shape, np.uint8)
    new_matrix = old_matrix.copy()
    new_matrix[-1, 0] += 5
    transform.matrix = new_matrix
    dbuf.capture_transform()
    assert dbuf.activate_progressive_reshape()
    assert dbuf.progressive_ready
    assert node._progressive_texture_state is not None

    chunk = tuple(
        slice(0, min(8, size)) for size in target_shape
    )
    dbuf.stage((0, 0, 0), np.ones(tuple(s.stop for s in chunk), np.uint8))
    assert dbuf.mark_chunks_resident([chunk])
    assert 0 < dbuf.progressive_residency_fraction <= 1

    dbuf.finish_progressive_reshape()
    monkeypatch.setattr(dbuf, '_uploads_settled_for', lambda _ids: True)
    if dbuf.progressive_residency_fraction < 1:
        assert not dbuf.present()
        assert dbuf.progressive_active
        dbuf.stage((0, 0, 0), np.ones(target_shape, np.uint8))
        all_chunks = [
            tuple(
                slice(index * 8, min((index + 1) * 8, size))
                for index, size in zip(indices, target_shape, strict=True)
            )
            for indices in np.ndindex(dbuf._residency_cpu.shape)
        ]
        dbuf.mark_chunks_resident(all_chunks)
    assert dbuf.present()
    assert not dbuf.progressive_active
    assert node._progressive_texture_state is None
    assert node._texture is dbuf._front
    assert tuple(dbuf.shape) == target_shape
    loader.close()


def test_progressive_reshape_activates_when_transform_is_unchanged(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A same-matrix LOD switch must not wait forever for a transform."""
    from napari.experimental import _texture_swap

    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()
    matrix = np.array(node.transform.matrix, copy=True)
    old_shape = tuple(int(v) for v in dbuf.shape)
    target_shape = tuple(max(1, v // 2) for v in old_shape)
    fallback = {
        'origin': (0, 0, 0),
        'shape': old_shape,
        'scale_factor': (1, 1, 1),
        'chunk_shape': (16, 16, 16),
    }
    target = {
        'origin': (0, 0, 0),
        'shape': target_shape,
        'scale_factor': (2, 2, 2),
        'chunk_shape': (8, 8, 8),
    }
    monkeypatch.setattr(
        _texture_swap, 'PROGRESSIVE_EAGER_SEED_MAX_BYTES', 0
    )

    assert dbuf.prepare_progressive_reshape(fallback, target)
    assert dbuf.start_progressive_reshape(target_shape, np.uint8)

    # The new level uses exactly the same node matrix.  Capturing that fact
    # must satisfy the activation gate even though there is no transform to
    # restore or apply.
    dbuf.capture_transform()
    assert dbuf._pending_matrix is not None
    assert np.array_equal(dbuf._pending_matrix, matrix)
    assert dbuf.activate_progressive_reshape()
    assert dbuf.progressive_ready
    assert node._progressive_texture_state is not None
    assert np.array_equal(np.asarray(node.transform.matrix), matrix)
    assert dbuf._held_matrix is None
    assert dbuf._pending_matrix is None

    dbuf._cancel_progressive_reshape()
    loader.close()


def test_full_rewrite_present_waits_for_upload_drain(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """No swap while the staged full rewrite is still queued in the
    GLIR meter — binding the back early would render stale content."""
    from napari.experimental import _glir_metering as gm

    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()
    front_before = dbuf._front
    # isolate the meter gate: the pre-flush (GLIR command queue) gate
    # never opens on a headless canvas, which never draws/flushes
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)

    monkeypatch.setattr(gm, 'pending_upload_bytes', lambda *_: 123456)
    dbuf._suppress_full = False
    vol = np.full(dbuf.shape, 9, dtype=np.uint8)
    node.set_data(vol)
    assert dbuf.dirty
    assert not dbuf.present()
    assert dbuf._front is front_before

    monkeypatch.setattr(gm, 'pending_upload_bytes', lambda *_: 0)
    # the loader's own present cadence may beat the direct call
    assert dbuf.present() or dbuf._front is not front_before
    assert dbuf._front is not front_before
    assert node._texture is dbuf._front
    loader.close()


def test_full_rewrite_deadline_never_presents_partial_texture(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """An expired retry deadline cannot bypass pending back uploads."""
    from napari.experimental import _glir_metering as gm

    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()
    front_before = dbuf._front
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)
    monkeypatch.setattr(gm, 'pending_upload_bytes', lambda *_: 123456)

    dbuf._suppress_full = False
    node.set_data(np.full(dbuf.shape, 13, dtype=np.uint8))
    dbuf._stage_deadline = 0.0

    assert not dbuf.present()
    assert dbuf._front is front_before
    loader.close()


def test_full_rewrite_present_waits_for_preflush_queue(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """No swap while a full rewrite still sits in the GLIR command
    queue (staged since the last flush): the meter has not seen those
    uploads yet, so binding the back would render its previous content.
    Patch-only backlogs do not hold the swap."""
    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()
    front_before = dbuf._front

    dbuf._suppress_full = False
    vol = np.full(dbuf.shape, 5, dtype=np.uint8)
    node.set_data(vol)
    assert dbuf.dirty
    assert dbuf._front_pending_full()
    # the staged rewrite is real, so the queue accounts for it
    assert dbuf._queued_upload_bytes() > 0
    assert not dbuf.present()
    assert dbuf._front is front_before

    # a flush empties the queue (simulated: headless canvases never
    # draw); the swap proceeds
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)
    assert dbuf.present()
    assert dbuf._front is not front_before
    assert node._texture is dbuf._front
    loader.close()


def test_full_rewrite_discards_superseded_back_uploads(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A new authoritative volume rewrite cancels old back traffic."""
    from napari.experimental import _glir_metering as gm

    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()
    discarded = []

    def record(queue, texture_ids):
        discarded.append((queue, tuple(texture_ids)))
        return 0, 0

    monkeypatch.setattr(gm, 'discard_pending_uploads', record)
    dbuf._suppress_full = False
    node.set_data(np.full(dbuf.shape, 11, dtype=np.uint8))

    assert discarded
    queue, texture_ids = discarded[-1]
    assert queue is dbuf._back.glir
    assert texture_ids == (dbuf._back.id,)
    loader.close()


def test_hiding_layer_drops_staged_texture_uploads(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A hidden layer immediately retires its double-buffer traffic."""
    _viewer, layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    closed = []
    monkeypatch.setattr(dbuf, 'close', lambda: closed.append(True))

    layer.visible = False

    assert closed == [True]
    assert loader._dbuf is None
    assert loader._active is None
    loader.close()


def test_dtype_change_rewrite_routes_to_reshape(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A same-shape full rewrite whose dtype resolves to a different GL
    internalformat (e.g. uint8 -> uint16 across zip-store zarr levels)
    must reshape into a matching-format texture, not stage_full into the
    fixed-format pair — otherwise vispy's check_data_format raises at the
    deferred present (dropping the double buffer). Regression test for
    that crash path."""
    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    node = loader._get_volume_node()

    calls = {'full': 0, 'reshape': 0}
    orig_full, orig_reshape = dbuf.stage_full, dbuf.stage_reshape
    monkeypatch.setattr(
        dbuf,
        'stage_full',
        lambda *a, **k: (
            calls.__setitem__('full', calls['full'] + 1),
            orig_full(*a, **k),
        )[1],
    )
    monkeypatch.setattr(
        dbuf,
        'stage_reshape',
        lambda *a, **k: (
            calls.__setitem__('reshape', calls['reshape'] + 1),
            orig_reshape(*a, **k),
        )[1],
    )

    # same spatial shape and channel count, wider dtype -> format change
    dbuf._suppress_full = False
    vol = np.full(dbuf.shape, 7, dtype=np.uint16)
    node.set_data(vol)  # must not raise

    assert calls['reshape'] == 1, 'dtype change was not routed to reshape'
    assert calls['full'] == 0, 'dtype change wrongly staged as a full rewrite'
    assert dbuf._reshape_pending
    # draining and presenting must not raise (the original crash)
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)
    dbuf._reshape_deadline = 0.0
    dbuf.present()
    loader.close()


def test_hold_presents_vetoes_until_released(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """The loader veto blocks presents (front keeps rendering) until
    released — the no-black-on-unprepared-interval mechanism."""
    _viewer, _layer, loader = _engaged_3d_dbuf(
        qtbot, make_napari_viewer, multiscale_3d_arrays
    )
    dbuf = loader._dbuf
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)
    node = loader._get_volume_node()
    front_before = dbuf._front

    dbuf.hold_presents(timeout=30.0)
    dbuf._suppress_full = False
    vol = np.zeros(dbuf.shape, dtype=np.uint8)
    node.set_data(vol)
    assert dbuf.dirty
    assert not dbuf.present()
    assert dbuf._front is front_before

    dbuf.release_presents()
    qtbot.waitUntil(
        lambda: dbuf.present() or dbuf._front is not front_before,
        timeout=5000,
    )
    assert dbuf._front is not front_before
    loader.close()


# ---------- interactive render quality (LOD) ----------


def test_interactive_step_degrades_and_restores(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    _settle_dbuf(qtbot, loader._dbuf)
    loader._on_uploads_drained()
    node = loader._get_volume_node()
    assert node is not None
    base_step = float(node.relative_step_size)

    loader._on_interaction()
    assert loader._saved_step is not None
    assert float(node.relative_step_size) == pytest.approx(
        base_step * loader._interactive_step_rate,
    )
    # repeated interaction events do not compound the degradation
    loader._on_interaction()
    assert float(node.relative_step_size) == pytest.approx(
        base_step * loader._interactive_step_rate,
    )

    loader._end_hold()
    assert loader._saved_step is None
    assert float(node.relative_step_size) == pytest.approx(base_step)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_interactive_step_disabled(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(
        multiscale_3d_arrays,
        viewer=viewer,
        interactive_step_rate=1.0,
    )
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    node = loader._get_volume_node()
    base_step = float(node.relative_step_size)
    loader._on_interaction()
    assert loader._interactive_step_rate is None
    assert loader._saved_step is None
    assert float(node.relative_step_size) == pytest.approx(base_step)
    loader._end_hold()
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_interactive_step_not_applied_in_2d(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(multiscale_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._on_interaction()
    assert loader._saved_step is None
    loader._end_hold()
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


# ---------- LOD coupled to upload backlog ----------


def test_quality_stays_degraded_while_backlog_pending(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    _settle_dbuf(qtbot, loader._dbuf)
    loader._on_uploads_drained()
    node = loader._get_volume_node()
    base_step = float(node.relative_step_size)

    loader._on_interaction()
    assert loader._saved_step is not None
    # simulate a large pending GLIR carry: quality must NOT restore
    monkeypatch.setattr(
        loader,
        '_upload_backlog_bytes',
        lambda: 512 * 2**20,
    )
    loader._end_hold()
    assert loader._saved_step is not None
    assert float(node.relative_step_size) > base_step
    # restore is event-driven: e.g. the GLIR meter's drain notification
    # (here exercised directly) re-checks and restores once the backlog
    # is gone
    monkeypatch.setattr(loader, '_upload_backlog_bytes', lambda: 0)
    loader._maybe_restore_quality()
    assert loader._saved_step is None
    assert float(node.relative_step_size) == pytest.approx(base_step)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_drain_callback_restores_quality(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """The GLIR meter's carry-drained notification restores quality."""
    from napari.experimental import _glir_metering as gm

    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    _settle_dbuf(qtbot, loader._dbuf)
    loader._on_uploads_drained()
    node = loader._get_volume_node()
    base_step = float(node.relative_step_size)

    loader._degrade_render_quality()
    assert loader._saved_step is not None
    # not holding, no backlog: the drain notification restores
    gm._notify_drained()
    assert loader._saved_step is None
    assert float(node.relative_step_size) == pytest.approx(base_step)
    _wait_for_idle_loader(qtbot, loader)
    loader.close()


def test_pass_start_degrades_quality(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    _settle_dbuf(qtbot, loader._dbuf)
    loader._on_uploads_drained()
    node = loader._get_volume_node()
    base_step = float(node.relative_step_size)

    degraded_steps = []
    orig_degrade = loader._degrade_render_quality

    def spy():
        orig_degrade()
        degraded_steps.append(float(node.relative_step_size))

    loader._degrade_render_quality = spy
    # lock to a level other than the one already rendered, forcing a
    # new pass (with its full backdrop upload); the coarse-first ladder
    # may already have prefetched that level, so forget its chunks to
    # guarantee the switch really starts a pass
    other = 1 if int(layer.data_level) == 0 else 0
    loader._data[other].loaded_chunks.clear()
    layer.locked_data_level = other
    qtbot.waitUntil(lambda: len(degraded_steps) > 0, timeout=10000)
    assert degraded_steps[0] > base_step
    _wait_for_idle_loader(qtbot, loader)
    _settle_dbuf(qtbot, loader._dbuf)
    loader._on_uploads_drained()
    # Once the target is presented and uploads drain, quality is restored.
    qtbot.waitUntil(lambda: loader._saved_step is None, timeout=5000)
    assert float(node.relative_step_size) == pytest.approx(base_step)
    loader.close()


def test_suppress_next_full_upload_one_shot(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    layer.locked_data_level = 0
    qtbot.waitUntil(lambda: loader._dbuf is not None, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    dbuf = loader._dbuf
    _settle_dbuf(qtbot, dbuf)
    node = loader._get_volume_node()
    shape = dbuf.shape
    vol = np.zeros(shape, dtype=np.uint8)

    staged = []
    orig_stage_full = dbuf.stage_full

    def spy_stage_full(data, clim=None):
        staged.append(data)
        return orig_stage_full(data, clim=clim)

    dbuf.stage_full = spy_stage_full
    dbuf.suppress_next_full_upload()
    node.set_data(vol)  # suppressed: nothing staged
    assert staged == []
    assert not dbuf._suppress_full
    node.set_data(np.ones(shape, dtype=np.uint8))  # next one stages
    assert len(staged) == 1
    loader.close()


# ---------- staged shape changes (level/tile switches) ----------


def test_reshape_staged_and_swapped(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """A shape-changing set_data goes through the staging texture, not
    the bound one; the next present (with no upload backlog) swaps.
    """
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    layer.locked_data_level = 1 if int(layer.data_level) == 0 else 0
    qtbot.waitUntil(lambda: loader._dbuf is not None, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    dbuf = loader._dbuf
    _settle_dbuf(qtbot, dbuf)
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)
    node = loader._get_volume_node()
    old_front = dbuf._front
    new_shape = tuple(s // 2 for s in dbuf.shape)
    vol = np.full(new_shape, 7, dtype=np.uint8)

    node.set_data(vol)
    # wrapper stays attached and the pair adopted the new shape
    assert dbuf._wrapped_set_data is not None
    assert dbuf.shape == new_shape
    # staging never binds inside set_data; the swap happens on the
    # present cadence (no backlog on this driver: first call swaps)
    assert dbuf._reshape_pending
    qtbot.waitUntil(
        lambda: dbuf.present() or not dbuf._reshape_pending,
        timeout=5000,
    )
    assert not dbuf._reshape_pending
    assert node._texture is dbuf._front
    assert dbuf._front is not old_front
    assert tuple(node._texture.shape[:3]) == new_shape
    assert node._vol_shape == new_shape
    assert node._need_vertex_update
    assert dbuf.matches(node)
    assert not dbuf.dirty
    # break the wrapped-set_data closure cycle synchronously so the
    # viewer is collectable by the leak-checking fixture
    loader.close()


def test_reshape_waits_for_backlog_drain(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
    monkeypatch,
):
    """With a pending upload backlog, the old-shape front keeps
    rendering until the drain; patches already target the new shape.
    """
    from napari.experimental import _glir_metering as gm

    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    layer.locked_data_level = 1 if int(layer.data_level) == 0 else 0
    qtbot.waitUntil(lambda: loader._dbuf is not None, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    dbuf = loader._dbuf
    _settle_dbuf(qtbot, dbuf)
    node = loader._get_volume_node()
    old_front = dbuf._front
    old_shape = dbuf.shape
    new_shape = tuple(s // 2 for s in dbuf.shape)
    vol = np.full(new_shape, 7, dtype=np.uint8)
    # isolate the meter gate: the pre-flush (GLIR command queue) gate
    # never opens on a headless canvas, which never draws/flushes
    monkeypatch.setattr(dbuf, '_queued_upload_bytes', lambda *_: 0)

    monkeypatch.setattr(gm, 'pending_upload_bytes', lambda *_: 32 * 2**20)
    node.set_data(vol)
    assert dbuf._reshape_pending
    # the bound texture is still the old front at the old shape
    assert node._texture is old_front
    assert tuple(node._texture.shape[:3]) == old_shape
    # but the pair (and patch validation) already uses the new shape
    assert dbuf.shape == new_shape
    assert dbuf.matches(node)
    assert dbuf.dirty

    # drain -> the next present swaps in the new-shape texture
    monkeypatch.setattr(gm, 'pending_upload_bytes', lambda *_: 0)
    assert dbuf.present()
    assert not dbuf._reshape_pending
    assert node._texture is dbuf._front
    assert tuple(node._texture.shape[:3]) == new_shape
    assert node._vol_shape == new_shape
    assert not dbuf.dirty
    loader.close()


def test_reshape_reuses_pooled_textures(
    qtbot, make_napari_viewer, multiscale_3d_arrays
):
    """Zooming between two tile shapes reuses retired textures instead
    of delete + reallocate (each costs a GPU sync on busy drivers)."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    layer.locked_data_level = 1 if int(layer.data_level) == 0 else 0
    qtbot.waitUntil(lambda: loader._dbuf is not None, timeout=10000)
    _wait_for_idle_loader(qtbot, loader)
    dbuf = loader._dbuf
    _settle_dbuf(qtbot, dbuf)
    node = loader._get_volume_node()
    shape_a = dbuf.shape
    shape_b = tuple(s // 2 for s in shape_a)

    def swap(vol):
        node.set_data(vol)
        _settle_dbuf(qtbot, dbuf)

    # warm-up: a full a->b->a cycle populates the pool with two
    # textures at each shape (the first time through may create
    # extras when a pending reshape from the loader leaves only one
    # texture of a given shape in the system)
    swap(np.zeros(shape_b, dtype=np.uint8))
    swap(np.ones(shape_a, dtype=np.uint8))

    created = []
    orig_create = node._create_texture

    def counting_create(*args, **kwargs):
        tex = orig_create(*args, **kwargs)
        created.append(tex)
        return tex

    node._create_texture = counting_create
    swap(np.ones(shape_b, dtype=np.uint8))  # a -> b (pool hit)
    swap(np.ones(shape_a, dtype=np.uint8))  # b -> a (pool hit)
    swap(np.ones(shape_b, dtype=np.uint8))  # a -> b (pool hit)
    assert len(created) == 0, 'pool miss: textures reallocated'
    assert dbuf.shape == shape_b
    assert tuple(node._texture.shape[:3]) == shape_b
    loader.close()


def test_tile_extent_quantized(qtbot, make_napari_viewer):
    """Viewport-derived 3D tile extents are quantized so camera jitter
    cannot produce a parade of slightly-different texture shapes."""
    viewer = make_napari_viewer()
    viewer.dims.ndisplay = 3
    base = np.zeros((512, 512, 512), dtype=np.uint8)
    levels = [base, base[::2, ::2, ::2].copy()]
    layer = viewer.add_image(levels, multiscale=True)
    layer._max_tile_extent_3d = 322  # like a 33MB uint8 cap

    sizes = set()
    for view_extent in (123, 124, 127, 96, 100, 130):
        bbox = np.array(
            [[0.0, 0.0, 0.0], [float(view_extent)] * 3], dtype=float
        )
        corners = layer._corners_for_locked_level(
            0, [0, 1, 2], data_bbox_int=bbox
        )
        size = tuple(corners[1, [0, 1, 2]] - corners[0, [0, 1, 2]] + 1)
        sizes.add(size)
        # every axis extent is a multiple of 32 (or a stable cap)
        assert all(s % 32 == 0 or s in (322, 512) for s in size)
    # 123/124/127 collapse to one shape; 96/100/130 to two more
    assert len(sizes) <= 3


# ---------- Labels progressive loading ----------


@pytest.fixture
def multiscale_label_arrays():
    """A small in-memory multiscale label pyramid backed by dask."""
    rng = np.random.default_rng(42)
    base = rng.integers(0, 10, size=(256, 256), dtype=np.uint16)
    levels = [base, base[::2, ::2].copy(), base[::4, ::4].copy()]
    return [da.from_array(level, chunks=(32, 32)) for level in levels]


def test_add_progressive_loading_labels(
    qtbot,
    make_napari_viewer,
    multiscale_label_arrays,
):
    from napari.experimental._progressive_loading import (
        add_progressive_loading_labels,
    )

    viewer = make_napari_viewer()
    layer = add_progressive_loading_labels(
        multiscale_label_arrays, viewer=viewer
    )

    assert len(viewer.layers) == 1
    assert layer.multiscale
    assert len(layer.data) == len(multiscale_label_arrays)

    from napari.layers import Labels

    assert isinstance(layer, Labels)

    loader = layer.metadata['progressive_loader']
    assert isinstance(loader, ProgressiveLoader)
    _wait_for_idle_loader(qtbot, loader)

    coarsest = loader._data[len(loader._data) - 1]
    np.testing.assert_array_equal(
        coarsest.hyperslice,
        np.asarray(multiscale_label_arrays[-1]),
    )

    loader.close()
    qtbot.wait(300)


def test_new_labels_inherits_base_transforms(
    qtbot,
    make_napari_viewer,
    multiscale_arrays,
):
    """A Labels layer made from a progressive layer lands on top of it:
    the whole transform chain is inherited, not just scale/translate.
    """
    viewer = make_napari_viewer()
    affine = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 9.0], [0.0, 0.0, 1.0]])
    layer = add_progressive_loading_image(
        multiscale_arrays,
        viewer=viewer,
        contrast_limits=(0, 255),
        scale=(2.0, 2.0),
        translate=(10.0, 20.0),
        rotate=15.0,
        shear=[0.3],
        affine=affine,
        units=('um', 'um'),
        axis_labels=('y', 'x'),
    )
    _wait_for_idle_loader(qtbot, layer.metadata['progressive_loader'])
    viewer.layers.selection.active = layer
    viewer._new_labels()

    labels = viewer.layers[-1]
    assert labels is not layer
    np.testing.assert_allclose(labels.scale, layer.scale)
    np.testing.assert_allclose(labels.translate, layer.translate)
    np.testing.assert_allclose(labels.rotate, layer.rotate)
    np.testing.assert_allclose(labels.shear, layer.shear)
    np.testing.assert_allclose(
        labels.affine.affine_matrix, layer.affine.affine_matrix
    )
    assert labels.units == layer.units
    assert labels.axis_labels == layer.axis_labels

    for lyr in list(viewer.layers):
        loader = lyr.metadata.get('progressive_loader')
        if loader is not None:
            _wait_for_idle_loader(qtbot, loader)
            loader.close()


def test_progressive_labels_data_matches_source(
    qtbot,
    make_napari_viewer,
    multiscale_label_arrays,
):
    from napari.experimental._progressive_loading import (
        add_progressive_loading_labels,
    )

    viewer = make_napari_viewer()
    layer = add_progressive_loading_labels(
        multiscale_label_arrays, viewer=viewer
    )
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    level = layer.data_level
    vdata = loader._data[level]
    interval = vdata.interval
    assert interval is not None
    key = tuple(slice(mn, mx) for mn, mx in zip(*interval, strict=True))
    np.testing.assert_array_equal(
        np.asarray(vdata[key]),
        np.asarray(multiscale_label_arrays[level][key]),
    )

    loader.close()
    qtbot.wait(300)


def test_progressive_labels_not_editable(
    qtbot,
    make_napari_viewer,
    multiscale_label_arrays,
):
    from napari.experimental._progressive_loading import (
        add_progressive_loading_labels,
    )

    viewer = make_napari_viewer()
    layer = add_progressive_loading_labels(
        multiscale_label_arrays, viewer=viewer
    )
    assert not layer.editable

    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader.close()
    qtbot.wait(300)


# ---------- RGB progressive loading ----------


def test_progressive_loading_rgb(
    qtbot,
    make_napari_viewer,
):
    """RGB images have an extra channel dim not tracked by viewer.dims."""
    base = np.random.default_rng(0).integers(
        0, 255, size=(128, 128, 3), dtype=np.uint8
    )
    levels = [
        da.from_array(base, chunks=(32, 32, 3)),
        da.from_array(base[::2, ::2], chunks=(32, 32, 3)),
    ]
    viewer = make_napari_viewer()
    layer = add_progressive_loading_image(
        levels, viewer=viewer, contrast_limits=(0, 255)
    )
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    vdata = loader._data[loader._resident_level]
    assert vdata.interval is not None
    loader.close()
    # Allow deferred singleShot(0) callbacks to fire (they guard on
    # _closed and no-op) so the conftest dangling-timer check passes.
    qtbot.wait(100)


def test_2d_level_clamped_to_3d_texture_limit(
    qtbot,
    make_napari_viewer,
    monkeypatch,
):
    """A wide 2D level must not be cropped beyond the 3D texture limit.

    A layer with fewer than three dimensions renders in 3D as a
    single-plane volume, so a level wider than GL_MAX_TEXTURE_SIZE_3D
    would be uploaded as a (1, H, W) texture. napari refuses to
    downsample multiscale data and raises out of its set_data callback,
    which leaves the volume node on an empty placeholder texture and
    every later draw floods the log with GL errors.
    """
    viewer = make_napari_viewer()
    base = np.zeros((2976, 7200), dtype=np.uint8)
    levels = [
        da.from_array(base, chunks=(1024, 1024)),
        da.from_array(base[::2, ::2], chunks=(1024, 1024)),
    ]
    layer = add_progressive_loading_image(levels, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)

    monkeypatch.setattr(
        'napari._vispy.utils.gl.get_max_texture_sizes',
        lambda: (16384, 2048),
    )
    level = int(layer.data_level)
    level_shape = np.take(
        np.asarray(layer.level_shapes[level]),
        list(layer._slice_input.displayed),
    )
    displayed = list(layer._slice_input.displayed)
    full = np.zeros((2, layer.ndim), dtype=int)
    full[1, displayed] = level_shape - 1
    layer.corner_pixels = full

    clamped = loader._clamp_corners_to_axis_limit(
        level, displayed, level_shape
    )

    assert clamped
    span = (
        layer.corner_pixels[1, displayed]
        - layer.corner_pixels[0, displayed]
        + 1
    )
    assert span.max() <= 2048, span
    # axes already within the limit keep their full extent
    assert span[0] == min(level_shape[0], 2048)
    # and the crop stays inside the level
    assert np.all(layer.corner_pixels[0, displayed] >= 0)
    assert np.all(layer.corner_pixels[1, displayed] < level_shape)

    loader.close()
    qtbot.wait(100)


def test_uint16_3d_tile_extent_uses_two_bytes_per_voxel(
    qtbot,
    make_napari_viewer,
):
    """uint16 3D textures use 2 bytes/voxel (r16) instead of 4 bytes/voxel."""
    from napari.layers._scalar_field.scalar_field import (
        _texture_dtype_itemsize_3d,
    )

    assert _texture_dtype_itemsize_3d(np.uint8) == 1
    assert _texture_dtype_itemsize_3d(np.uint16) == 2
    assert _texture_dtype_itemsize_3d(np.float32) == 4

    budget = 8 * 64 * 64 * 2
    u16_base = da.zeros((8, 256, 256), chunks=(4, 16, 16), dtype=np.uint16)
    f32_base = da.zeros((8, 256, 256), chunks=(4, 16, 16), dtype=np.float32)
    viewer = make_napari_viewer(ndisplay=3)
    u16_layer = add_progressive_loading_image(
        [u16_base, u16_base[:, ::2, ::2]],
        viewer=viewer,
        tile_max_bytes_3d=budget,
        interval_max_bytes=budget,
    )
    f32_layer = add_progressive_loading_image(
        [f32_base, f32_base[:, ::2, ::2]],
        viewer=viewer,
        tile_max_bytes_3d=budget,
        interval_max_bytes=budget,
    )
    u16_loader = u16_layer.metadata['progressive_loader']
    f32_loader = f32_layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, u16_loader)
    _wait_for_idle_loader(qtbot, f32_loader)

    u16_extent = u16_loader._level_tile_extent_3d(0, [0, 1, 2])
    f32_extent = f32_loader._level_tile_extent_3d(0, [0, 1, 2])
    assert int(np.prod(u16_extent)) == 8 * 64 * 64
    assert int(np.prod(u16_extent)) > int(np.prod(f32_extent))

    u16_loader.close()
    f32_loader.close()
    qtbot.wait(100)


def test_camera_pan_and_rotate_events_do_not_extend_level_switch_quiet_window(
    qtbot,
    make_napari_viewer,
    multiscale_3d_arrays,
):
    """Same-level camera drag events use debounce without the 500ms zoom delay."""
    from types import SimpleNamespace

    viewer = make_napari_viewer(ndisplay=3)
    layer = add_progressive_loading_image(multiscale_3d_arrays, viewer=viewer)
    loader = layer.metadata['progressive_loader']
    _wait_for_idle_loader(qtbot, loader)
    loader._level_switch_quiet_until = 0.0

    for event_type in ('mouse_press', 'center', 'angles'):
        loader._on_interaction(SimpleNamespace(type=event_type))
        assert loader._level_switch_quiet_until == 0.0

    loader._on_interaction(SimpleNamespace(type='zoom'))
    assert loader._level_switch_quiet_until > 0.0

    loader._debounce_timer.stop()
    loader.close()
    qtbot.wait(100)


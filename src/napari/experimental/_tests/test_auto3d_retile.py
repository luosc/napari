@pytest.fixture
def transaction(monkeypatch):
    """Use real tile geometry, with allocation/presentation recorded in order."""
    from napari._vispy.utils import gl

    monkeypatch.setattr(gl, 'get_max_texture_sizes', lambda: (32768, 16384))
    base = np.zeros((8, 256, 256), dtype=np.uint8)
    arrays = [base, base[:, ::2, ::2]]
    layer = Image(arrays, multiscale=True)
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    layer._data_level = layer._locked_data_level = 0
    layer._max_tile_extent_3d = 128
    layer._tile_max_bytes_3d = 8 * 64 * 64
    layer._interval_max_bytes_3d = 8 * 64 * 64
    layer._tile_margin_3d = 1.0
    state = SimpleNamespace(
        bbox=np.array([[0, 32, 32], [8, 64, 96]]),
        target=0,
        busy=False,
        claim=True,
        calls=[],
    )
    layer.corner_pixels = layer._corners_for_locked_level(
        0, [0, 1, 2], state.bbox
    )
    state.old_corners = layer.corner_pixels.copy()

    class Buffer:
        def prepare_progressive_reshape(self, fallback, target):
            state.calls.append(('prepare', layer.corner_pixels.copy()))
            state.fallback = fallback
            state.target_descriptor = target
            return True

        def start_progressive_reshape(self, shape, dtype, clim=None):
            state.calls.append(('allocate', tuple(shape), np.dtype(dtype)))
            return True

        def hold_presents(self):
            state.calls.append(('hold',))

    loader = ProgressiveLoader.__new__(ProgressiveLoader)
    loader._layer = layer
    loader._viewer = SimpleNamespace(dims=SimpleNamespace(ndisplay=3))
    loader._data = MultiScaleVirtualData(arrays)
    loader._closed = False
    loader._auto_level_3d = True
    loader._user_locked = False
    loader._auto_locked = 0
    loader._pending_auto_level = None
    loader._double_buffer = True
    loader._layer_bbox_provider_3d = weakref.WeakMethod(loader._draw_bbox_level0)
    loader._camera_bbox_level0 = lambda _axes: state.bbox.copy()
    loader._zoom_target_level_3d = lambda: state.target
    loader._cancel_active = lambda: state.calls.append(('cancel',))
    loader._serialize_level_switches = lambda: True
    loader._level_switch_busy = lambda: state.busy
    loader._claim_level_switch = lambda: state.claim
    loader._release_level_switch = lambda: state.calls.append(('release',))
    loader._clear_deferred_tile_updates = lambda: state.calls.append(('clear',))
    loader._release_auto_level = lambda: state.calls.append(('release_auto',))
    loader._level_interval = lambda _level: (
        layer.corner_pixels[0], layer.corner_pixels[1] + 1
    )
    node = SimpleNamespace(_texture=SimpleNamespace(clim=(0, 255)))
    loader._get_display_node = lambda: node
    loader._ensure_dbuf = lambda _node: Buffer()

    def defer(target):
        loader._pending_auto_level = target
        state.calls.append(('defer', target))
        return False

    loader._defer_auto_level = defer
    original_set_interval = loader._data.set_interval

    def set_interval(*args, **kwargs):
        state.calls.append(('interval',))
        original_set_interval(*args, **kwargs)

    monkeypatch.setattr(loader._data, 'set_interval', set_interval)
    monkeypatch.setattr(
        layer, 'refresh',
        lambda **_kwargs: state.calls.append(('refresh', layer.corner_pixels.copy())),
    )
    state.loader = loader
    state.layer = layer
    return state



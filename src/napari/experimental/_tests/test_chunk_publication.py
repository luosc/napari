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



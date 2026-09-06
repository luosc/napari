def _descriptor(origin, shape=(2, 3, 4), scale=(1, 4, 4)):
    return {
        'origin': origin,
        'shape': shape,
        'scale_factor': scale,
        'chunk_shape': (1, 2, 2),
    }



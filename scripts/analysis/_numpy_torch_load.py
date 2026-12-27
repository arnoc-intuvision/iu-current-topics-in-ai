"""Reads a PyTorch checkpoint with numpy only."""

import io, pickle, zipfile, numpy as np

STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
    "CharStorage": np.int8,
    "ShortStorage": np.int16,
}


def load(path):
    """Return the checkpoint with tensors as numpy arrays."""
    archive = zipfile.ZipFile(path)
    root = archive.namelist()[0].split("/")[0]

    class StateDictUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild
            if module == "torch" and name.endswith("Storage"):
                return ("storage", STORAGE_DTYPES[name])
            if module == "collections" and name == "OrderedDict":
                import collections

                return collections.OrderedDict
            return super().find_class(module, name)

        def persistent_load(self, pid):
            _, storage_type, key, _loc, numel = pid
            dtype = storage_type[1] if isinstance(storage_type, tuple) else np.float32
            raw = archive.read(f"{root}/data/{key}")
            return np.frombuffer(raw, dtype=dtype, count=numel).copy()

    def _rebuild(storage, offset, size, stride, *unused):
        values = storage[offset : offset + int(np.prod(size)) if size else None]
        return np.lib.stride_tricks.as_strided(
            values, shape=tuple(size), strides=tuple(s * values.itemsize for s in stride)
        ).copy()

    return StateDictUnpickler(io.BytesIO(archive.read(f"{root}/data.pkl"))).load()

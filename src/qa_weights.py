"""Однократный перенос encoder ruRoBERTa 5192d064 из legacy PyTorch в safetensors."""

import hashlib
import pickle
import shutil
from collections import OrderedDict

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .extractive_qa import REVISION

SHA256 = "291a66f96b85b5bde71c438b32833ec54884bf1d87b216950bbec30b9dcf407d"


def tensor_spec(storage, offset, shape, stride, *_):
    return storage, offset, shape, stride


class MetadataReader(pickle.Unpickler):
    """Только описания тензоров фиксированной ревизии, без импорта из pickle."""

    def find_class(self, module, name):
        return {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): tensor_spec,
            ("torch", "FloatStorage"): "<f4",
            ("torch", "LongStorage"): "<i8",
        }[module, name]

    def persistent_load(self, item):
        kind, dtype, key, _, size, view = item
        if kind != "storage" or view is not None:
            raise ValueError("Неожиданный формат хранилища")
        return key, dtype, size


def read_encoder(stream):
    if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
        raise ValueError("Файл ruRoBERTa не совпадает с закреплённой ревизией")
    stream.seek(0)
    for _ in range(3):
        MetadataReader(stream).load()
    specs = MetadataReader(stream).load()
    order = MetadataReader(stream).load()
    layout = {key: (dtype, size) for (key, dtype, size), *_ in specs.values()}
    arrays = {}
    for key in order:
        dtype, size = layout[key]
        if int.from_bytes(stream.read(8), "little") != size:
            raise ValueError("Некорректная длина массива весов")
        offset = stream.tell()
        arrays[key] = np.memmap(stream, dtype=dtype, mode="r", offset=offset, shape=size)
        stream.seek(offset + arrays[key].nbytes)
    if stream.read(1):
        raise ValueError("Неожиданные данные после весов")

    weights = {}
    for name, ((key, _, _), offset, shape, stride) in specs.items():
        if not name.startswith("roberta.") or name.endswith(".position_ids"):
            continue
        value = arrays[key].reshape(shape)
        if offset or tuple(s // value.itemsize for s in value.strides) != stride:
            raise ValueError(f"Неподдерживаемая раскладка весов {name}")
        weights[name] = value
    if len(weights) != 389:
        raise ValueError("Неполный encoder ruRoBERTa")
    return weights


def prepare_encoder(snapshot, cache):
    folder = cache / REVISION
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "model.safetensors"
    if not target.exists():
        with (snapshot / "pytorch_model.bin").open("rb") as stream:
            weights = read_encoder(stream)
        tmp = target.with_suffix(".partial")
        save_file(weights, tmp, metadata={"format": "pt", "source_sha256": SHA256})
        with safe_open(tmp, framework="numpy") as archive:
            for name, value in weights.items():
                if not np.array_equal(archive.get_tensor(name), value):
                    raise ValueError(f"Ошибка копирования {name}")
        shutil.copyfile(snapshot / "config.json", folder / "config.json")
        tmp.replace(target)
    return folder

"""MXNet RecordIO reader. A record is uint32 magic, uint32 (cflag << 29) | length, then
length payload bytes padded to four; the training payload begins with '<IfQQ' (flag, label,
id, id2), then flag extra float labels, then the encoded image. Row i is line i of train.idx,
whose first column is a shuffled record id and not the row index.
"""

from __future__ import annotations

import os
import struct
import threading

import numpy as np

MAGIC = 0xCED7230A
_IMAGE = struct.Struct("<IfQQ")
_RECORD = struct.Struct("<II")


def load_index(path):
    return np.loadtxt(path, dtype=np.int64, usecols=1, delimiter="\t")


def _read(f, offset, payload=True):
    f.seek(int(offset))
    magic, packed = _RECORD.unpack(f.read(8))
    if magic != MAGIC:
        return None
    if (packed >> 29) & 7:
        raise NotImplementedError("chunked record")
    size = packed & ((1 << 29) - 1)
    if not payload:
        flag, label, _, _ = _IMAGE.unpack(f.read(_IMAGE.size))
        return flag, label, None
    buf = f.read(size)
    flag, label, _, _ = _IMAGE.unpack_from(buf, 0)
    return flag, label, buf[_IMAGE.size + 4 * flag:]


def _decode(buf):
    import cv2
    bgr = cv2.imdecode(np.frombuffer(bytes(buf), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("could not decode image")
    return bgr[:, :, ::-1].copy()


def labels(root):
    """A header record comes first and per-identity index records after the images. Both
    carry a non-zero flag, leaving the image records."""
    offsets = load_index(os.path.join(root, "train.idx"))
    with open(os.path.join(root, "train.rec"), "rb") as f:
        out = [int(rec[1]) for rec in (_read(f, o, payload=False) for o in offsets)
               if rec is not None and rec[0] == 0]
    return np.asarray(out, dtype=np.int64)


class RecReader:
    """Random access into train.rec by row index. The handle is per thread: a shared one
    seeks and then reads, so two threads return well-formed records belonging to the wrong
    rows, which no exception reports."""

    def __init__(self, path, offsets):
        self.path = path
        self.offsets = offsets
        self._local = threading.local()

    def __len__(self):
        return len(self.offsets)

    def _handle(self):
        f = getattr(self._local, "f", None)
        if f is None:
            f = self._local.f = open(self.path, "rb")
        return f

    def raw(self, i):
        rec = _read(self._handle(), self.offsets[i])
        if rec is None:
            raise ValueError(f"row {i}: bad magic")
        return rec[1], rec[2]

    def image(self, i):
        return _decode(self.raw(i)[1])


def load_verification_set(path):
    """Images two per pair and one label per pair. Written under python 2, so latin1."""
    import pickle
    with open(path, "rb") as f:
        try:
            images, same = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            images, same = pickle.load(f, encoding="bytes")
    return images, np.asarray(same, dtype=bool)


def decode_image(buf):
    return _decode(buf)

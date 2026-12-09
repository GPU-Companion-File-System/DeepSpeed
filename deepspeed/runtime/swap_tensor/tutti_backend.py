# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Tutti backend for the ZeRO-3 partitioned parameter swapper.

This module exposes :class:`TuttiHandle`, an object with the same call surface
as the GeminiFS pybind handle so ``partitioned_param_swapper.py`` can drive
either backend through one code path:

    get_file_size() / get_block_size() / get_alignment()
    new_pinned_device_tensor() / free_pinned_device_tensor()
    pin_device_tensor() / unpin_device_tensor()
    get_geminifs_gpu_file() / put_geminifs_gpu_file()
    read() / write()
    close_geminifs()

The C ABI lives in ``tutti_ds/`` at the repository root and is loaded through
ctypes, which keeps the Tutti CUDA build independent of the PyTorch extension
ABI.

Differences from GeminiFS that this handle hides:

* Tutti targets are opened by ``file://`` URI, so a swap "path" is a real file
  under the swap directory.  Files are created once, zero-filled (Tutti's
  resolver rejects ext4 unwritten extents) and kept across runs.
* Tutti completion is polled through the runtime, not through the CUDA stream
  alone.  ``synchronize()`` must be called (in addition to stream-synchronizing)
  before a buffer is handed to compute or reused.
* Subtensors are slices of a registered allocation, so a write/read resolves
  ``data_ptr`` to (registration token, offset) before submitting.

Environment:
    DS_USE_TUTTI=1
    TUTTI_DS_LIB           default <repo>/tutti_ds/build/libtutti_ds.so
    TUTTI_SSNVME_PATH      default /dev/ssnvme0
    TUTTI_PCI_BDF          required
    TUTTI_BACKING_DEVICE   required, e.g. /dev/snvme0n1
    TUTTI_NAMESPACE_ID     default 1
    TUTTI_BLOCK_SIZE       default 4096
    TUTTI_NUM_QUEUES       default 32
    TUTTI_MAX_IN_FLIGHT    default 0 (Tutti default)
"""

import bisect
import ctypes
import os
import threading

from deepspeed.utils.logging import logger

TUTTI_FILE_BYTES = 64 * 1024 * 1024
TUTTI_PAGE_BYTES = 64 * 1024
TUTTI_IO_TIMEOUT_MS = 60000


def tutti_enabled():
    return os.environ.get("DS_USE_TUTTI", "0") == "1"


def _repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def _default_lib_path():
    return os.path.join(_repo_root(), "tutti_ds", "build", "libtutti_ds.so")


_LIB = None
_LIB_LOCK = threading.Lock()


def _load_lib():
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        path = os.environ.get("TUTTI_DS_LIB", _default_lib_path())
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Tutti bridge library not found at {path}. Build tutti_ds/ or set TUTTI_DS_LIB.")
        lib = ctypes.CDLL(path)
        lib.tds_create.restype = ctypes.c_void_p
        lib.tds_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.tds_destroy.restype = None
        lib.tds_destroy.argtypes = [ctypes.c_void_p]
        lib.tds_open_file.restype = ctypes.c_int64
        lib.tds_open_file.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.tds_close_file.restype = ctypes.c_int
        lib.tds_close_file.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p, ctypes.c_size_t]
        lib.tds_register_memory.restype = ctypes.c_int64
        lib.tds_register_memory.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.tds_unregister_memory.restype = ctypes.c_int
        lib.tds_unregister_memory.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p, ctypes.c_size_t
        ]
        for name in ("tds_write", "tds_read"):
            fn = getattr(lib, name)
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_int64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32,
                ctypes.c_char_p, ctypes.c_size_t
            ]
        lib.tds_wait_all.restype = ctypes.c_int
        lib.tds_wait_all.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        lib.tds_pending.restype = ctypes.c_int64
        lib.tds_pending.argtypes = [ctypes.c_void_p]
        _LIB = lib
        return lib


class TuttiHandle:
    """GeminiFS-handle-compatible front end for the Tutti storage runtime."""

    def __init__(self, config_path=None, file_size=TUTTI_FILE_BYTES, block_size=TUTTI_PAGE_BYTES,
                 nr_files=1024, swap_dir=None, device_id=0):
        del config_path, nr_files  # accepted for call-site compatibility
        self._lib = _load_lib()
        self.file_size = int(file_size)
        self.block_size = int(block_size)
        self.swap_dir = swap_dir or os.environ.get("TUTTI_SWAP_DIR")
        if not self.swap_dir:
            raise ValueError("TuttiHandle requires swap_dir or TUTTI_SWAP_DIR")
        os.makedirs(self.swap_dir, exist_ok=True)

        ssnvme = os.environ.get("TUTTI_SSNVME_PATH", "/dev/ssnvme0")
        pci = os.environ.get("TUTTI_PCI_BDF", "")
        backing = os.environ.get("TUTTI_BACKING_DEVICE", "")
        if not pci or not backing:
            raise ValueError("TUTTI_PCI_BDF and TUTTI_BACKING_DEVICE must be set for the Tutti backend")
        ns_id = int(os.environ.get("TUTTI_NAMESPACE_ID", "1"))
        blk = int(os.environ.get("TUTTI_BLOCK_SIZE", "4096"))
        queues = int(os.environ.get("TUTTI_NUM_QUEUES", "32"))
        max_in_flight = int(os.environ.get("TUTTI_MAX_IN_FLIGHT", "0"))

        err = ctypes.create_string_buffer(1024)
        self._rt = self._lib.tds_create(ssnvme.encode(), pci.encode(), backing.encode(), int(device_id),
                                        ns_id, blk, queues, 0, max_in_flight, 16, err,
                                        ctypes.sizeof(err))
        if not self._rt:
            raise RuntimeError(f"Tutti tds_create failed: {err.value.decode(errors='replace')}")

        self._lock = threading.Lock()
        self._next_file = 0
        self._file_tokens = {}  # path -> token
        self._mem = {}          # data_ptr -> (token, nbytes)
        self._mem_bases = []    # sorted list of registered base pointers
        self._closed = False
        logger.info("Tutti backend ready (ssnvme=%s pci=%s backing=%s swap_dir=%s)", ssnvme, pci, backing,
                    self.swap_dir)

    # ---- GeminiFS handle surface ----

    def get_file_size(self):
        return self.file_size

    def get_block_size(self):
        return self.block_size

    def get_alignment(self):
        return TUTTI_PAGE_BYTES

    def _err(self, action, err):
        message = err.value.decode(errors="replace")
        raise RuntimeError(f"Tutti {action} failed: {message}")

    def new_pinned_device_tensor(self, num_elem, example_tensor):
        import torch
        tensor = torch.empty(num_elem, dtype=example_tensor.dtype, device=example_tensor.device)
        if not self.pin_device_tensor(tensor):
            raise RuntimeError("Tutti failed to register a swap tensor")
        return tensor

    def free_pinned_device_tensor(self, tensor):
        return self.unpin_device_tensor(tensor)

    def pin_device_tensor(self, tensor):
        if not tensor.is_cuda:
            return False
        with self._lock:
            if self._closed:
                return False
            err = ctypes.create_string_buffer(1024)
            token = self._lib.tds_register_memory(self._rt, ctypes.c_void_p(tensor.data_ptr()),
                                                  int(tensor.nbytes), err, ctypes.sizeof(err))
            if token < 0:
                logger.error("Tutti register_memory failed: %s", err.value.decode(errors="replace"))
                return False
            self._mem[tensor.data_ptr()] = (token, int(tensor.nbytes))
            bisect.insort(self._mem_bases, tensor.data_ptr())
            return True

    def unpin_device_tensor(self, tensor):
        with self._lock:
            entry = self._mem.pop(tensor.data_ptr(), None)
            if entry is None:
                return True
            idx = bisect.bisect_left(self._mem_bases, tensor.data_ptr())
            if idx < len(self._mem_bases) and self._mem_bases[idx] == tensor.data_ptr():
                del self._mem_bases[idx]
            err = ctypes.create_string_buffer(1024)
            rc = self._lib.tds_unregister_memory(self._rt, entry[0], err, ctypes.sizeof(err))
            if rc != 0:
                logger.error("Tutti unregister_memory failed: %s", err.value.decode(errors="replace"))
                return False
            return True

    def get_geminifs_gpu_file(self, device_id):
        """Allocate one swap file on the Tutti-managed filesystem."""
        with self._lock:
            if self._closed:
                return False, None
            # File names are deterministic (allocation order), so a later run
            # with the same shape reuses them instead of paying the zero-fill
            # cost again.  Swap directories are per-rank, so ranks never share
            # a name.
            path = os.path.join(self.swap_dir, f"tds_{self._next_file:09d}.swap")
            self._next_file += 1
            err = ctypes.create_string_buffer(1024)
            token = self._lib.tds_open_file(self._rt, path.encode(), self.file_size, err,
                                            ctypes.sizeof(err))
            if token < 0:
                logger.error("Tutti open_file(%s) failed: %s", path, err.value.decode(errors="replace"))
                return False, None
            self._file_tokens[path] = token
            return True, path

    def put_geminifs_gpu_file(self, device_id, file_id):
        with self._lock:
            token = self._file_tokens.pop(file_id, None)
            if token is None:
                return True
            err = ctypes.create_string_buffer(1024)
            rc = self._lib.tds_close_file(self._rt, token, err, ctypes.sizeof(err))
            if rc != 0:
                logger.error("Tutti close_file(%s) failed: %s", file_id, err.value.decode(errors="replace"))
                return False
            return True

    def _resolve(self, ptr, nbytes):
        idx = bisect.bisect_right(self._mem_bases, ptr) - 1
        if idx < 0:
            raise RuntimeError(f"Tutti buffer at {hex(ptr)} is not registered")
        base = self._mem_bases[idx]
        token, size = self._mem[base]
        if ptr + nbytes > base + size:
            raise RuntimeError(f"Tutti buffer [{hex(ptr)}, +{nbytes}) escapes registration at {hex(base)}")
        return token, ptr - base

    def _transfer(self, buffer, file_id, file_offset, stream_id, read):
        with self._lock:
            if self._closed:
                return False
            token, offset = self._resolve(buffer.data_ptr(), buffer.numel() * buffer.element_size())
            file_token = self._file_tokens.get(file_id)
            if file_token is None:
                raise RuntimeError(f"Tutti swap file {file_id} is not open")
            nbytes = int(buffer.numel() * buffer.element_size())
            err = ctypes.create_string_buffer(1024)
            fn = self._lib.tds_read if read else self._lib.tds_write
            rc = fn(self._rt, token, offset, file_token, int(file_offset), nbytes,
                    ctypes.c_void_p(int(stream_id)), TUTTI_IO_TIMEOUT_MS, err, ctypes.sizeof(err))
            if rc != 0:
                logger.error("Tutti %s(%s) at offset %d failed: %s", "read" if read else "write", file_id,
                             file_offset, err.value.decode(errors="replace"))
                return False
            return True

    def read(self, buffer, gpu_file_id, validate=False, file_offset=0, stream_id=0):
        return self._transfer(buffer, gpu_file_id, file_offset, stream_id, read=True)

    def write(self, buffer, gpu_file_id, validate=False, file_offset=0, stream_id=0):
        return self._transfer(buffer, gpu_file_id, file_offset, stream_id, read=False)

    def synchronize(self):
        """Blocks until every submitted Tutti request is terminal."""
        with self._lock:
            if self._closed:
                return
            err = ctypes.create_string_buffer(1024)
            rc = self._lib.tds_wait_all(self._rt, TUTTI_IO_TIMEOUT_MS, err, ctypes.sizeof(err))
            if rc != 0:
                raise RuntimeError(f"Tutti wait_all failed: {err.value.decode(errors='replace')}")

    def pending(self):
        with self._lock:
            if self._closed:
                return 0
            return int(self._lib.tds_pending(self._rt))

    def close_geminifs(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for path, token in list(self._file_tokens.items()):
                err = ctypes.create_string_buffer(1024)
                self._lib.tds_close_file(self._rt, token, err, ctypes.sizeof(err))
            self._file_tokens.clear()
            for base, (token, _) in list(self._mem.items()):
                err = ctypes.create_string_buffer(1024)
                self._lib.tds_unregister_memory(self._rt, token, err, ctypes.sizeof(err))
            self._mem.clear()
            self._mem_bases.clear()
            self._lib.tds_destroy(self._rt)
            self._rt = None

# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Functionality of swapping tensors to/from (NVMe) storage devices.
"""

import os
import shutil
import time
from enum import Enum
import torch
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import AsyncIOBuilder
from deepspeed.ops.op_builder import GDSBuilder
from deepspeed.ops.op_builder import GeminiFSBuilder
from .constants import *
from .utils import swap_in_tensors, swap_out_tensors, MIN_AIO_BYTES, AIO_ALIGNED_BYTES, print_object, SwapBufferPool, SwapSliceBufferManager

from deepspeed.utils.logging import logger

DEFAULT_GEMINIFS_CONFIG_PATH = "/home/ckr/LoRA-DeepSpeed/Geminifs/sys_config.ini"


def get_geminifs_config_path():
    return os.environ.get("GEMINIFS_CONFIG_PATH", DEFAULT_GEMINIFS_CONFIG_PATH)


def geminifs_enabled():
    return os.environ.get("DS_USE_GEMINIFS", "0") == "1"


def geminifs_numeric_debug_enabled():
    return os.environ.get("DS_GEMINIFS_NUMERIC_DEBUG", "0") == "1"


def geminifs_block_debug_enabled():
    return os.environ.get("DS_GEMINIFS_BLOCK_DEBUG", "0") == "1"


def geminifs_debug_param_ids():
    raw = os.environ.get("DS_GEMINIFS_DEBUG_PARAM_IDS", "").strip()
    if not raw:
        return None
    return {int(part) for part in raw.split(",") if part.strip()}


def geminifs_visibility_fence_enabled():
    return os.environ.get("DS_GEMINIFS_VISIBILITY_FENCE", "0") != "0"


def geminifs_visibility_fence_enabled_for(tag):
    if not geminifs_visibility_fence_enabled():
        return False
    if "swap_in" in tag:
        return os.environ.get("DS_GEMINIFS_SWAP_IN_VISIBILITY_FENCE", "1") != "0"
    if "swap_out" in tag or "partitioned" in tag:
        return os.environ.get("DS_GEMINIFS_SWAP_OUT_VISIBILITY_FENCE", "1") != "0"
    return True


def geminifs_visibility_fence_mode():
    return os.environ.get("DS_GEMINIFS_VISIBILITY_FENCE_MODE", "full").lower()


def geminifs_visibility_sample_stride():
    return max(1, int(os.environ.get("DS_GEMINIFS_VISIBILITY_SAMPLE_STRIDE", str(1024 * 1024))))


def geminifs_device_sync_after_io_enabled():
    return os.environ.get("DS_GEMINIFS_DEVICE_SYNC_AFTER_IO", "0") != "0"


def geminifs_sync_before_write_submit_enabled():
    return os.environ.get("DS_GEMINIFS_SYNC_BEFORE_WRITE_SUBMIT", "0") != "0"


def geminifs_perf_debug_enabled():
    return os.environ.get("DS_GEMINIFS_PERF_DEBUG", "0") == "1"


def geminifs_fresh_swap_in_buffer_enabled():
    return os.environ.get("DS_GEMINIFS_FRESH_SWAP_IN_BUFFER", "0") == "1"


def geminifs_pin_swap_slices_enabled():
    return os.environ.get("DS_GEMINIFS_PIN_SWAP_SLICES", "0") == "1"


def geminifs_perf_log_every():
    return max(1, int(os.environ.get("DS_GEMINIFS_PERF_LOG_EVERY", "50")))


_geminifs_perf_stats = {}


def record_geminifs_perf(name, elapsed, numel=0):
    if not geminifs_perf_debug_enabled():
        return
    count, total, total_numel = _geminifs_perf_stats.get(name, (0, 0.0, 0))
    count += 1
    total += elapsed
    total_numel += int(numel)
    _geminifs_perf_stats[name] = (count, total, total_numel)
    if count % geminifs_perf_log_every() == 0:
        logger.info(
            f"GeminiFS perf {name}: count={count}, total={total:.3f}s, "
            f"avg={total / count:.6f}s, total_numel={total_numel}"
        )


def fence_geminifs_tensor_visibility(tensors, tag="visibility_fence"):
    if not geminifs_visibility_fence_enabled_for(tag):
        return
    mode = geminifs_visibility_fence_mode()
    with torch.no_grad():
        for tensor in tensors:
            if tensor is None or tensor.numel() == 0:
                continue
            start = time.perf_counter()
            # GeminiFS launches device-side NVMe kernels outside the usual PyTorch
            # allocator/stream ownership. Mirror the synchronization effect of
            # numeric debug checks without emitting per-tensor logs.
            detached = tensor.detach()
            if mode == "sync":
                pass
            elif mode == "sample":
                stride = geminifs_visibility_sample_stride()
                sample = detached.reshape(-1)[::stride]
                if sample.is_floating_point():
                    torch.isfinite(sample).sum().item()
                else:
                    sample.sum().item()
            elif mode == "full":
                if detached.is_floating_point():
                    torch.isfinite(detached).sum().item()
                else:
                    detached.sum().item()
            else:
                raise ValueError(
                    "DS_GEMINIFS_VISIBILITY_FENCE_MODE must be one of: full, sample, sync"
                )
            if tensor.is_cuda:
                torch.cuda.synchronize(tensor.device)
            record_geminifs_perf(tag, time.perf_counter() - start, tensor.numel())


def log_geminifs_tensor_stats(tag, param, tensor):
    if not geminifs_numeric_debug_enabled() or not tensor.is_floating_point():
        return
    param_id = getattr(param, 'ds_id', None)
    debug_ids = geminifs_debug_param_ids()
    if debug_ids is not None and param_id not in debug_ids:
        return
    with torch.no_grad():
        sample = tensor.detach()
        finite = torch.isfinite(sample)
        finite_count = finite.sum().item()
        nan_count = torch.isnan(sample).sum().item()
        if finite_count:
            finite_vals = sample[finite]
            min_val = finite_vals.min().item()
            max_val = finite_vals.max().item()
        else:
            min_val = float("nan")
            max_val = float("nan")
        if finite_count != sample.numel() or abs(max_val) > 100 or abs(min_val) > 100:
            message = (
                f"GeminiFS numeric debug {tag}: param={param_id} "
                f"shape={tuple(sample.shape)} dtype={sample.dtype} device={sample.device} "
                f"finite={finite_count}/{sample.numel()} nan={nan_count} min={min_val:.4g} max={max_val:.4g}"
            )
            if geminifs_block_debug_enabled():
                flat = sample.reshape(-1)
                bad = (~finite.reshape(-1)) | (flat.abs() > 100)
                if bad.any().item():
                    first_bad = bad.nonzero(as_tuple=False).flatten()[0].item()
                    elem_size = max(1, flat.element_size())
                    block_elems = max(1, int(os.environ.get("DS_GEMINIFS_DEBUG_BLOCK_SIZE", str(1024 * 1024))) // elem_size)
                    block_id = first_bad // block_elems
                    fd_count = max(1, int(os.environ.get("DS_GEMINIFS_DEBUG_FD_COUNT", "2")))
                    value = flat[first_bad].float().item()
                    message += (
                        f" first_bad_elem={first_bad} block={block_id} "
                        f"elem_in_block={first_bad % block_elems} fd_idx={block_id % fd_count} "
                        f"value={value:.8g}"
                    )
            logger.warning(message)


def print_rank_0(message, debug=False, force=False):
    if dist.get_rank() == 0 and (debug or force):
        print(message)


# added for geminifs_swap_in/out_tensors debug
def print_geminifs(message, debug=False, force=False):
    if debug or force:
        print(message)


def synchronize_geminifs_device(tensors):
    """GeminiFS I/O is not fully covered by PyTorch stream tracking."""
    if not geminifs_device_sync_after_io_enabled():
        return
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            start = time.perf_counter()
            torch.cuda.synchronize(tensor.device)
            record_geminifs_perf("device_synchronize", time.perf_counter() - start)
            return

def geminifs_swap_in_tensors(swapper, tensor_buffers, swap_paths):
    start = time.perf_counter()
    total_numel = sum(buffer.numel() for buffer in tensor_buffers)
    stream = swapper.geminifs_streams.get("read", None)
    if stream is None:
        stream = torch.cuda.Stream()
        swapper.geminifs_streams["read"] = stream
    if tensor_buffers:
        stream.wait_stream(torch.cuda.current_stream(tensor_buffers[0].device))
    for i, (buffer, path) in enumerate(zip(tensor_buffers, swap_paths)):
        print_geminifs(f"GeminiFS: swap in tensors[{i}], buffer size: {buffer.size()}, path: {path}")
        files_list = swapper.geminifs_first_id_to_fds[path]
        assert len(files_list) > 0, f"GeminiFS: No files allocated for path {path}"
        
        if len(files_list) == 1:
            assert swapper.aio_read_handle.read(buffer, files_list[0], False, 0, stream.cuda_stream), \
                "GeminiFS: read failed for path {path}"
        else:
            offset = 0
            for file_id in files_list:
                cur_length = min(buffer.numel() - offset, swapper.aio_read_handle.get_file_size() // swapper.swap_element_size)
                cur_buffer = buffer.narrow(0, offset, cur_length)
                # logger.warning(f"GeminiFS: reading file_id {file_id} into buffer of size {cur_buffer.size()} at offset {offset}")
                assert swapper.aio_read_handle.read(cur_buffer, file_id, False, 0, stream.cuda_stream), \
                    "GeminiFS: read failed for path {path}"
                offset += cur_buffer.numel()
    record_geminifs_perf("swap_in_submit", time.perf_counter() - start, total_numel)


def geminifs_swap_out_tensors(swapper, tensor_buffers, swap_paths):
    start = time.perf_counter()
    total_numel = sum(buffer.numel() for buffer in tensor_buffers)
    stream = swapper.geminifs_streams.get("write", None)
    if stream is None:
        stream = torch.cuda.Stream()
        swapper.geminifs_streams["write"] = stream
    if tensor_buffers and geminifs_sync_before_write_submit_enabled():
        torch.cuda.synchronize(tensor_buffers[0].device)
    if tensor_buffers:
        stream.wait_stream(torch.cuda.current_stream(tensor_buffers[0].device))
    logger.debug(f"GeminiFS: Starting swap out tensors, number of tensors: {len(tensor_buffers)}")
    for i, (buffer, path) in enumerate(zip(tensor_buffers, swap_paths)):
        print_geminifs(f"GeminiFS: swap out tensors[{i}], buffer size: {buffer.size()}, path: {path}")
        files_list = swapper.geminifs_first_id_to_fds[path]
        assert len(files_list) > 0, f"GeminiFS: No files allocated for path {path}"
        if len(files_list) == 1:
            assert swapper.aio_write_handle.write(buffer, files_list[0], False, 0, stream.cuda_stream), \
                "GeminiFS: write failed for path {path}"
        else:
            offset = 0
            for file_id in files_list:
                cur_length = min(buffer.numel() - offset, swapper.aio_write_handle.get_file_size() // swapper.swap_element_size)
                cur_buffer = buffer.narrow(0, offset, cur_length)
                # logger.warning(f"GeminiFS: writing file_id {file_id} into buffer of size {cur_buffer.size()} at offset {offset}")
                assert swapper.aio_write_handle.write(cur_buffer, file_id, False, 0, stream.cuda_stream), \
                    "GeminiFS: write failed for path {path}"
                offset += cur_buffer.numel()
    record_geminifs_perf("swap_out_submit", time.perf_counter() - start, total_numel)


def verify_geminifs_swap_out_tensors(swapper, params, tensor_buffers, swap_paths):
    if not geminifs_block_debug_enabled():
        return
    debug_ids = geminifs_debug_param_ids()
    if debug_ids is None:
        return
    write_stream = swapper.geminifs_streams.get("write", None)
    if write_stream is not None:
        write_stream.synchronize()
    stream = swapper.geminifs_streams.get("read_verify", None)
    if stream is None:
        stream = torch.cuda.Stream()
        swapper.geminifs_streams["read_verify"] = stream
    elem_per_file = swapper.aio_read_handle.get_file_size() // swapper.swap_element_size
    block_elems = max(1, int(os.environ.get("DS_GEMINIFS_DEBUG_BLOCK_SIZE", str(1024 * 1024))) //
                      max(1, swapper.swap_element_size))
    fd_count = max(1, int(os.environ.get("DS_GEMINIFS_DEBUG_FD_COUNT", "2")))

    for param, tensor, path in zip(params, tensor_buffers, swap_paths):
        param_id = getattr(param, "ds_id", None)
        if param_id not in debug_ids:
            continue
        compare_numel = swapper.param_id_to_numel.get(param_id, tensor.numel())
        verify_buffer = torch.empty_like(tensor)
        swapper.aio_read_handle.pin_device_tensor(verify_buffer)
        try:
            files_list = swapper.geminifs_first_id_to_fds[path]
            offset = 0
            for file_id in files_list:
                cur_length = min(verify_buffer.numel() - offset, elem_per_file)
                cur_buffer = verify_buffer.narrow(0, offset, cur_length)
                assert swapper.aio_read_handle.read(cur_buffer, file_id, False, 0, stream.cuda_stream), \
                    f"GeminiFS verify read failed for path {path}"
                offset += cur_buffer.numel()
                if offset >= verify_buffer.numel():
                    break
            stream.synchronize()
            expected = tensor.narrow(0, 0, compare_numel).detach()
            actual = verify_buffer.narrow(0, 0, compare_numel).detach()
            expected_f = expected.float()
            actual_f = actual.float()
            diff = (actual_f - expected_f).abs()
            bad = diff.ne(0) | ~torch.isfinite(actual_f)
            if bad.any().item():
                first_bad = bad.reshape(-1).nonzero(as_tuple=False).flatten()[0].item()
                logger.warning(
                    f"GeminiFS swap_out verify mismatch: param={param_id} path={path} files={files_list} "
                    f"first_bad_elem={first_bad} block={first_bad // block_elems} "
                    f"elem_in_block={first_bad % block_elems} fd_idx={(first_bad // block_elems) % fd_count} "
                    f"actual={actual_f.reshape(-1)[first_bad].item():.8g} "
                    f"expected={expected_f.reshape(-1)[first_bad].item():.8g} "
                    f"max_diff={diff.max().item():.8g}"
                )
            else:
                logger.warning(
                    f"GeminiFS swap_out verify ok: param={param_id} path={path} files={files_list} "
                    f"numel={compare_numel}"
                )
        finally:
            swapper.aio_read_handle.unpin_device_tensor(verify_buffer)

def geminifs_allocate_swap_files(swapper, tensor_size, device_id):
    gpu_file_ids = []
    file_size = swapper.aio_read_handle.get_file_size()
    nr_files = (tensor_size + file_size - 1) // file_size
    for _ in range(nr_files):
        ok, gpu_file_id = swapper.aio_read_handle.get_geminifs_gpu_file(device_id)
        assert ok, "GeminiFS: Failed to get GeminiFS GPU file"
        gpu_file_ids.append(gpu_file_id)
    logger.debug(f"GeminiFS: allocated {nr_files} files for tensor size {tensor_size} on device {device_id}")
    for gpu_file_id in gpu_file_ids:
        logger.debug(f"GeminiFS: allocated gpu file id {gpu_file_id}")
    return gpu_file_ids

class PartitionedParamStatus(Enum):
    # Partitioned parameters are present and ready for use
    AVAILABLE = 1

    # partitioned params are in some non-memory device
    NOT_AVAILABLE = 2

    # partitioned params are being read from some non-memory device.
    INFLIGHT = 3


class AsyncPartitionedParameterSwapper(object):

    def __init__(self, ds_config, model_dtype):

        self.dtype = model_dtype

        #set swap buffers, create aio handles
        self._configure_aio(ds_config)

        #mapping from param id to path
        self.id_to_path = {}

        #mapping from pram_id to buffer id
        self.param_id_to_buffer_id = {}

        # mapping from param_id to swap buffer
        self.param_id_to_swap_buffer = {}

        #number of elements in the param
        self.param_id_to_numel = {}

        self.pending_writes = 0
        self.pending_reads = 0

        #keep track of async swap in params and buffers
        self.inflight_params = []
        self.inflight_swap_in_buffers = []
        self.inflight_numel = 0
        self.inflight_param_events = {}

        #keep track of available params
        self.available_params = set()
        self.available_numel = 0

        # for swapping out from partitioned fp32 params
        self.partitioned_swap_buffer = None
        self.partitioned_swap_pool = None

        self.invalid_buffer = torch.tensor(1).half()

        if dist.get_rank() == 0:
            exclude_list = ['aio_read_handle', 'aio_write_handle', 'buffers', 'geminifs_streams', 'geminifs_id_to_fd']
            print_object(obj=self, name='AsyncPartitionedParameterSwapper', exclude_list=exclude_list)

    def available_swap_in_buffers(self):
        if self.use_geminifs and self.buffer_manager is not None:
            free_elements = self.buffer_manager.get_total_free_bytes()
            if free_elements > self.numel_alignment and self.aligned_elements_per_buffer > 0:
                return max(1, free_elements // self.aligned_elements_per_buffer)
            return 0
        return len(self.available_buffer_ids)

    def _configure_aio(self, ds_config):
        self.swap_config = ds_config.zero_config.offload_param
        torch_dtype_string = str(self.dtype).split(".")[1]
        self.swap_folder = os.path.join(self.swap_config.nvme_path, 'zero_stage_3', f'{torch_dtype_string}params',
                                        f'rank{dist.get_rank()}')
        shutil.rmtree(self.swap_folder, ignore_errors=True)
        os.makedirs(self.swap_folder, exist_ok=True)

        self.swap_element_size = torch.tensor([], dtype=self.dtype).element_size()

        self.aio_config = ds_config.aio_config

        self.use_gds = self.aio_config[AIO_USE_GDS]

        self.use_geminifs = geminifs_enabled()
        if self.use_geminifs:
            logger.info("Using GeminiFS swap path for ZeRO-3 parameter offload")
        self.buffer_manager = None


        if self.use_geminifs:
            logger.info("Using GeminiFS for class AsyncPartitionedParameterSwapper")
            self.aio_handle = GeminiFSBuilder().load(verbose=False).geminifs_handle
            self.geminifs_streams = {"read": None, "write": None}
            self.geminifs_id_to_fd = {}
            self.geminifs_first_id_to_fds = {}
        elif self.use_gds:
            self.aio_handle = GDSBuilder().load(verbose=False).gds_handle
        else:
            self.aio_handle =  AsyncIOBuilder().load(verbose=False).aio_handle

        # Read/Write alignment for each thread during Intra-request parallelism
        self.min_aio_bytes = max(MIN_AIO_BYTES, self.aio_config[AIO_BLOCK_SIZE])
        if self.use_geminifs:
            # TODO: bad practice
            self.aligned_bytes = self.aio_config[AIO_BLOCK_SIZE]
        else:
            self.aligned_bytes = AIO_ALIGNED_BYTES * self.aio_config[AIO_INTRA_OP_PARALLELISM]
        self.numel_alignment = self.aligned_bytes // self.swap_element_size

        self.elements_per_buffer = self.swap_config.buffer_size
        self.aligned_elements_per_buffer = self._io_aligned_numel(self.elements_per_buffer)
        self.param_buffer_count = self.swap_config.buffer_count

        self.available_buffer_ids = [i for i in range(self.param_buffer_count)] if not self.use_geminifs else []
        self.reserved_buffer_ids = []

        if self.use_geminifs:
            geminifs_config_path = get_geminifs_config_path()
            logger.info(
                f"GeminiFS: config_path: {geminifs_config_path}, block_size: {self.aio_config[AIO_BLOCK_SIZE]}, nr_files: 1024"
            )
            self.aio_read_handle = self.aio_handle(config_path=geminifs_config_path,
                                                   file_size = 64 * 1024 * 1024,
                                                    block_size=self.aio_config[AIO_BLOCK_SIZE],
                                                    nr_files=1024)

            self.aio_write_handle = self.aio_read_handle
            logger.info(f"GeminiFS: aio_read_handle initialized")
        else:
            self.aio_read_handle = self.aio_handle(block_size=self.aio_config[AIO_BLOCK_SIZE],
                                                queue_depth=self.aio_config[AIO_QUEUE_DEPTH],
                                                single_submit=self.aio_config[AIO_SINGLE_SUBMIT],
                                                overlap_events=self.aio_config[AIO_OVERLAP_EVENTS],
                                                intra_op_parallelism=self.aio_config[AIO_INTRA_OP_PARALLELISM])

            self.aio_write_handle = self.aio_handle(block_size=self.aio_config[AIO_BLOCK_SIZE],
                                                    queue_depth=self.aio_config[AIO_QUEUE_DEPTH],
                                                    single_submit=self.aio_config[AIO_SINGLE_SUBMIT],
                                                    overlap_events=self.aio_config[AIO_OVERLAP_EVENTS],
                                                    intra_op_parallelism=self.aio_config[AIO_INTRA_OP_PARALLELISM])

        buffer_device = get_accelerator().device_name() if (self.use_gds or self.use_geminifs) else "cpu"
        self.buffers = torch.empty(int(self.aligned_elements_per_buffer * self.param_buffer_count),
                                   dtype=self.dtype,
                                   device=buffer_device,
                                   requires_grad=False)

        if self.use_geminifs and geminifs_pin_swap_slices_enabled():
            self.buffer_manager = SwapSliceBufferManager(self.buffers, aligned_size=self.aio_config[AIO_BLOCK_SIZE], verbose=False)
            logger.info("initialized SwapSliceBufferManager for GeminiFS swapper with per-slice registration")
        elif self.use_gds or self.use_geminifs:
            self.aio_read_handle.pin_device_tensor(self.buffers)
            self.buffer_manager = SwapSliceBufferManager(self.buffers, aligned_size=self.aio_config[AIO_BLOCK_SIZE], verbose=False)
            logger.info("initialized SwapSliceBufferManager for GeminiFS swapper")
        else:
            self.buffers = get_accelerator().pin_memory(self.buffers, align_bytes=0)
        logger.info(f"Pinned buffers initialized, from {hex(self.buffers.data_ptr())} to {hex(self.buffers.data_ptr() + self.buffers.nbytes)}")

        self.swap_out_params = []

    #Check if partitioned param or numel in a tensor is swappable or not
    def swappable_tensor(self, param=None, numel=None):
        if param is not None:
            assert numel is None, "Both parma and numel cannot be provided"
            numel = param.ds_tensor.ds_numel
        if numel is not None:
            return self.min_aio_bytes <= numel * self.swap_element_size
        assert False, "Either param or numel must be provided"

    def get_path(self, param, must_exist=False):
        if self.use_geminifs:
            paths = self._get_geminifs_swap_paths([param], must_exist=must_exist)
        else:
            paths = self._get_swap_paths([param], must_exist=must_exist)
        return paths[0]

    def _get_geminifs_swap_paths(self, params, must_exist=False):
        # TODO For multipile GPU, device index need to be checked
        paths = []
        for param in params:
            param_id = param.ds_id
            device_id = param.ds_tensor.device.index

            # check if cached
            if param_id in self.geminifs_id_to_fd.keys():
                cached_device_id, gpu_file_id = self.geminifs_id_to_fd[param_id]
                # assert cached_device_id == device_id, f"Cached device id {cached_device_id} does not match device id {device_id} for param {param_id}"
            else:
                assert not must_exist, f"Path for param id {param_id} does not exist"
                # ok, gpu_file_id = self.aio_read_handle.get_geminifs_gpu_file(device_id)
                gpu_file_ids = geminifs_allocate_swap_files(self, param.ds_tensor.ds_numel * self.swap_element_size, device_id)
                gpu_file_id = gpu_file_ids[0]
                self.geminifs_first_id_to_fds[gpu_file_id] = gpu_file_ids
                self.geminifs_id_to_fd[param_id] = (device_id, gpu_file_id)
                debug_ids = geminifs_debug_param_ids()
                if geminifs_block_debug_enabled() and debug_ids is not None and param_id in debug_ids:
                    logger.warning(
                        f"GeminiFS debug map param={param_id} device={device_id} "
                        f"first_file={gpu_file_id} files={gpu_file_ids}"
                    )
            paths.append(gpu_file_id)
        # logger.info(f"GeminiFS: swap id, path pair: ({param_id}, {gpu_file_id})")
        return paths

    def _get_swap_paths(self, params, must_exist=False):
        paths = []
        for param in params:
            param_id = param.ds_id
            if param_id in self.id_to_path.keys():
                param_path = self.id_to_path[param_id]
            else:
                assert not must_exist, f"Path for param id {param_id} does not exist"
                param_path = os.path.join(self.swap_folder, f'{param_id}_param.tensor.swp')

                self.id_to_path[param_id] = param_path
            paths.append(param_path)

        return paths

    def _get_swap_buffers(self, params):
        buffers = []
        for param in params:
            param_id = param.ds_id
            assert param_id in self.param_id_to_swap_buffer.keys(), \
            f'param {param_id} has not been assigned a swap buffer'
            buffers.append(self.param_id_to_swap_buffer[param_id])

        return buffers

    def _track_numel(self, params):
        for param in params:
            assert param.ds_tensor is not None, "Partitioned tensor is None"
            self.param_id_to_numel[param.ds_id] = param.ds_tensor.ds_numel

    def _allocate_and_return_buffers_for_swap_in(self, params):
        compute_buffers = []
        swap_buffers = []

        for param in params:
            param_id = param.ds_id
            assert param_id in self.param_id_to_numel.keys(), f" Number of elements in param {param_id} is unknown"
            assert param_id not in self.param_id_to_buffer_id.keys(
            ), f"param {param_id} already assigned swap buffer id {self.param_id_to_buffer_id[param_id]}"
            assert param_id not in self.param_id_to_swap_buffer.keys(
            ), f"param {param_id} has already been assigned a swap buffer"

            aligned_swap_numel = self._io_aligned_numel(self.param_id_to_numel[param_id])
            buffer_id = None
            swap_buffer = None
            if self.use_geminifs and geminifs_fresh_swap_in_buffer_enabled():
                buffer_id = -param_id - 1
                self.param_id_to_buffer_id[param_id] = buffer_id
                swap_buffer = torch.empty(aligned_swap_numel,
                                          device=get_accelerator().device_name(),
                                          dtype=self.dtype,
                                          requires_grad=False)
                self.aio_read_handle.pin_device_tensor(swap_buffer)
            elif self.use_geminifs and self.buffer_manager is not None:
                buffer_id = self.buffer_manager.get_buffer_id(aligned_swap_numel)
                assert buffer_id is not None, f"Not enough swap buffers to allocate for param {param_id} of numel = {self.param_id_to_numel[param_id]}"
                self.param_id_to_buffer_id[param_id] = buffer_id
                swap_buffer = self.buffer_manager.get(buffer_id)
                if geminifs_pin_swap_slices_enabled():
                    assert self.aio_read_handle.pin_device_tensor(swap_buffer), \
                        f"GeminiFS: failed to register swap slice for param {param_id}"
            else:
                buffer_id = self.available_buffer_ids.pop()
                self.param_id_to_buffer_id[param_id] = buffer_id
                swap_buffer = self.buffers.narrow(0, int(buffer_id * self.aligned_elements_per_buffer), aligned_swap_numel)
            print_rank_0(f"param {param.ds_id} is assigned swap in buffer id {buffer_id}  ")
            self.param_id_to_swap_buffer[param_id] = swap_buffer

            assert swap_buffer is not None, f"Swap buffer is None for param {param_id}"
            compute_buffer = swap_buffer.narrow(0, 0, self.param_id_to_numel[param_id])
            compute_buffers.append(compute_buffer)
            swap_buffers.append(swap_buffer)

        logger.debug(f"!!!!!!!!!!!!!! Swapper buffer is consumed, current buffer size is {len(self.available_buffer_ids)} !!!!!!!!!!!!!!!!!!!!!!!")
        return compute_buffers, swap_buffers

    #waits for inflight nvme write to complete
    def synchronize_writes(self):
        if self.pending_writes == 0:
            return
        if self.use_geminifs:
            self.geminifs_streams["write"].synchronize()
            synchronize_geminifs_device(self._get_swap_buffers(self.swap_out_params))
        else:
            assert self.pending_writes == self.aio_write_handle.wait()

        self.pending_writes = 0
        self.remove_partition_and_release_buffers(self.swap_out_params)
        self.swap_out_params = []

    def get_swap_in_event(self, param_id):
        """Return the CUDA event for a specific inflight param, or None."""
        return self.inflight_param_events.get(param_id, None)

    def synchronize_param_reads(self, target_params):
        """Wait for specific params' reads to complete, leaving others inflight."""
        if not target_params:
            return

        target_ids = set(p.ds_id for p in target_params)

        cur_stream = torch.cuda.current_stream()
        for param in target_params:
            event = self.inflight_param_events.get(param.ds_id)
            if event is not None:
                cur_stream.wait_event(event)

        completed_params = []
        completed_buffers = []
        remaining_params = []
        remaining_buffers = []
        completed_numel = 0

        for p, buf in zip(self.inflight_params, self.inflight_swap_in_buffers):
            if p.ds_id in target_ids:
                completed_params.append(p)
                completed_buffers.append(buf)
                completed_numel += self.param_id_to_numel.get(p.ds_id, 0)
            else:
                remaining_params.append(p)
                remaining_buffers.append(buf)

        if not completed_params:
            return

        compute_buffers = []
        for param, swap_in_buffer in zip(completed_params, completed_buffers):
            compute_buffers.append(swap_in_buffer.narrow(0, 0, self.param_id_to_numel[param.ds_id]))

        synchronize_geminifs_device(completed_buffers)
        fence_geminifs_tensor_visibility(compute_buffers, tag="swap_in_visibility_fence")

        for param, swap_in_buffer in zip(completed_params, completed_buffers):
            param_id = param.ds_id
            compute_buffer = swap_in_buffer.narrow(0, 0, self.param_id_to_numel[param_id])
            param.ds_tensor.data = compute_buffer.data
            param.ds_tensor.status = PartitionedParamStatus.AVAILABLE
            log_geminifs_tensor_stats("after_swap_in", param, compute_buffer)
            self.inflight_param_events.pop(param_id, None)

        self.available_params.update([p.ds_id for p in completed_params])
        self.available_numel += completed_numel
        self.pending_reads -= len(completed_params)

        self.inflight_params = remaining_params
        self.inflight_swap_in_buffers = remaining_buffers
        self.inflight_numel -= completed_numel

    #waits for inflight nvme reads to complete
    def synchronize_reads(self):
        if self.pending_reads == 0:
            return

        if self.use_geminifs:
            self.geminifs_streams["read"].synchronize()
            synchronize_geminifs_device(self.inflight_swap_in_buffers)
        else:
            assert self.pending_reads == self.aio_read_handle.wait()

        self.pending_reads = 0

        compute_buffers = []
        for param, swap_in_buffer in zip(self.inflight_params, self.inflight_swap_in_buffers):
            compute_buffers.append(swap_in_buffer.narrow(0, 0, self.param_id_to_numel[param.ds_id]))
        fence_geminifs_tensor_visibility(compute_buffers, tag="swap_in_visibility_fence")

        for param, swap_in_buffer in zip(self.inflight_params, self.inflight_swap_in_buffers):
            param_id = param.ds_id
            compute_buffer = swap_in_buffer.narrow(0, 0, self.param_id_to_numel[param_id])
            param.ds_tensor.data = compute_buffer.data
            param.ds_tensor.status = PartitionedParamStatus.AVAILABLE
            log_geminifs_tensor_stats("after_swap_in", param, compute_buffer)

        self.available_params.update([param.ds_id for param in self.inflight_params])
        self.available_numel += self.inflight_numel

        self.inflight_params = []
        self.inflight_swap_in_buffers = []
        self.inflight_numel = 0
        self.inflight_param_events.clear()

    #Removes the memory assignment and releases the buffers
    #Should only be executed after swapping out the tensors
    def remove_partition_and_release_buffers(self, params):
        for param in params:
            param_id = param.ds_id

            if param_id in self.param_id_to_buffer_id.keys():

                buffer_id = self.param_id_to_buffer_id[param_id]

                assert buffer_id is not None, "Missing buffer id for releasing"

                if self.use_geminifs and buffer_id < 0:
                    self.aio_read_handle.unpin_device_tensor(self.param_id_to_swap_buffer[param_id])
                elif self.use_geminifs and geminifs_pin_swap_slices_enabled():
                    self.aio_read_handle.unpin_device_tensor(self.param_id_to_swap_buffer[param_id])
                    self.buffer_manager.put(buffer_id)
                elif self.use_geminifs and self.buffer_manager is not None:
                    self.buffer_manager.put(buffer_id)
                else:
                    self.available_buffer_ids.append(buffer_id)
                del self.param_id_to_buffer_id[param_id]
                del self.param_id_to_swap_buffer[param_id]
                print_rank_0(f"param {param.ds_id} releases buffer id {buffer_id}  ")

                if param_id in self.available_params:
                    self.available_params.remove(param_id)
                    self.available_numel -= self.param_id_to_numel[param_id]

            param.ds_tensor.data = self.invalid_buffer.data
            param.ds_tensor.status = PartitionedParamStatus.NOT_AVAILABLE
        logger.debug(f"!!!!!!!!!!!!!! Swapper buffer is back, current buffer size is {len(self.available_buffer_ids)} !!!!!!!!!!!!!!!!!!!!!!!")

    #writes from in memory to nvme. Does not release the buffers
    def _swap_out(self, params, async_op=True):

        if self.use_geminifs:
            swap_out_paths = self._get_geminifs_swap_paths(params)
            logger.debug(f"GeminiFS: swap out paths {swap_out_paths}")
        else:
            swap_out_paths = self._get_swap_paths(params)

        swap_out_params = self._get_swap_buffers(params)
        self._track_numel(params)
        compute_tensors = [tensor.narrow(0, 0, self.param_id_to_numel[param.ds_id]) for param, tensor in zip(params, swap_out_params)]
        if self.use_geminifs:
            fence_geminifs_tensor_visibility(compute_tensors, tag="swap_out_visibility_fence")
        for param, tensor in zip(params, swap_out_params):
            log_geminifs_tensor_stats("before_swap_out", param, tensor.narrow(0, 0, self.param_id_to_numel[param.ds_id]))

        if self.use_geminifs:
            geminifs_swap_out_tensors(self, swap_out_params, swap_out_paths)
            verify_geminifs_swap_out_tensors(self, params, swap_out_params, swap_out_paths)
        else:
            swap_out_tensors(self.aio_write_handle, swap_out_params, swap_out_paths)

        self.pending_writes += len(swap_out_params)
        self.swap_out_params += params

        if not async_op:
            self.synchronize_writes()

    #blocking swap out followed by releasing the memory buffers
    def swap_out_and_release(self, params, async_op=False, force_buffer_release=False):
        if async_op:
            assert force_buffer_release, "Should not release preallocated buffers without completing the swap out. Set force_buffer_release to True to do it anyways"
        self._swap_out(params, async_op=async_op)

    # book keeping function for inflight swap in
    def _update_inflight_swap_in(self, params, swap_in_buffers, inflight_numel):
        self.inflight_params.extend(params)
        self.inflight_swap_in_buffers.extend(swap_in_buffers)
        self.inflight_numel += inflight_numel

        if self.use_geminifs:
            read_stream = self.geminifs_streams.get("read", None)
            if read_stream is not None:
                event = torch.cuda.Event()
                event.record(read_stream)
                for param in params:
                    self.inflight_param_events[param.ds_id] = event

        for param in params:
            param.ds_tensor.status = PartitionedParamStatus.INFLIGHT

        self.pending_reads += len(params)

    #assigns an in memory buffer and swaps in from nvme
    def swap_in(self, params, async_op=True, swap_in_buffers=None):
        logger.debug(f"+++++++++++++++ len(params) = {len(params)}")

        assert all([param.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE
                    for param in params]), "Some params are already available or in flight"
        if self.use_geminifs:
            swap_in_paths = self._get_geminifs_swap_paths(params)
        else:
            swap_in_paths = self._get_swap_paths(params)

        if swap_in_buffers is None:
            # if len(self.available_buffer_ids) < len(swap_in_paths):
            #     ids = [p.ds_id for p in params]
            #     print_rank_0(
            #         f'Not enough swap in buffers {len(self.available_buffer_ids)} for {len(swap_in_paths)} params, ids = {ids}',
            #         force=True)
            #     print_rank_0(
            #         f'Num inflight: params {len(self.inflight_params)}, buffers {len(self.inflight_swap_in_buffers)}, numel = {self.inflight_numel}',
            #         force=True)
            #     print_rank_0(
            #         f'Num available params: count = {len(self.available_params)}, ids = {self.available_params}, numel = {self.available_numel}',
            #         force=True)

            # assert len(swap_in_paths) <= len(
            #     self.available_buffer_ids
            # ), f"Not enough buffers {len(self.available_buffer_ids)} for swapping {len(swap_in_paths)}"
            compute_buffers, swap_in_buffers = self._allocate_and_return_buffers_for_swap_in(params)
            assert len(swap_in_buffers) == len(params), "Mismatch in number of swap in buffers and paths"
            inflight_numel = sum([t.numel() for t in compute_buffers])
        else:
            inflight_numel = sum([t.numel() for t in swap_in_buffers])

        if self.use_geminifs:
            geminifs_swap_in_tensors(self, swap_in_buffers, swap_in_paths)
        else:
            swap_in_tensors(self.aio_read_handle, swap_in_buffers, swap_in_paths)

        self._update_inflight_swap_in(params, swap_in_buffers, inflight_numel)

        if not async_op:
            self.synchronize_reads()

    # Enables swapping into buffer that is out the control of swapper. This is always synchronous
    def swap_into_buffer(self, param, dest_buffer):
        logger.debug(f"=======================")
        assert param.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE, f"param {param.ds_id} is already available or inflight"

        require_swap_buffer = not (get_accelerator().is_pinned(dest_buffer)
                                   and self._is_io_aligned(dest_buffer.numel()))
        # TODO: add geminifs is_pinned check

        if require_swap_buffer:
            # assert len(self.available_buffer_ids) > 0, f"No buffer available to swap param {param.ds_id}."
            compute_buffers, swap_in_buffers = self._allocate_and_return_buffers_for_swap_in([param])
            inflight_numel = compute_buffers[0].numel()
        else:
            swap_in_buffers = [dest_buffer]
            inflight_numel = dest_buffer.numel()

        if self.use_geminifs:
            swap_in_paths = self._get_geminifs_swap_paths([param])
        else:
            swap_in_paths = self._get_swap_paths([param])

        if self.use_geminifs:
            geminifs_swap_in_tensors(self, swap_in_buffers, swap_in_paths)
        else:
            swap_in_tensors(self.aio_read_handle, swap_in_buffers, swap_in_paths)

        self._update_inflight_swap_in([param], swap_in_buffers, inflight_numel)
        self.synchronize_reads()

        if require_swap_buffer:
            dest_buffer.data.copy_(param.ds_tensor.data)
            # Release swap buffer memory assignment. Note, this will mark the parameter not available.
            self.remove_partition_and_release_buffers([param])

    def _get_buffer_geminifs(self, param, numel):
        param_id = param.ds_id

        assert self.buffer_manager is not None, "Buffer manager is not initialized for GeminiFS swapper"

        aligned_swap_numel = self._io_aligned_numel(numel)
        buffer_id = self.buffer_manager.get_buffer_id(aligned_swap_numel)
        assert buffer_id is not None, f"Not enough swap buffers to allocate for fp16 param {param_id} of numel = {numel}"

        self.param_id_to_numel[param_id] = numel
        self.param_id_to_buffer_id[param_id] = buffer_id
        swap_buffer = self.buffer_manager.get(buffer_id)
        if geminifs_pin_swap_slices_enabled():
            assert self.aio_read_handle.pin_device_tensor(swap_buffer), \
                f"GeminiFS: failed to register fp16 swap slice for param {param_id}"

        self.param_id_to_swap_buffer[param_id] = swap_buffer
        compute_buffer = swap_buffer.narrow(0, 0, self.param_id_to_numel[param_id])
        print_rank_0(f"param {param.ds_id} is assigned swap in buffer id {buffer_id}")

        logger.debug(f"!!!!!!!!!!!!!! Swapper buffer is consumed, current buffer size is {len(self.available_buffer_ids)} !!!!!!!!!!!!!!!!!!!!!!!")

        return compute_buffer

    #assign a buffer to a param and return the buffer
    def get_buffer(self, param, numel):
        param_id = param.ds_id

        if self.use_geminifs:
            return self._get_buffer_geminifs(param, numel)

        assert self.available_swap_in_buffers(
        ) > 0, f"No swap buffers to allocate for fp16 param {param_id} of numel = {numel}"
        assert numel <= self.elements_per_buffer, f"More elements {numel} than buffer size {self.elements_per_buffer}"

        self.param_id_to_numel[param_id] = numel
        buffer_id = self.available_buffer_ids.pop()
        self.param_id_to_buffer_id[param_id] = buffer_id
        aligned_swap_numel = self._io_aligned_numel(self.param_id_to_numel[param_id])
        swap_buffer = self.buffers.narrow(0, int(buffer_id * self.aligned_elements_per_buffer), aligned_swap_numel)

        self.param_id_to_swap_buffer[param_id] = swap_buffer
        compute_buffer = swap_buffer.narrow(0, 0, self.param_id_to_numel[param_id])
        print_rank_0(f"param {param.ds_id} is assigned swap in buffer id {buffer_id}")
        
        logger.debug(f"!!!!!!!!!!!!!! Swapper buffer is consumed, current buffer size is {len(self.available_buffer_ids)} !!!!!!!!!!!!!!!!!!!!!!!")

        return compute_buffer

    def reserve_available_buffers(self):
        logger.debug(f"!!!!!!!!!!!!!! Swapper buffer is reserved !!!!!!!!!!!!!!!!!!!!!!!")
        buffers = []
        for id in self.available_buffer_ids:
            buffers.append(
                self.buffers.narrow(0, int(id * self.aligned_elements_per_buffer),
                                    int(self.aligned_elements_per_buffer)))
            self.reserved_buffer_ids.append(id)

        self.available_buffer_ids = []
        return buffers

    def release_reserved_buffers(self):
        logger.debug(f"!!!!!!!!!!!!!! Swapper buffer is released !!!!!!!!!!!!!!!!!!!!!!!")
        for id in self.reserved_buffer_ids:
            self.available_buffer_ids.append(id)
        self.reserved_buffer_ids = []

    def _io_aligned_numel(self, numel):
        remainder = numel % self.numel_alignment
        return numel if remainder == 0 else (numel + self.numel_alignment - remainder)

    def _is_io_aligned(self, numel):
        return (numel % self.numel_alignment) == 0

    def reserve_partitioned_swap_space(self, partition_num_elems):
        # TODO: need to add multi-GPU support
        # logger.debug("!!!!!!!!!!!!!! Look at me, i'm callllllllled !!!!!!!!!!!!!!!!!!!!!!!")
        if self.use_geminifs:
            logger.debug(f"Before reserve_partitioned_swap_space, current wrapper buffer size is {len(self.available_buffer_ids)}")
        aligned_numel = sum([self._io_aligned_numel(numel) for numel in partition_num_elems])
        # logger.debug(f"Debug set: cuda device is set to true")
        if self.use_geminifs:
            # TODO: try to use buffer_manager to allocate partitioned swap buffer
            self.partitioned_swap_buffer = torch.zeros(aligned_numel,
                                                        device="cuda",
                                                        dtype=self.dtype)
            self.aio_read_handle.pin_device_tensor(self.partitioned_swap_buffer)

        else:
            self.partitioned_swap_buffer = get_accelerator().pin_memory(torch.zeros(aligned_numel,
                                                                                    device="cpu",
                                                                                    dtype=self.dtype),
                                                                        align_bytes=0)

        self.partitioned_swap_pool = SwapBufferPool([self.partitioned_swap_buffer], use_geminifs=self.use_geminifs)
        # logger.error(f"Debug set: use_geminifs is set to True")
        # self.partitioned_swap_pool = SwapBufferPool([self.partitioned_swap_buffer], use_geminifs=True)

        if self.use_geminifs:
            logger.debug(f"After reserve_partitioned_swap_space, current wrapper buffer size is {len(self.available_buffer_ids)}")

    def swap_out_partitioned_params(self, dst_fp16_params, src_fp32_params):
        # logger.debug("!!!!!!!!!!!!!! Look at me, i'm callllllllled !!!!!!!!!!!!!!!!!!!!!!!")
        logger.debug(f"Before swap_out_partitioned_params, current wrapper buffer size is {len(self.available_buffer_ids)}")
        assert self.partitioned_swap_buffer is not None, 'partitioned swap buffers for fp16 params not initialized'
        assert self.partitioned_swap_pool is not None, 'partitioned swap pool for fp16 params not initialized'
        assert len(dst_fp16_params) == len(src_fp32_params), \
        f'mismatch in number of fp16 params {len(dst_fp16_params)} and fp32 params {len(src_fp32_params)}'

        if self.use_geminifs:
            fp16_swap_paths = self._get_geminifs_swap_paths(dst_fp16_params, must_exist=True)
        else:
            fp16_swap_paths = self._get_swap_paths(dst_fp16_params, must_exist=True)

        self.synchronize_writes()
        self.partitioned_swap_pool.reset()
        for i, fp32_tensor in enumerate(src_fp32_params):
            logger.debug(f"Debug: insert tensor {i} into partitioned swap pool, tensor is located in {fp32_tensor.device}")
            if self.use_geminifs:
                fence_geminifs_tensor_visibility([fp32_tensor], tag="partitioned_src_fp32_fence")
            log_geminifs_tensor_stats("before_partitioned_swap_out_src_fp32", dst_fp16_params[i], fp32_tensor)
            swap_tensor, _ = self.partitioned_swap_pool.insert_tensor(fp32_tensor, fp16_swap_paths[i],
                                                                      self._io_aligned_numel(fp32_tensor.numel()))
            assert swap_tensor is not None
            if self.use_geminifs:
                fence_geminifs_tensor_visibility([swap_tensor.narrow(0, 0, fp32_tensor.numel())],
                                                 tag="partitioned_bf16_fence")
            log_geminifs_tensor_stats("before_partitioned_swap_out_bf16", dst_fp16_params[i], swap_tensor.narrow(0, 0, fp32_tensor.numel()))
            dst_fp16_params[i].ds_tensor.status = PartitionedParamStatus.AVAILABLE

        if self.use_geminifs:
            async_op = False
            # function to perform pool.swap_out
            swap_tensors = []
            swap_paths = []
            for buffer in self.partitioned_swap_pool._get_used_buffers():
                swap_tensors += buffer.get_swap_tensors()
                swap_paths += buffer.get_swap_paths()
            assert all([p is not None for p in swap_paths])

            fence_geminifs_tensor_visibility(swap_tensors, tag="partitioned_swap_tensors_fence")
            geminifs_swap_out_tensors(self, swap_tensors, swap_paths)

            if not async_op:
                write_stream = self.geminifs_streams.get("write", None)
                if write_stream is not None:
                    write_stream.synchronize()
                synchronize_geminifs_device(swap_tensors)

        else:
            self.partitioned_swap_pool.swap_out(self.aio_write_handle)

        for param in dst_fp16_params:
            param.ds_tensor.status = PartitionedParamStatus.NOT_AVAILABLE

        logger.debug(f"After swap_out_partitioned_params, current wrapper buffer size is {len(self.available_buffer_ids)}")

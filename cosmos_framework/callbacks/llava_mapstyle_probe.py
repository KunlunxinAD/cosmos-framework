# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Opt-in acceptance instrumentation for the pure-DP LLaVA recipe."""

import hashlib
import json
import time

import torch

from cosmos_framework.utils import log
from cosmos_framework.utils.callback import Callback


class LLaVAMapstyleProbe(Callback):
    def __init__(
        self,
        enabled=False,
        trace_batches=False,
        module_nvtx=False,
        module_nvtx_sync=False,
    ):
        super().__init__()
        self.enabled = enabled
        self.trace_batches = trace_batches
        self.module_nvtx = module_nvtx
        self.module_nvtx_sync = module_nvtx_sync
        self._wait = 0.0
        self._samples = 0
        self._time = None
        self._save_seconds = 0.0
        self._module_handles = []

    def _register_module_nvtx(self, model):
        """Mark the coarse Qwen3-VL modules so XPUTX can attribute their time."""
        sync = self.module_nvtx_sync

        def _pre(_module, _args, name):
            if sync:
                torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(name)

        def _post(_module, _args, _output, name):
            if sync:
                torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()

        seen = set()
        for name, module in model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in {"visual", "language_model", "lm_head"}:
                key = leaf
            else:
                continue
            if key in seen:
                continue
            seen.add(key)
            log.info(f"LLaVAMapstyleProbe: module NVTX {key} <- {name}")
            self._module_handles.append(module.register_forward_pre_hook(lambda m, a, n=key: _pre(m, a, n)))
            self._module_handles.append(module.register_forward_hook(lambda m, a, o, n=key: _post(m, a, o, n)))
        log.info(f"LLaVAMapstyleProbe: module NVTX for {sorted(seen)} (sync={sync})")

    def on_train_start(self, model, iteration=0):
        if self.enabled:
            torch.cuda.reset_peak_memory_stats()
        if self.enabled and self.module_nvtx:
            self._register_module_nvtx(model)

    def on_train_end(self, model, iteration=0):
        for handle in self._module_handles:
            handle.remove()
        self._module_handles = []

    def on_before_dataloading(self, iteration=0):
        if self.enabled:
            self._fetch_start = time.monotonic()
            if self._time is None:
                self._time = self._fetch_start

    def on_after_dataloading(self, iteration=0):
        if self.enabled:
            self._wait += time.monotonic() - self._fetch_start

    def on_training_step_batch_end(self, model, data_batch, output_batch, loss, iteration=0):
        if not self.enabled:
            return
        self._samples += data_batch["input_ids"].shape[0]
        if self.trace_batches:
            digest = hashlib.sha256()
            for name in ("input_ids", "labels", "attention_mask", "pixel_values", "image_grid_thw"):
                value = data_batch.get(name)
                if value is not None:
                    value = value.detach().cpu().contiguous()
                    digest.update(repr((name, value.dtype, value.shape)).encode())
                    digest.update(value.view(torch.uint8).numpy().tobytes())
            record = {key: data_batch[key].tolist() for key in ("sample_worker_id", "sample_epoch", "sample_index")}
            record.update(rank=torch.distributed.get_rank(), step=iteration + 1, batch_sha256=digest.hexdigest())
            log.info("LLAVA_BATCH " + json.dumps(record), rank0_only=False)

    def on_save_checkpoint_start(self, model, iteration=0):
        if self.enabled:
            self._save_start = time.monotonic()

    def on_save_checkpoint_end(self, model, iteration=0):
        if self.enabled:
            self._save_seconds += time.monotonic() - self._save_start

    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration=0):
        if not self.enabled:
            return
        loss_value = loss.detach().item()
        next_lr = float(self.trainer.optimizer.optimizers[0].param_groups[0]["lr"])
        now = time.monotonic()
        record = {
            "rank": torch.distributed.get_rank(),
            "step": iteration,
            "loss": loss_value,
            "next_lr": next_lr,
            "samples": self._samples,
            "step_seconds": now - self._time - self._save_seconds,
            "data_seconds": self._wait,
            "save_seconds": self._save_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        if self.trace_batches:
            # Sample local master parameters and Adam moments without gathering
            # full FSDP tensors or changing the optimizer's state.
            optim = self.trainer.optimizer.optimizers[0]
            params = [param for group in optim.param_groups for param in group["params"]]
            summary = []
            for index in sorted({0, len(params) // 2, len(params) - 1}):
                param = params[index]
                for key, value in {"param": param, **optim.state[param]}.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    local = value.to_local() if hasattr(value, "to_local") else value
                    summary.append([index, key, local.detach().reshape(-1)[:8].float().cpu().tolist()])
            record["state_samples"] = summary
        log.info("LLAVA_STEP " + json.dumps(record, allow_nan=False), rank0_only=False)
        self._wait = self._samples = self._save_seconds = 0
        self._time = now

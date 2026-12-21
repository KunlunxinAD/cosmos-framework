# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Native Wan 2.2 video autoencoder math, mechanically extracted for inference.

The original tokenizer implementation remains unchanged. Weight loading and
inference normalization live in cosmos_framework.inference.codecs.wan.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from cosmos_framework.data.generator.processors.image_resize import get_vision_data_resolution
from cosmos_framework.runtime.logging import log

# For sequential decoding, CACHE_T is the number of frames to cache.
CACHE_T = 2


def _contiguous_clone(t: torch.Tensor, memory_format: torch.memory_format = torch.contiguous_format) -> torch.Tensor:
    """Return a contiguous copy of *t* using exactly one allocation.

    When *t* is already contiguous, ``.contiguous()`` would be a no-op that
    returns the *same* tensor (sharing storage), so we need ``.clone()``.
    When *t* is non-contiguous, ``.contiguous()`` already allocates a fresh
    tensor with independent storage — no extra ``.clone()`` needed.
    """
    if t.is_contiguous(memory_format=memory_format):
        return t.clone(memory_format=memory_format)  # same shape as t
    return t.contiguous(memory_format=memory_format)  # same shape as t


def _update_cache_and_apply(
    x: torch.Tensor,
    layer: "CausalConv3d",
    feat_cache: list,
    feat_idx: list[int],
) -> torch.Tensor:
    """Apply a CausalConv3d with temporal cache management.

    Saves the last CACHE_T frames of ``x`` as the new cache entry and,
    when the current chunk has fewer than 2 frames, prepends the last
    cached frame so the cache always spans 2 frames.

    Note that feat_idx is a list with a single element, which stores
    the index of the current CausalConv3d layer. List is used here so
    feat_idx can be mutated in place, and the caller can pass in a reference
    to the list.
    """
    idx = feat_idx[0]
    cache_x = _contiguous_clone(x[:, :, -CACHE_T:, :, :], layer.cache_memory_format)  # [B,C,<=2,H,W]
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        cache_x = torch.cat(
            [
                feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                cache_x,
            ],
            dim=2,
        )  # [B,C,2,H,W]
        cache_x = cache_x.contiguous(memory_format=layer.cache_memory_format)  # [B,C,2,H,W]
    x = layer(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


# Minimum innermost-row size (bytes) for CausalConv3d's single-pass padding path.
# The fused path writes the feature cache into a strided slice of the padded buffer, so
# its efficiency is set by the length of the innermost contiguous run (W * itemsize), not
# by the tensor's size. Measured(fp16, cache_t=2, ~19 MB each so size is held constant):
# W=46 +66%, W=92 +59%, W=184 -20%, W=368 -65% against cat-then-pad -- and at W=46 the fused
# path stays slower all the way up to 115 MB, confirming the row length is what matters.
# 320 B sits between the W=92 loss and the W=184 win, so the two outermost encoder
# stages (W=368, 184 at 480p) take it and the downsampled tail does not.
_FUSED_PAD_MIN_ROW_BYTES = 320

# ``F.normalize(x, dim)`` is ``x / x.norm(2, dim, keepdim=True).clamp_min(eps).expand_as(x)``, and
# RMS_norm then multiplies the result by a python float and by ``gamma`` -- three full-volume passes
# over the largest tensors in a training step, one of which is a divide.
#
# A divide is not priced like a multiply here. On the outermost encoder stage's
# [2, 160, 24, 272, 368] fp16 tensor (1.47 GB), per wan2pt2_vae_norm_bench:
#
#     x / denom.expand_as(x)   9.62 ms      <- what F.normalize does
#     x / denom  (broadcast)  16.35 ms
#     x * inv    (broadcast)   1.93 ms      <- 5.0x the expanded divide
#     x * scalar               1.71 ms
#     x.norm(2, 1, keepdim)    0.88 ms
#
# The broadcast multiply lands within 12% of a scalar multiply, so carrying a ``[.., 1, ..]`` operand
# costs almost nothing; the divide is the whole story.
#
# So keep the reciprocal on the norm, which has one channel instead of ``dim`` of them, and fold the
# constant ``self.scale`` into it there. The full-volume tensor then sees two multiplies where it saw
# a divide plus two multiplies: 2.59x on the whole expression, -659 ms on the profiled step chain.
# Same math in a different association order, so the latents move by fp16 rounding only -- 1.7e-3
# relative L2 through a whole Encoder3d forward, and neither arm is closer to a float64 reference than
# the other (5.27e-4 against 5.66e-4). ``COSMOS_FUSED_VAE_NORM=0`` restores the F.normalize expression
# -- that is the baseline arm of a numerical A/B.
_NORMALIZE_EPS = 1e-12  # torch.nn.functional.normalize's default
_FUSED_VAE_NORM: bool | None = None


def _fused_vae_norm_enabled() -> bool:
    """Whether :class:`RMS_norm` takes the reciprocal-multiply path. Read once per process."""
    global _FUSED_VAE_NORM
    if _FUSED_VAE_NORM is None:
        _FUSED_VAE_NORM = os.environ.get("COSMOS_FUSED_VAE_NORM", "0").strip().lower() not in {"0", "false", "no"}
    return _FUSED_VAE_NORM


# The encoder stores conv weights, causal caches and chunk tensors channel-adjacent
# (``channels_last_3d``) by default -- the layout its modules, the AOT artifacts and the cost model
# were all built around. On P800 XPU the conv kernels prefer standard NCDHW instead: a same-session
# 8-card GA=1 A/B of the LIBERO-10 nano recipe measured the encode group at 3.724 -> 3.124 s
# (-16.1%) and the whole optimizer step at 19.671 -> 19.226 s (-2.26%), peak allocated unchanged
# (50.11 -> 50.07 GiB). The two arms are different storage for the same values, so latents move by
# fp16 rounding only -- 4.6e-4 relative L2 and 5.9e-3 max absolute over a batched 17-frame encode.
# The gain is backend-specific, so it is opt-in: ``COSMOS_VAE_ENCODER_NCDHW=1`` selects NCDHW and
# anything else keeps channels-last. Only the encoder is affected; ``decode`` keeps its own
# channels-last storage either way.
_VAE_ENCODER_NCDHW: bool | None = None


def _vae_encoder_ncdhw_enabled() -> bool:
    """Whether the encoder runs in standard NCDHW storage instead of channels-last. Read once per process."""
    global _VAE_ENCODER_NCDHW
    if _VAE_ENCODER_NCDHW is None:
        _VAE_ENCODER_NCDHW = os.environ.get("COSMOS_VAE_ENCODER_NCDHW", "0").strip().lower() not in {
            "0",
            "false",
            "no",
        }
    return _VAE_ENCODER_NCDHW


def _encoder_memory_format() -> torch.memory_format:
    """The 5-D storage layout every encoder chunk tensor -- input, cache, output -- is kept in."""
    return torch.contiguous_format if _vae_encoder_ncdhw_enabled() else torch.channels_last_3d


# P800's conv3d splits the reduction over input channels differently between launches for both
# kernel shapes in this VAE that are 1x1 in H and W: the 1x1x1 residual shortcuts, unstable at
# every size tried, and the (3,1,1) stride-2 temporal downsamples, unstable at 832-wide input and
# stable at 640. One input gives two or three distinct outputs, which is enough to make every
# training step of a run differ. Measured 2026-11-18: 16 repeats of a 160->320 shortcut at
# [1,160,1,44,80] gave 2 distinct results in bf16 (3.9e-3 max absolute) and 3 in fp32 (4.8e-7),
# while conv2d, matmul and F.linear over the same values were bitwise identical over all 16, and a
# 3x3x3 conv3d was too.
#
# A kernel that is 1x1 in H and W is a per-position channel projection of its temporal taps, so the
# same arithmetic is kt linear layers accumulated in fp32 and rounded once, which is what conv3d
# does internally. The result is repeatable but not bitwise equal to conv3d, so it follows torch's
# determinism flag by default; ``COSMOS_VAE_CONV1X1_AS_LINEAR=0``/``1`` forces it off or on.
_VAE_CONV1X1_AS_LINEAR: bool | None = None


def _conv1x1_as_linear_enabled() -> bool:
    """Whether spatially-pointwise convolutions run as linear layers. Read once per process."""
    global _VAE_CONV1X1_AS_LINEAR
    if _VAE_CONV1X1_AS_LINEAR is None:
        override = os.environ.get("COSMOS_VAE_CONV1X1_AS_LINEAR", "").strip().lower()
        if override in {"0", "false", "no"}:
            _VAE_CONV1X1_AS_LINEAR = False
        elif override in {"1", "true", "yes"}:
            _VAE_CONV1X1_AS_LINEAR = True
        else:
            _VAE_CONV1X1_AS_LINEAR = torch.are_deterministic_algorithms_enabled()
    return _VAE_CONV1X1_AS_LINEAR


def _pointwise_conv3d_as_linear(
    x: torch.Tensor,  # [B,C,T,H,W]
    weight: torch.Tensor,  # [out_C,C,kt,1,1]
    bias: torch.Tensor | None,  # [out_C]
    temporal_stride: int,
) -> torch.Tensor:  # [B,out_C,T_out,H,W]
    """conv3d for a kernel that is 1x1 in H and W, as one channel projection per temporal tap.

    Channels-last storage puts the channel dim innermost, which makes the two ``movedim`` calls
    views rather than copies.
    """
    channel_last = x.movedim(1, -1)  # [B,T,H,W,C]
    taps = weight.shape[2]
    if taps == 1:
        return F.linear(channel_last, weight[:, :, 0, 0, 0], bias).movedim(-1, 1)
    out_frames = (x.shape[2] - taps) // temporal_stride + 1
    span = (out_frames - 1) * temporal_stride + 1
    total = None
    for tap in range(taps):
        window = channel_last.narrow(1, tap, span)
        if temporal_stride != 1:
            window = window[:, ::temporal_stride]  # [B,T_out,H,W,C]
        projected = F.linear(window, weight[:, :, tap, 0, 0]).float()  # [B,T_out,H,W,out_C]
        total = projected if total is None else total + projected
    if bias is not None:
        total = total + bias.float()
    return total.to(dtype=x.dtype).movedim(-1, 1)  # [B,out_C,T_out,H,W]


class CausalConv3d(nn.Conv3d):
    """
    Causal 3d convolution.
    """

    cache_memory_format: torch.memory_format = torch.contiguous_format

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)
        # Whether this kernel reads exactly one position in H and W, which is what makes the
        # linear rewrite in ``_conv_forward`` arithmetically equivalent.
        self._spatially_pointwise = (
            tuple(self.kernel_size[1:]) == (1, 1)
            and tuple(self.stride[1:]) == (1, 1)
            and tuple(self.dilation) == (1, 1, 1)
            and self.groups == 1
        )

    def _conv_forward(self, input, weight, bias):  # noqa: A002 -- nn.Conv3d's own parameter name
        """The convolution itself, after ``forward`` has applied padding and any causal cache."""
        if self._spatially_pointwise and _conv1x1_as_linear_enabled():
            out = _pointwise_conv3d_as_linear(input, weight, bias, self.stride[0])
            if self.cache_memory_format == torch.channels_last_3d:
                return out.contiguous(memory_format=torch.channels_last_3d)
            return out.contiguous()
        return super()._conv_forward(input, weight, bias)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:  # x: [B,C,T,H,W]
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            cache_t = cache_x.shape[2]
            front = self._padding[4] - cache_t  # zero frames left in front of the cache
            # ``cat`` then ``pad`` walks the whole [cache, x] volume twice: once to
            # materialize the concatenation and once to read it back into the padded
            # buffer. Padding x with its FULL temporal front instead leaves exactly a
            # zero region where the cache belongs, so writing the cache into that slice
            # gets the same tensor from one pass over x plus one over the cache -- and
            # the cache is 1-2 frames against x's chunk, so it is nearly free. This is
            # the single largest copy site in a training step (~700 copies, ~58G
            # elements per step on the DROID recipe).
            #
            # ``front < 0`` means the cache is longer than the temporal pad, which the
            # original expresses as a negative F.pad that crops into the cache; keep the
            # old path for that, and for autograd, where writing into the padded buffer
            # in place would record a mutation the two-copy version never had.
            fast = (
                front >= 0
                and x.shape[-1] * x.element_size() >= _FUSED_PAD_MIN_ROW_BYTES
                and not (torch.is_grad_enabled() and (x.requires_grad or cache_x.requires_grad))
            )
            if fast and os.environ.get("COSMOS_FUSED_CAUSAL_CONV_PAD", "0").strip().lower() not in {
                "0",
                "false",
                "no",
            }:
                x = F.pad(x, padding)  # [B,C,T_padded,H_padded,W_padded], zeros in front
                h_off, w_off = padding[2], padding[0]
                x[
                    :,
                    :,
                    front : front + cache_t,
                    h_off : h_off + cache_x.shape[3],
                    w_off : w_off + cache_x.shape[4],
                ] = cache_x
                return super().forward(x)  # [B,out_C,T_out,H_out,W_out]
            x = torch.cat([cache_x, x], dim=2)  # [B,C,T+cache_T,H,W]
            padding[4] -= cache_t
        x = F.pad(x, padding)  # [B,C,T_padded,H_padded,W_padded]

        if self.cache_memory_format == torch.channels_last_3d:
            x = x.contiguous(memory_format=torch.channels_last_3d)  # [B,C,T_padded,H_padded,W_padded]
            out = super().forward(x)  # [B,out_C,T_out,H_out,W_out]
            return out.contiguous(memory_format=torch.channels_last_3d)  # [B,out_C,T_out,H_out,W_out]
        return super().forward(x)  # [B,out_C,T_out,H_out,W_out]


class RMS_norm(nn.Module):
    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = 1 if self.channel_first else -1
        if _fused_vae_norm_enabled():
            inv = self.scale / x.norm(2, dim, keepdim=True).clamp_min(_NORMALIZE_EPS)
            return x * inv * self.gamma + self.bias
        return F.normalize(x, dim=dim) * self.scale * self.gamma + self.bias


class Upsample(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [N,C,H,W] -> [N,C,H*2,W*2]
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        if (
            self.mode == "nearest-exact"
            and self.scale_factor == (2.0, 2.0)
            and x.is_contiguous(memory_format=torch.channels_last)
        ):
            # 2x nearest-exact repeats every pixel in a 2x2 block. One broadcast copy writes that in
            # channels-last order; PyTorch's channels-last nearest kernel is slower than its NCHW kernel.
            n, c, h, w = x.shape
            y = x.float().permute(0, 2, 3, 1)[:, :, None, :, None, :]  # [N,H,1,W,1,C]
            y = y.expand(n, h, 2, w, 2, c).contiguous().view(n, h * 2, w * 2, c)  # [N,H*2,W*2,C]
            return y.permute(0, 3, 1, 2).type_as(x)  # [N,C,H*2,W*2]
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    cache_memory_format: torch.memory_format = torch.contiguous_format

    def __init__(self, dim: int, mode: str) -> None:
        assert mode in (
            "none",
            "upsample2d",
            "upsample3d",
            "downsample2d",
            "downsample3d",
        )
        super().__init__()
        self.dim = dim
        self.mode = mode

        # layers
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(
        self, x: torch.Tensor, feat_cache: list[torch.Tensor | None] | None = None, feat_idx: list[int] = [0]
    ) -> torch.Tensor:  # x: [B,C,T,H,W]
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    # First frame: skip time_conv, seed cache with zeros so the next call sees a real tensor
                    feat_cache[idx] = torch.empty(
                        (b, c, CACHE_T, h, w), device=x.device, dtype=x.dtype, memory_format=self.cache_memory_format
                    ).zero_()  # [B,C,2,H,W]
                    feat_idx[0] += 1
                else:
                    cache_x = _contiguous_clone(x[:, :, -CACHE_T:, :, :], self.cache_memory_format)  # [B,C,<=2,H,W]
                    if cache_x.shape[2] < 2:
                        cache_x = torch.cat(
                            [
                                feat_cache[idx][:, :, -1, :, :].unsqueeze(2),
                                cache_x,
                            ],
                            dim=2,
                        )  # [B,C,2,H,W]
                        cache_x = cache_x.contiguous(memory_format=self.cache_memory_format)  # [B,C,2,H,W]
                    x = self.time_conv(x, feat_cache[idx])  # [B,C*2,T,H,W]
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    if self.cache_memory_format == torch.channels_last_3d:
                        # Interleave the two temporal phases with channels innermost, so the
                        # "(b t) c h w" rearrange below stays a view of a channels-last tensor.
                        x = x.unflatten(1, (2, c)).permute(0, 3, 1, 4, 5, 2).contiguous()  # [B,T,2,H,W,C]
                        x = x.view(b, t * 2, h, w, c).permute(0, 4, 1, 2, 3)  # [B,C,T*2,H,W]
                    else:
                        x = x.reshape(b, 2, c, t, h, w)  # [B,2,C,T,H,W]
                        x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)  # [B,C,T,2,H,W]
                        x = x.reshape(b, c, t * 2, h, w)  # [B,C,T*2,H,W]
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")  # [B*T,C,H,W]
        x = self.resample(x)  # [B*T,C_out,H_out,W_out]
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)  # [B,C_out,T,H_out,W_out]

        if self.mode == "downsample3d":
            # Important for torch.compile: when we're *not* doing streaming/cache-based inference
            # (feat_cache is None), we still need to apply the temporal downsample conv.
            if feat_cache is None:
                # `time_conv` has kernel (3,1,1), stride 2 in time, and no internal temporal padding.
                # In the streaming path, we effectively provide left temporal context via cached frames.
                # For the non-streaming path, pad 2 frames on the left so:
                # - the conv is always valid (T>=3)
                # - the output temporal length matches the shortcut path's ceil(T/2) behavior
                x = F.pad(x, (0, 0, 0, 0, 2, 0))  # [B,C,T+2,H_out,W_out]
                x = self.time_conv(x)  # [B,C,T//2+1,H_out,W_out]
            else:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    # First call for this layer in a streaming/windowed pass.
                    # The baseline streaming path primes caches with a single-frame chunk (T==1),
                    # where skipping time_conv preserves both correctness and shape alignment.
                    #
                    # If this is ever called with T>1 (non-standard chunking), fall back to a padded
                    # time_conv so the main path stays compatible with the shortcut path.
                    if x.shape[2] == 1:
                        feat_cache[idx] = _contiguous_clone(x, self.cache_memory_format)  # [B,C,1,H_out,W_out]
                    else:
                        cache_x = _contiguous_clone(x[:, :, -1:, :, :], self.cache_memory_format)  # [B,C,1,H_out,W_out]
                        x_in = F.pad(x, (0, 0, 0, 0, 2, 0))  # [B,C,T+2,H_out,W_out]
                        x = self.time_conv(x_in)  # [B,C,T//2+1,H_out,W_out]
                        feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                else:
                    cache_x = _contiguous_clone(x[:, :, -1:, :, :], self.cache_memory_format)  # [B,C,1,H_out,W_out]
                    x_cat = torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2)  # [B,C,T+1,H_out,W_out]
                    t_cat = x_cat.shape[2]
                    if t_cat < 3:
                        x_cat = F.pad(x_cat, (0, 0, 0, 0, 3 - t_cat, 0))  # [B,C,3,H_out,W_out]
                    x = self.time_conv(x_cat)  # [B,C,T//2+1,H_out,W_out]
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # layers
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(
        self, x: torch.Tensor, feat_cache: list[torch.Tensor | None] | None = None, feat_idx: list[int] = [0]
    ) -> torch.Tensor:
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                x = _update_cache_and_apply(x, layer, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    output_memory_format: torch.memory_format = torch.contiguous_format

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # zero out the last layer params
        nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B,C,T,H,W]
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")  # [B*T,C,H,W]
        x = self.norm(x)  # [B*T,C,H,W]
        # compute query, key, value
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        # q,k,v: [B*T,1,H*W,C]

        # apply attention
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
        )  # [B*T,1,H*W,C]
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)  # [B*T,C,H,W]
        x = x.contiguous(memory_format=self.output_memory_format)  # [B*T,C,H,W]

        # output
        x = self.proj(x)  # [B*T,C,H,W]
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)  # [B,C,T,H,W]
        return x + identity  # [B,C,T,H,W]


def patchify(
    x: torch.Tensor, patch_size: int
) -> torch.Tensor:  # x: [B,C,H,W] or [B,C,T,H,W] -> [B,C*p^2,H//p,W//p] or [B,C*p^2,T,H//p,W//p]
    if patch_size == 1:
        return x
    # Fast path: patch_size==2 is the only one used in this tokenizer.
    # Implement it with pure view/permute/reshape to be maximally torch.compile-friendly.
    if patch_size == 2:
        if x.dim() == 4:
            b, c, h, w = x.shape
            x = x.view(b, c, h // 2, 2, w // 2, 2)  # [B,C,H//2,2,W//2,2]
            x = x.permute(0, 1, 5, 3, 2, 4).contiguous()  # [B,C,2,2,H//2,W//2]
            return x.view(b, c * 4, h // 2, w // 2)  # [B,C*4,H//2,W//2]
        if x.dim() == 5:
            b, c, f, h, w = x.shape
            x = x.view(b, c, f, h // 2, 2, w // 2, 2)  # [B,C,T,H//2,2,W//2,2]
            x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()  # [B,C,2,2,T,H//2,W//2]
            return x.view(b, c * 4, f, h // 2, w // 2)  # [B,C*4,T,H//2,W//2]
    if x.dim() == 4:
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size)  # [B,C*p^2,H//p,W//p]
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b c f (h q) (w r) -> b (c r q) f h w",
            q=patch_size,
            r=patch_size,
        )  # [B,C*p^2,T,H//p,W//p]
    else:
        raise ValueError(f"Invalid input shape: {x.shape}")

    return x


def unpatchify(
    x: torch.Tensor, patch_size: int
) -> torch.Tensor:  # x: [B,C*p^2,H,W] or [B,C*p^2,T,H,W] -> [B,C,H*p,W*p] or [B,C,T,H*p,W*p]
    if patch_size == 1:
        return x

    if x.dim() == 4:
        x = rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)  # [B,C,H*p,W*p]
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b (c r q) f h w -> b c f (h q) (w r)",
            q=patch_size,
            r=patch_size,
        )  # [B,C,T,H*p,W*p]
    return x


class AvgDown3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t: int,
        factor_s: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor:  # x: [B,C,T,H,W] -> [B,out_channels,T//factor_t,H//factor_s,W//factor_s]
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        pad = (0, 0, 0, 0, pad_t, 0)
        x = F.pad(x, pad)  # [B,C,T_padded,H,W]
        B, C, T, H, W = x.shape
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )  # [B,C,T//ft,ft,H//fs,fs,W//fs,fs]
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()  # [B,C,ft,fs,fs,T//ft,H//fs,W//fs]
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )  # [B,C*factor,T//ft,H//fs,W//fs]
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )  # [B,out_channels,group_size,T//ft,H//fs,W//fs]
        x = x.mean(dim=2)  # [B,out_channels,T//ft,H//fs,W//fs]
        return x


class DupUp3D(nn.Module):
    output_memory_format: torch.memory_format = torch.contiguous_format

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t: int,
        factor_s: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(
        self, x: torch.Tensor, first_chunk: bool = False
    ) -> torch.Tensor:  # x: [B,in_channels,T,H,W] -> [B,out_channels,T*factor_t,H*factor_s,W*factor_s]
        if self.output_memory_format == torch.channels_last_3d:
            b, _, t, h, w = x.shape
            # Broadcasting the repeats replaces repeat_interleave; the single copy below writes the
            # channels-last result directly instead of an NCDHW intermediate.
            x = x.unsqueeze(2).expand(-1, -1, self.repeats, -1, -1, -1)  # [B,in_channels,repeats,T,H,W]
            x = x.reshape(
                b, self.out_channels, self.factor_t, self.factor_s, self.factor_s, t, h, w
            )  # [B,out_channels,ft,fs,fs,T,H,W]
            x = x.permute(0, 5, 2, 6, 3, 7, 4, 1).contiguous()  # [B,T,ft,H,fs,W,fs,out_channels]
            x = x.view(
                b, t * self.factor_t, h * self.factor_s, w * self.factor_s, self.out_channels
            )  # [B,T*ft,H*fs,W*fs,out_channels]
            x = x.permute(0, 4, 1, 2, 3)  # [B,out_channels,T*ft,H*fs,W*fs]
        else:
            x = x.repeat_interleave(self.repeats, dim=1)  # [B,in_channels*repeats,T,H,W]
            x = x.view(
                x.size(0),
                self.out_channels,
                self.factor_t,
                self.factor_s,
                self.factor_s,
                x.size(2),
                x.size(3),
                x.size(4),
            )  # [B,out_channels,ft,fs,fs,T,H,W]
            x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()  # [B,out_channels,T,ft,H,fs,W,fs]
            x = x.view(
                x.size(0),
                self.out_channels,
                x.size(2) * self.factor_t,
                x.size(4) * self.factor_s,
                x.size(6) * self.factor_s,
            )  # [B,out_channels,T*ft,H*fs,W*fs]
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]  # [B,out_channels,T*ft-ft+1,H*fs,W*fs]
        return x


class Down_ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ) -> None:
        super().__init__()

        # Shortcut path with downsample
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        # Main path with residual blocks and downsample
        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final downsample block
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode))

        self.downsamples = nn.Sequential(*downsamples)

    def forward(self, x: torch.Tensor, feat_cache: list[torch.Tensor | None] | None = None, feat_idx: list[int] = [0]):
        # Avoid cloning the full activation (extra kernel + bandwidth).
        # None of the downstream modules are in-place, so taking the shortcut first is safe.
        x_shortcut = self.avg_shortcut(x)
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)

        return x + x_shortcut


class Up_ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ) -> None:
        super().__init__()
        # Shortcut path with upsample
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        # Main path with residual blocks and upsample
        upsamples = []
        for _ in range(mult):
            upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final upsample block
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Resample(out_dim, mode=mode))

        self.upsamples = nn.Sequential(*upsamples)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | None] | None = None,
        feat_idx: list[int] = [0],
        first_chunk: bool = False,
    ) -> torch.Tensor:
        x_shortcut = self.avg_shortcut(x, first_chunk) if self.avg_shortcut is not None else None
        for module in self.upsamples:
            x = module(x, feat_cache, feat_idx)
        if x_shortcut is not None:
            return x + x_shortcut
        return x


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: list[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        attn_scales: list[float] = [],
        temperal_downsample: list[bool] = [False, True, True],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = temperal_downsample[i] if i < len(temperal_downsample) else False
            downsamples.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
            scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(
        self, x: torch.Tensor, feat_cache: list[torch.Tensor | None] | None = None
    ) -> torch.Tensor:  # x: [B,12,T,H//2,W//2] -> [B,z_dim,T//4,H//16,W//16]
        feat_idx = [0]

        if feat_cache is not None:
            x = _update_cache_and_apply(x, self.conv1, feat_cache, feat_idx)  # [B,dim,T,H//2,W//2]
        else:
            x = self.conv1(x)  # [B,dim,T,H//2,W//2]

        # downsamples
        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        # x: [B,dim*dim_mult[-1],T//4,H//16,W//16]

        # middle
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        # x: [B,dim*dim_mult[-1],T//4,H//16,W//16]

        # head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                x = _update_cache_and_apply(x, layer, feat_cache, feat_idx)
            else:
                x = layer(x)

        return x  # [B,z_dim,T//4,H//16,W//16]


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: list[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        attn_scales: list[float] = [],
        temperal_upsample: list[bool] = [True, True, False],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]

        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = temperal_upsample[i] if i < len(temperal_upsample) else False
            upsamples.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 12, 3, padding=1),
        )

    def forward(
        self, x: torch.Tensor, feat_cache: list[torch.Tensor | None] | None = None, first_chunk: bool = False
    ) -> torch.Tensor:  # x: [B,z_dim,T,H,W] -> [B,12,T*4,H*8,W*8]
        feat_idx = [0]

        if feat_cache is not None:
            x = _update_cache_and_apply(x, self.conv1, feat_cache, feat_idx)  # [B,dim*dim_mult[-1],T,H,W]
        else:
            x = self.conv1(x)  # [B,dim*dim_mult[-1],T,H,W]

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        # x: [B,dim*dim_mult[-1],T,H,W]

        # upsamples
        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x)
        # x: [B,dec_dim,T*4,H*8,W*8]

        # head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                x = _update_cache_and_apply(x, layer, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x  # [B,12,T*4,H*8,W*8]


def count_conv3d(model: nn.Module) -> int:
    return sum(1 for m in model.modules() if isinstance(m, CausalConv3d))


def _enable_channels_last(*roots: nn.Module) -> None:
    """Store conv weights, causal caches, and layout-producing outputs under *roots* channels-last."""
    for root in roots:
        for module in root.modules():
            if isinstance(module, nn.Conv3d):
                module.weight.data = module.weight.to(memory_format=torch.channels_last_3d)  # [O,I,Kt,Kh,Kw]
            elif isinstance(module, nn.Conv2d):
                module.weight.data = module.weight.to(memory_format=torch.channels_last)  # [O,I,Kh,Kw]
            if isinstance(module, (CausalConv3d, Resample)):
                module.cache_memory_format = torch.channels_last_3d
            if isinstance(module, AttentionBlock):
                module.output_memory_format = torch.channels_last
            if isinstance(module, DupUp3D):
                module.output_memory_format = torch.channels_last_3d


def _enable_contiguous(*roots: nn.Module) -> None:
    """Store conv weights, causal caches, and layout-producing outputs under *roots* as standard NCDHW.

    The mirror image of :func:`_enable_channels_last`, for the encoder arm selected by
    ``COSMOS_VAE_ENCODER_NCDHW``. Dimension-ordered contiguity is also the class default for every
    attribute set here, so this is only load-bearing once something -- loading or synchronizing
    weights, or an earlier :func:`_enable_channels_last` on the same modules -- has moved them.
    """
    for root in roots:
        for module in root.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                module.weight.data = module.weight.to(memory_format=torch.contiguous_format)  # [O,I,(Kt,)Kh,Kw]
            if isinstance(module, (CausalConv3d, Resample)):
                module.cache_memory_format = torch.contiguous_format
            if isinstance(module, (AttentionBlock, DupUp3D)):
                module.output_memory_format = torch.contiguous_format


_AOTChunkKey = tuple[int, int, int, int]  # (T_chunk, H_patch, W_patch, cache_t)


class WanVAE_(nn.Module):
    output_range: str = "[-1,1]"

    def __init__(
        self,
        dim: int = 160,
        dec_dim: int = 256,
        z_dim: int = 48,
        dim_mult: list[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        attn_scales: list[float] = [],
        temperal_downsample: list[bool] = [False, True, True],
        dropout: float = 0.0,
        temporal_window: int | Mapping[str, int] = 4,
        encode_exact_durations: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]
        self.temporal_window = temporal_window
        self._encode_exact_durations: set[int] = set(encode_exact_durations or [])

        # modules
        self.encoder = Encoder3d(
            dim,
            z_dim * 2,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temperal_downsample,
            dropout,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            dec_dim,
            z_dim,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temperal_upsample,
            dropout,
        )
        self._compiled_decoder_forward: Callable[..., torch.Tensor] | None = None
        # Benchmarked seconds per encoder chunk, read by the interface's predicted_encode_seconds.
        self._encode_chunk_times: dict[_AOTChunkKey, float] = {}

        self._enc_conv_num = count_conv3d(self.encoder)
        self._dec_conv_num = count_conv3d(self.decoder)
        self._enc_cache: list[torch.Tensor | None] = self._new_enc_cache()
        self._enc_stream_shape: tuple[int, int, int, torch.device, torch.dtype] | None = None
        self._dec_cache: list[torch.Tensor | None] = self._new_dec_cache()
        self.enable_channels_last_encoder()
        self.enable_channels_last_decoder()

    def enable_channels_last_encoder(self) -> None:
        """Install the encoder's storage layout without changing tensor dimensions.

        Channel-adjacent by default, standard NCDHW under ``COSMOS_VAE_ENCODER_NCDHW=1``
        (see :func:`_vae_encoder_ncdhw_enabled`). Callers re-run this after anything that
        canonicalizes strides, such as loading or synchronizing weights.
        """
        if _vae_encoder_ncdhw_enabled():
            _enable_contiguous(self.encoder, self.conv1)
        else:
            _enable_channels_last(self.encoder, self.conv1)

    def enable_channels_last_decoder(self) -> None:
        """Use channel-adjacent decoder storage; ``decode`` still returns a standard-contiguous video."""
        _enable_channels_last(self.conv2, self.decoder)

    def enable_decoder_compile(self) -> None:
        """Enable static compilation for non-priming decoder slices."""
        self._compiled_decoder_forward = torch.compile(
            self.decoder.forward,
            fullgraph=True,
            dynamic=False,
        )
        log.info(
            "Enabled static torch.compile for steady-state Wan VAE decoder slices",
            rank0_only=False,
        )

    def _new_enc_cache(self) -> list[torch.Tensor | None]:
        """Fresh per-layer cache for the encoder (one slot per CausalConv3d)."""
        return [None] * self._enc_conv_num

    def _new_dec_cache(self) -> list[torch.Tensor | None]:
        """Fresh per-layer cache for the decoder (one slot per CausalConv3d)."""
        return [None] * self._dec_conv_num

    def forward(self, x: torch.Tensor, scale: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.encode(x, scale)
        x_recon = self.decode(mu, scale, clear_decoder_cache=True)
        return x_recon, mu

    def _normalize_latent(self, z: torch.Tensor, scale: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Normalize the latent."""
        assert len(scale) == 2, "scale must be a tuple with two tensors"
        s0 = scale[0].view(1, self.z_dim, 1, 1, 1)
        s1 = scale[1].view(1, self.z_dim, 1, 1, 1)
        return (z - s0) * s1  # [B,z_dim,T,H,W]

    def _denormalize_latent(self, z: torch.Tensor, scale: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Invert the normalization applied by _encode_features_to_mu."""
        assert len(scale) == 2, "scale must be a tuple with two tensors"
        s0 = scale[0].view(1, self.z_dim, 1, 1, 1)
        s1 = scale[1].view(1, self.z_dim, 1, 1, 1)
        return z / s1 + s0  # [B,z_dim,T,H,W]

    def _encode_chunk_impl(
        self,
        x_chunk: torch.Tensor,
        feat_cache: list[torch.Tensor | None],
        scale: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        """Run the encoder on one temporal chunk and normalize the output.

        Defined as an instance method (not a closure inside ``encode``) so
        that ``_ChunkEncodeForAOT`` can wrap it for ``torch.export``.

        Note: Since ``feat_cache`` is mutated in-place by the encoder (each
        ``CausalConv3d`` layer overwrites its slot), we pass a shallow copy
        to preserve the original cache for compilation.
        """
        feat_cache = list(feat_cache)

        memory_format = _encoder_memory_format()
        assert all(c is None or c.is_contiguous(memory_format=memory_format) for c in feat_cache)
        assert x_chunk.is_contiguous(memory_format=memory_format)

        out = self.encoder(x_chunk, feat_cache=feat_cache)

        assert out.is_contiguous(memory_format=memory_format)
        assert all(c is None or c.is_contiguous(memory_format=memory_format) for c in feat_cache)

        # Project encoder features through conv1, split to mu/log_var, and normalize.
        mu, _log_var = self.conv1(out).chunk(2, dim=1)
        return self._normalize_latent(mu, scale), feat_cache

    def _run_encode_chunk(
        self,
        x_chunk: torch.Tensor,  # [B,12,T,H_patch,W_patch]
        feat_cache: list[torch.Tensor | None],  # entries: [B,C_cache,T_cache,H_cache,W_cache]
        scale: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:  # ([B,z_dim,T_latent,H//8,W//8], cache)
        """Encode one patchified temporal chunk through AOT or eager execution.

        If AOT-compiled chunk functions are installed, the function is looked
        up by ``(T_chunk, H_patch, W_patch, cache_t)`` where ``cache_t`` is the
        minimum temporal extent of the cache tensors (0 = all-None prime,
        1 = post-prime, 2 = steady state). Full-size and exact-duration
        remainder chunks use AOT when a matching artifact exists; other shapes
        fall back to eager execution.
        """
        is_prime = feat_cache[0] is None

        # AOT variants are exported with batch size one. Batched condition streaming
        # therefore uses eager execution until batch-dynamic artifacts are available.
        # Normalize to the active encoder layout so eager and AOT execution receive deterministic
        # strides. AOT-returned caches can otherwise have layouts different from eager-produced
        # example caches, which can silently corrupt a later compiled chunk. An artifact is only
        # valid for the layout it was exported under; a mismatched one is dropped by the
        # correctness gate in ``compile_encode`` instead of being dispatched here.
        memory_format = _encoder_memory_format()
        x_chunk = x_chunk.contiguous(memory_format=memory_format)  # [B,12,T,H_patch,W_patch]
        feat_cache = [
            c.contiguous(memory_format=memory_format) if c is not None else None for c in feat_cache
        ]  # entries: [B,C_cache,T_cache,H_cache,W_cache]

        aot_chunk_fns: dict | None = getattr(self, "_aot_chunk_fns", None)
        if aot_chunk_fns is not None and x_chunk.shape[0] == 1:
            cache_t = 0 if is_prime else feat_cache[0].shape[2]
            aot_key = (x_chunk.shape[2], x_chunk.shape[3], x_chunk.shape[4], cache_t)
            aot_fn = aot_chunk_fns.get(aot_key)
            if aot_fn is not None:
                return aot_fn(x_chunk, feat_cache)

        return self._encode_chunk_impl(x_chunk, feat_cache, scale)

    def _encode_probe_caches(
        self,
        H_patch: int,
        W_patch: int,
        scale: tuple[torch.Tensor, torch.Tensor],
        *,
        image_only: bool = False,
    ) -> dict[int, list[torch.Tensor | None]]:
        """Return valid eager encoder caches ``{cache_t: feat_cache}`` for one spatial shape.

        ``cache_t=0`` is the all-``None`` prime, ``cache_t=1`` the post-prime cache (after a
        1-frame chunk), and ``cache_t=2`` the steady-state cache (after a 2-frame chunk). A
        cache's shape depends only on ``(H_patch, W_patch, cache_t)``, never on the length of
        the chunk that produced it, so the cheapest chunks build them. Image-only warmup
        returns the empty prime cache without running video probe chunks.
        """
        cache_ct0: list[torch.Tensor | None] = [None] * self._enc_conv_num
        if image_only:
            return {0: cache_ct0}
        _, cache_ct1 = self._encode_chunk_impl(_random_encode_input(1, H_patch, W_patch), list(cache_ct0), scale)
        _, cache_ct2 = self._encode_chunk_impl(_random_encode_input(2, H_patch, W_patch), list(cache_ct1), scale)
        return {0: cache_ct0, 1: cache_ct1, 2: cache_ct2}

    def clear_encoder_cache(self) -> None:
        """Clear state retained by a request-scoped streaming encode."""
        self._enc_cache = self._new_enc_cache()
        self._enc_stream_shape = None

    def encode_streaming(
        self,
        x: torch.Tensor,
        scale: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:  # x: [B,3,T,H,W] -> [B,z_dim,T_latent,H//16,W//16]
        """Encode the next condition chunk while retaining causal encoder state.

        A request must start with a one-frame prime. Later calls contain a positive
        multiple of four pixel frames and emit one latent for every four frames.
        Batch size, spatial shape, device, and dtype remain fixed for the request.
        Call :meth:`clear_encoder_cache` between requests.
        """
        if x.ndim != 5 or x.shape[1] != 3:
            raise ValueError(f"Expected condition frames with shape [B,3,T,H,W], got {tuple(x.shape)}")

        batch_size, _, num_frames, height, width = x.shape
        is_prime = self._enc_stream_shape is None
        stream_shape = (batch_size, height, width, x.device, x.dtype)
        if is_prime:
            if num_frames != 1:
                raise ValueError(f"A streaming encode must start with one frame, got {num_frames}")
        else:
            if stream_shape != self._enc_stream_shape:
                raise ValueError(
                    "Streaming encode batch/spatial/device/dtype changed within one request: "
                    f"expected {self._enc_stream_shape}, got {stream_shape}"
                )
            if num_frames <= 0 or num_frames % 4 != 0:
                raise ValueError(
                    f"A non-prime streaming chunk must contain a positive multiple of 4 frames, got {num_frames}"
                )

        x_patch = patchify(x, patch_size=2)  # [B,12,T,H//2,W//2]
        try:
            out, enc_cache = self._run_encode_chunk(
                x_patch, self._enc_cache, scale
            )  # out: [B,z_dim,T_latent,H//16,W//16]
        except Exception:
            self.clear_encoder_cache()
            raise

        self._enc_cache = enc_cache
        self._enc_stream_shape = stream_shape
        return out  # [B,z_dim,T_latent,H//16,W//16]

    def encode(self, x: torch.Tensor, scale: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Chunked causal encoding that converts pixel-space video to latent space.

        The Wan 2.2 VAE encoder uses causal 3D convolutions, which means each
        ``CausalConv3d`` layer needs temporal context from previous frames.  For
        long videos, running the full sequence at once would create intermediate
        tensors of shape ``(B*T, C, H, W)`` that can exceed Triton's int32
        indexing limit.  Instead, we split the video into fixed-size temporal
        chunks and maintain a per-layer feature cache (``feat_cache``) so each
        chunk can access the causal context from previous chunks.

        **Encoding strategy:**

        1. The first frame is encoded alone (the "key-frame prime") to seed
           the causal caches with initial state.
        2. Subsequent frames are processed in chunks of ``temporal_window`` (e.g.
           68 frames).  Each chunk reads from and writes to the shared
           ``feat_cache`` list, which stores the last ``CACHE_T=2`` frames of
           activations per ``CausalConv3d`` layer.
        3. The per-chunk latents are concatenated along the temporal axis.

        **AOT compilation:**

        When ``_aot_chunk_fns`` has been installed (via
        :meth:`Wan2pt2VAEInterface.compile_encode`),
        each chunk is dispatched to a pre-compiled ``.pt2`` function keyed by
        ``(T_chunk, H_patch, W_patch, cache_t)``.  Padding ensures every chunk
        (except possibly the last, handled by ``should_pad``) has exactly
        ``temporal_window`` frames, keeping the set of compiled input shapes small.

        Args:
            x: Pixel-space video tensor of shape ``[B, 3, T, H, W]``.
                ``T`` must satisfy ``T == 1`` or ``(T - 1) % 4 == 0`` (the
                4x temporal compression constraint).  Use ``pad_video_batch``
                to pad to a valid length before calling.
            scale: Tuple of ``(mean, inv_std)`` tensors, each of shape
                ``[z_dim]``.  Used to normalize the latent: ``(z - mean) * inv_std``.

        Returns:
            Normalized latent tensor of shape ``[B, z_dim, T_latent, H//16, W//16]``
            where ``T_latent = 1 + (T - 1) // 4``.  Always corresponds to the
            *original* (unpadded) input length, even when internal padding was applied.
        """
        T, H, W = x.shape[2], x.shape[3], x.shape[4]

        # ``temporal_window`` can be a per-resolution mapping (e.g.
        # {"256": 68, "480": 32, "720": 16}) from a Hydra/OmegaConf config,
        # which arrives as a ``DictConfig`` (not a plain ``dict``).
        # Using ``Mapping`` catches both.
        if T == 1:
            # Images execute only the one-frame prime below, so no temporal
            # chunk or padding depends on a resolution-specific window. Native
            # image grids may use tiers absent from a video chunking config.
            temporal_window = 4
        elif isinstance(self.temporal_window, Mapping):
            resolution = get_vision_data_resolution((H, W))
            temporal_window = self.temporal_window[resolution]
        else:
            temporal_window = self.temporal_window

        assert T == 1 or (T - 1) % 4 == 0, (
            f"Input temporal length must be 4n+1 (got {T}). "
            "Use pad_video_batch to pad before encoding, check wan2pt2_vae_4x16x16_test on how to use it."
        )

        # The 4x temporal compression maps T pixel frames → ceil-like latent frames.
        # For T=1 (single image), latent_T=1.  For T=4n+1, latent_T=n+1.
        latent_T = 1 + (T - 1) // 4

        # Certain short-clip durations (e.g. robotics datasets with T=17) can be pinned via
        # ``encode_exact_durations`` to always encode at their exact length, unpadded. Every
        # other length is padded up to the next full ``temporal_window`` boundary regardless
        # of how small the remainder is, so every chunk dispatched to ``_run_encode_chunk`` is
        # always either the 1-frame prime or a full-size ``temporal_window`` chunk -- there is
        # no third, remainder-sized shape to separately compile, benchmark, or predict for
        # (except the exact-duration case, which is few enough values to enumerate
        # explicitly; see ``compile_encode``'s ``encode_exact_durations`` handling). This
        # trades a little wasted compute on the pad for a cost model with only two chunk
        # shapes per resolution instead of an open-ended family of remainder sizes.
        should_pad = T not in self._encode_exact_durations

        if should_pad:
            # Pad T to ``1 + k * temporal_window`` so that after removing the 1-frame
            # prime, the remaining frames divide evenly into ``temporal_window``-sized chunks.
            T = 1 + ((T - 1 + temporal_window - 1) // temporal_window) * temporal_window
            x = F.pad(x, (0, 0, 0, 0, 0, T - x.shape[2]))

        # One cache slot per CausalConv3d layer in the encoder, initially all None.
        enc_cache = self._new_enc_cache()

        # Patchify merges each 2×2 spatial patch into the channel dim:
        # [B, 3, T, H, W] → [B, 12, T, H//2, W//2].
        x = patchify(x, patch_size=2)

        # --- Chunked encoding loop ---
        # Chunk 0: single-frame "key-frame prime" to seed all causal caches.
        out, enc_cache = self._run_encode_chunk(x[:, :, :1], enc_cache, scale)  # out: [B,z_dim,1,H//16,W//16]
        outs = [out]

        # Chunks 1..N: process the remaining frames in fixed-size windows.
        for start in range(1, T, temporal_window):
            x_chunk = x[:, :, start : start + temporal_window]
            out, enc_cache = self._run_encode_chunk(x_chunk, enc_cache, scale)  # out: [B,z_dim,T_chunk//4,H//16,W//16]
            outs.append(out)

        final_out = torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]

        # If we padded the input, trim the latent back to the original length.
        if should_pad:
            final_out = final_out[:, :, :latent_T]
        return final_out

    def decode(
        self,
        z: torch.Tensor,
        scale: tuple[torch.Tensor, torch.Tensor],
        clear_decoder_cache: bool,
    ) -> torch.Tensor:  # z: [B,z_dim,T_latent,H_latent,W_latent] -> [B,3,T,H,W]
        if clear_decoder_cache:
            self._dec_cache = self._new_dec_cache()

        z = self._denormalize_latent(z, scale)
        x = self.conv2(z)  # [B,z_dim,T_latent,H_latent,W_latent]

        parts = []
        for i in range(x.shape[2]):
            first_chunk = (i == 0) and all(c is None for c in self._dec_cache)
            parts.append(
                self._run_decode_chunk(x[:, :, i : i + 1], self._dec_cache, first_chunk)
            )  # [B,12,T_chunk,H_latent*8,W_latent*8] per chunk

        if clear_decoder_cache:
            self._dec_cache = self._new_dec_cache()

        # unpatchify's copy also converts the channels-last decoder output to the standard layout.
        decoded = unpatchify(torch.cat(parts, dim=2), patch_size=2)  # [B,3,T,H,W]
        return decoded  # [B,3,T,H,W]

    def _run_decode_chunk(
        self,
        x_chunk: torch.Tensor,  # [B,z_dim,1,H_latent,W_latent]
        feat_cache: list[torch.Tensor | None],
        first_chunk: bool,
    ) -> torch.Tensor:  # [B,12,T_chunk,H_latent*8,W_latent*8]
        """Decode one latent frame, through the compiled steady-state graph when one is enabled.

        The first chunk of a clip always runs eager: it seeds the cache and emits one frame
        rather than four. ``feat_cache`` is updated in place.
        """
        # A channels-last copy has strides independent of T_latent, so static compiled slices
        # do not recompile when the number of latent frames per decode call changes.
        x_chunk = x_chunk.clone(memory_format=torch.channels_last_3d)  # [B,z_dim,1,H_latent,W_latent]
        if self._compiled_decoder_forward is None or first_chunk:
            return self.decoder.forward(x_chunk, feat_cache=feat_cache, first_chunk=first_chunk)
        return self._compiled_decoder_forward(x_chunk, feat_cache=feat_cache, first_chunk=False)

    def clear_decoder_cache(self) -> None:
        self._dec_cache = self._new_dec_cache()

    def get_output_range(self) -> str:
        """Return the pixel-output range produced by the native Wan decoder."""
        return self.output_range


def _random_encode_input(t: int, h: int, w: int) -> torch.Tensor:
    """A random patchified encoder chunk ``[1,12,t,h,w]`` in the layout ``_run_encode_chunk`` uses."""
    return torch.rand((1, 12, t, h, w), dtype=torch.bfloat16, device="cuda").contiguous(
        memory_format=_encoder_memory_format()
    )  # [1,12,t,h,w]

# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org.
# SPDX-License-Identifier: Apache-2.0
# Derived from comfy-kitchen v0.2.40:
# https://github.com/Comfy-Org/comfy-kitchen

import torch
from torch import nn

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_DEQUANT_ELEMENTS = 1 << 22
_LINEAR_CHUNK_BYTES = 64 * 1024 * 1024


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _build_hadamard(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    exponent = size.bit_length() - 1
    if size < 4 or (size & (size - 1)) or exponent % 2:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    current = 4
    while current < size:
        h = torch.kron(h, h4)
        current *= 4
    h = (h / (size**0.5)).to(dtype)
    _HADAMARD_CACHE[key] = h
    return h


def _rotate_activation(x: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    orig_shape = x.shape
    features = orig_shape[-1]
    if features % group_size:
        raise ValueError(f"features {features} not divisible by group_size {group_size}")
    groups = features // group_size
    grouped = x.reshape(-1, groups, group_size)
    return torch.matmul(grouped, h.to(dtype=x.dtype, device=x.device)).reshape(orig_shape)


def _unpack_w6a8_codes(qdata: torch.Tensor, k: int) -> torch.Tensor:
    n = qdata.shape[0]
    packed = qdata.view(torch.uint8).to(torch.int32)
    low = packed[:, : k // 2]
    codes = torch.empty(n, k, dtype=torch.int32, device=qdata.device)
    codes[:, 0::2] = low & 0xF
    codes[:, 1::2] = (low >> 4) & 0xF
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=qdata.device)
    high = (packed[:, k // 2 :].unsqueeze(-1) >> shifts) & 0x3
    codes |= high.reshape(n, k) << 4
    return codes


def _dequantize_w6a8_to_int8(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    if qdata.dim() != 2 or qdata.dtype != torch.int8:
        raise ValueError("W6A8 qdata must be a 2D int8 tensor")
    if s_rel.dim() != 2:
        raise ValueError("W6A8 s_rel must be 2D")
    n, cols = qdata.shape
    k = s_rel.shape[1] * group_size
    if k <= 0 or k * 6 != cols * 8:
        raise ValueError(f"W6A8 packed row width {cols} does not match K={k}")
    if s_rel.shape[0] != n:
        raise ValueError(f"W6A8 s_rel must have {n} rows, got {s_rel.shape[0]}")
    rows = max(1, _DEQUANT_ELEMENTS // k)
    out = torch.empty((n, k), dtype=torch.int8, device=qdata.device)
    for start in range(0, n, rows):
        end = min(start + rows, n)
        codes = _unpack_w6a8_codes(qdata[start:end], k)
        values = (codes.float() - 32.0).view(end - start, k // group_size, group_size)
        values = values * s_rel[start:end].float().unsqueeze(-1)
        out[start:end] = values.view(end - start, k).round().clamp(-127, 127).to(torch.int8)
    return out


def _quantize_int8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    abs_max = x.abs().amax(dim=-1, keepdim=True)
    scale = (abs_max.float() / 127.0).clamp(min=1e-30)
    q = (x / scale).round().clamp(-128, 127).to(torch.int8)
    return q, scale


def _fast_int8_mm(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    if hasattr(torch, "int8_mm"):
        return torch.int8_mm(lhs, rhs)
    return torch._int_mm(lhs, rhs)


def _int8_matmul_accumulate(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    orig_m = a.size(0)
    orig_n = b.size(1)
    k = a.size(1)
    if orig_m == 0 or k == 0:
        return _fast_int8_mm(a, b)
    padded_m = _round_up(max(orig_m, 32), 32) if a.is_cuda else orig_m
    if padded_m != orig_m:
        a = torch.cat(
            (a, torch.zeros((padded_m - orig_m, k), device=a.device, dtype=a.dtype)),
            dim=0,
        )
    padded_k = ((k + 7) // 8) * 8
    if padded_k != k:
        a = torch.cat(
            (a, torch.zeros((a.size(0), padded_k - k), device=a.device, dtype=a.dtype)),
            dim=1,
        )
        b = torch.cat(
            (b, torch.zeros((padded_k - k, b.size(1)), device=b.device, dtype=b.dtype)),
            dim=0,
        )
    padded_n = _round_up(orig_n, 8)
    if padded_n != orig_n:
        b = torch.cat(
            (b, torch.zeros((b.size(0), padded_n - orig_n), device=b.device, dtype=b.dtype)),
            dim=1,
        )
    result = _fast_int8_mm(a, b)
    return result[:orig_m, :orig_n]


def w6a8_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if not x.is_cuda:
        raise RuntimeError("W6A8 inference requires CUDA")
    if x.shape[-1] != s_rel.shape[1] * group_size:
        raise ValueError(f"Input K={x.shape[-1]} does not match W6A8 weight")
    out_dtype = out_dtype or x.dtype
    h = _build_hadamard(convrot_groupsize, x.device, x.dtype)
    x = _rotate_activation(x, h, convrot_groupsize)
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    x_int8, x_scale = _quantize_int8_rowwise(x_2d)
    weight_int8 = _dequantize_w6a8_to_int8(qdata, s_rel, group_size)
    out_features = weight_int8.shape[0]
    weight_t = weight_int8.T.contiguous()
    del weight_int8
    out = torch.empty((*orig_shape[:-1], out_features), dtype=out_dtype, device=x.device)
    out_2d = out.reshape(-1, out_features)
    rows = x_int8.shape[0]
    chunk_size = max(1, _LINEAR_CHUNK_BYTES // (out_features * 4))
    weight_scale = s_channel.float().reshape(1, -1)
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        result = _int8_matmul_accumulate(x_int8[start:end], weight_t)
        chunk = result.float()
        chunk.mul_(x_scale[start:end] * weight_scale)
        out_2d[start:end].copy_(chunk)
    if bias is not None:
        out.add_(bias.to(device=out.device, dtype=out.dtype).reshape(1, -1))
    return out


class W6A8Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        group_size: int = 16,
        convrot_groupsize: int = 256,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.convrot_groupsize = convrot_groupsize
        self.register_buffer(
            "w4a8_q",
            torch.empty((out_features, in_features * 6 // 8), dtype=torch.int8),
        )
        self.register_buffer(
            "w4a8_s_rel",
            torch.empty((out_features, in_features // group_size), dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "w4a8_s_channel",
            torch.empty((out_features,), dtype=torch.float32),
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return w6a8_linear(
            x,
            self.w4a8_q,
            self.w4a8_s_rel,
            self.w4a8_s_channel,
            self.bias,
            self.group_size,
            self.convrot_groupsize,
            x.dtype,
        )

    def _apply(self, fn, recurse=True):
        scales = {
            name: self._buffers.pop(name)
            for name in ("w4a8_s_channel", "w4a8_s_rel")
        }
        super()._apply(fn, recurse)
        device = self.w4a8_q.device
        self._buffers["w4a8_s_channel"] = scales["w4a8_s_channel"].to(device=device)
        self._buffers["w4a8_s_rel"] = scales["w4a8_s_rel"].to(device=device)
        return self


def convert_wan_linears_to_w6a8(
    wan: nn.Module,
    *,
    expected_linears: int | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
) -> int:
    count = 0

    def replace(module: nn.Module, prefix: str) -> None:
        nonlocal count
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and full_name.startswith("blocks."):
                replacement = W6A8Linear(
                    child.in_features,
                    child.out_features,
                    child.bias is not None,
                    group_size,
                    convrot_groupsize,
                )
                replacement.train(child.training)
                setattr(module, name, replacement)
                count += 1
            else:
                replace(child, full_name)

    replace(wan, "")
    if expected_linears is not None and count != expected_linears:
        raise ValueError(
            f"Expected {expected_linears} W6A8 linears, replaced {count}"
        )
    return count

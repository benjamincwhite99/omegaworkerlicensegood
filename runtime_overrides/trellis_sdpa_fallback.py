"""Pure PyTorch SDPA for variable-length TRELLIS sparse sequences."""

from __future__ import annotations

import torch
from torch.nn.functional import scaled_dot_product_attention


def packed_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lengths: list[int],
    kv_lengths: list[int],
) -> torch.Tensor:
    if len(q_lengths) != len(kv_lengths):
        raise ValueError("query and key/value batch lengths differ")
    outputs = []
    q_offset = 0
    kv_offset = 0
    for q_length, kv_length in zip(q_lengths, kv_lengths, strict=True):
        query = q[q_offset : q_offset + q_length].permute(1, 0, 2).unsqueeze(0)
        key = k[kv_offset : kv_offset + kv_length].permute(1, 0, 2).unsqueeze(0)
        value = v[kv_offset : kv_offset + kv_length].permute(1, 0, 2).unsqueeze(0)
        output = scaled_dot_product_attention(query, key, value)
        outputs.append(output.squeeze(0).permute(1, 0, 2))
        q_offset += q_length
        kv_offset += kv_length
    return torch.cat(outputs, dim=0)


def packed_qkv_sdpa(qkv: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    q, k, v = qkv.unbind(dim=1)
    return packed_sdpa(q, k, v, lengths, lengths)

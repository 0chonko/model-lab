"""Attention implementations, independent of benchmark scheduling and timing.

Usage:  imported by run_variants.py
Inputs: a list of (q, k, v) tensors, one per request
Output: for each method, a Prepared object with the attention call and the output split
"""

from dataclasses import dataclass
from itertools import accumulate
from typing import Callable

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.nn.attention.varlen import varlen_attn

from pad_waste import exact, padded, valid_views


@dataclass
class Prepared:
    call: Callable
    unpack: Callable

    def run(self):
        return self.unpack(self.call())


def unchanged(outputs):
    return outputs


def lengths_of(source):
    return [q.size(-2) for q, _, _ in source]


def prepare_exact(source):
    return Prepared(lambda: exact(source), unchanged)


def prepare_padded(source, *, compact=False):
    lengths = lengths_of(source)
    sample = source[0][0]
    batch, longest = len(lengths), max(lengths)
    packed = [
        sample.new_zeros((batch, *sample.shape[1:2], longest, sample.size(-1)))
        for _ in range(3)
    ]
    rows = 1 if compact else longest
    mask = torch.zeros((batch, 1, rows, longest), dtype=torch.bool, device=sample.device)
    for row, (length, triplet) in enumerate(zip(lengths, source, strict=True)):
        for target, tensor in zip(packed, triplet, strict=True):
            target[row, :, :length].copy_(tensor[0])
        mask[row, :, :length, :length] = True
    return Prepared(lambda: padded((*packed, mask)), lambda output: valid_views(output, lengths))


def compact_mask(source):
    return prepare_padded(source, compact=True)


def prepare_buckets(source):
    buckets = {}
    for index, length in enumerate(lengths_of(source)):
        limit = 1 << (length - 1).bit_length()
        buckets.setdefault(limit, []).append(index)
    groups = []
    for indices in buckets.values():
        group = [source[index] for index in indices]
        if len(set(lengths_of(group))) > 1:
            prepared = compact_mask(group)
        else:
            qkv = group[0] if len(group) == 1 else tuple(
                torch.cat(tensors, dim=0) for tensors in zip(*group, strict=True)
            )
            lengths = lengths_of(group)
            prepared = Prepared(lambda qkv=qkv: F.scaled_dot_product_attention(*qkv),
                                lambda output, lengths=lengths: valid_views(output, lengths))
        groups.append((indices, prepared))

    def call():
        return [prepared.call() for _, prepared in groups]

    def unpack(outputs):
        ordered = [None] * len(source)
        for (indices, prepared), output in zip(groups, outputs, strict=True):
            for index, view in zip(indices, prepared.unpack(output), strict=True):
                ordered[index] = view
        return ordered

    return Prepared(call, unpack)


def packed_tokens(source):
    return tuple(
        torch.cat([tensor[0].transpose(0, 1) for tensor in tensors], dim=0)
        for tensors in zip(*source, strict=True)
    )


def unpack_tokens(output, lengths):
    return [item.transpose(0, 1).unsqueeze(0) for item in output.split(lengths)]


def prepare_varlen(source):
    lengths = lengths_of(source)
    q, k, v = packed_tokens(source)
    offsets = torch.tensor([0, *accumulate(lengths)], device=q.device, dtype=torch.int32)
    longest = max(lengths)
    return Prepared(
        lambda: varlen_attn(q, k, v, offsets, offsets, longest, longest),
        lambda output: unpack_tokens(output, lengths),
    )


# Called lazily on the GPU. The execution harness times the first call separately
# before measuring steady-state attention.
compiled_flex = torch.compile(flex_attention, dynamic=False)


def prepare_flex(source):
    lengths = lengths_of(source)
    total = sum(lengths)
    q, k, v = tuple(t.transpose(0, 1).unsqueeze(0) for t in packed_tokens(source))
    device = q.device
    offsets = torch.tensor(list(accumulate(lengths)), device=device, dtype=torch.int32)
    token_docs = torch.searchsorted(offsets, torch.arange(total, device=device), right=True)

    def same_document(batch, head, query, key):
        # Block mask construction may evaluate tile positions past the final token.
        return (query < total) & (key < total) & (
            token_docs[query.clamp(max=total - 1)] == token_docs[key.clamp(max=total - 1)]
        )

    mask = create_block_mask(same_document, B=None, H=None, Q_LEN=total, KV_LEN=total,
                             device=device, _compile=True)
    return Prepared(
        lambda: compiled_flex(q, k, v, block_mask=mask),
        lambda output: unpack_tokens(output[0].transpose(0, 1), lengths),
    )


METHODS = {
    "exact": prepare_exact,
    "dense": prepare_padded,
    "compact": compact_mask,
    "buckets": prepare_buckets,
    "varlen": prepare_varlen,
    "flex": prepare_flex,
}

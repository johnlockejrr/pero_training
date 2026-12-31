"""Sequence encoders: :class:`VisualSequence` → :class:`VisualSequence` with the same token positions.

Each sample is processed over its own context length, so a line's encoding does not depend on the other
lines of its batch (given equal backbone features): recurrent layers run on packed sequences (padding
never reaches the backward direction), and self-attention never attends to padding.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from pero_training.config import EncoderConfig, TransformerEncoderConfig
from pero_training.contracts import VisualSequence, to_device
from pero_training.models.attention import TransformerEncoder


def _run(rnn: nn.LSTM | nn.GRU, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """``rnn`` over ``features`` ``[B, T, D]`` with per-sample ``lengths`` (on the CPU: packing reads them
    there, and reading them from the GPU would wait for it); zeros beyond each length."""
    total = features.shape[1]
    lengths = lengths.cpu()  # a no-op for CPU lengths
    nonempty = lengths > 0
    if bool(nonempty.all()):
        # Sorted here, with the order copied by to_device: with enforce_sorted=False, packing and unpacking
        # copy their sort indices to the GPU from pageable memory, which waits for the GPU.
        sorted_lengths, order = lengths.sort(descending=True)
        order_on_device = to_device(order, features.device)
        packed = pack_padded_sequence(features[order_on_device], sorted_lengths, batch_first=True)
        output, _ = rnn(packed)
        padded = pad_packed_sequence(output, batch_first=True, total_length=total)[0]
        return torch.empty_like(padded).index_copy_(0, order_on_device, padded)
    result = features.new_zeros(features.shape[0], total, 2 * rnn.hidden_size)
    if bool(nonempty.any()):
        rows = nonempty.nonzero().flatten()
        on_device = to_device(rows, features.device)
        result[on_device] = _run(rnn, features[on_device], lengths[rows])
    return result


class MultiscaleRecurrent(nn.Module):
    """Bidirectional recurrent layers at temporal scales ``1, 1/2, 1/4, ...`` (max pooling by 2 between
    scales), each upsampled back by repetition and summed, then ``final_layers`` more bidirectional
    layers. With the default config this is the recurrent part of PERO's ``VGG_LSTM_B64_L17_S4_CB4``.

    The sequence is padded to a multiple of ``2^(scales-1)`` internally, so any length works; pooling
    only combines tokens within a sample's context (padding is excluded by a very negative fill).
    """

    def __init__(self, config: EncoderConfig, input_size: int) -> None:
        super().__init__()
        cell = nn.LSTM if config.cell == "lstm" else nn.GRU
        self.layers: list[nn.LSTM | nn.GRU] = nn.ModuleList(  # type: ignore[assignment]
            cell(
                input_size,
                config.hidden,
                num_layers=config.layers,
                bidirectional=True,
                batch_first=True,
                dropout=config.dropout if config.layers > 1 else 0.0,
            )
            for _ in range(config.scales)
        )
        self.final_layer = (
            cell(
                2 * config.hidden,
                config.hidden,
                num_layers=config.final_layers,
                bidirectional=True,
                batch_first=True,
                dropout=config.dropout if config.final_layers > 1 else 0.0,
            )
            if config.final_layers
            else None
        )
        self.output_size = 2 * config.hidden

    def forward(self, sequence: VisualSequence) -> VisualSequence:
        features, lengths = sequence.features, sequence.lengths
        total = features.shape[1]
        factor = 2 ** (len(self.layers) - 1)
        padded = -(-total // factor) * factor
        positions = torch.arange(padded, device=features.device)
        valid = positions[None, :] < lengths[:, None]  # [B, T']
        x = nn.functional.pad(features, (0, 0, 0, padded - total))
        result = features.new_zeros(features.shape[0], padded, self.output_size)
        scale_lengths = lengths
        host_lengths = sequence.cpu_lengths()  # for packing, without waiting for the GPU
        scale_host = host_lengths
        for number, layer in enumerate(self.layers):
            if number:
                fill = torch.finfo(x.dtype).min
                x = x.masked_fill(~valid[..., None], fill)
                x = nn.functional.max_pool1d(x.transpose(1, 2), 2).transpose(1, 2)
                scale_lengths = (scale_lengths + 1) // 2
                scale_host = (scale_host + 1) // 2
                valid = torch.arange(x.shape[1], device=x.device)[None, :] < scale_lengths[:, None]
                x = x.masked_fill(~valid[..., None], 0.0)
            output = _run(layer, x, scale_host)
            result = result + output.repeat_interleave(2**number, dim=1)
        result = result[:, :total]
        if self.final_layer is not None:
            result = _run(self.final_layer, result, host_lengths)
        return VisualSequence(result, lengths, sequence.stride, sequence.offset, sequence.host_lengths)


class IdentityEncoder(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.output_size = input_size

    def forward(self, sequence: VisualSequence) -> VisualSequence:
        return sequence


class TransformerSequenceEncoder(nn.Module):
    """Self-attention over each sample's context tokens (:class:`~pero_training.models.attention.
    TransformerEncoder`); outputs beyond the context lengths are set to zero."""

    def __init__(self, config: TransformerEncoderConfig, input_size: int) -> None:
        super().__init__()
        self.core = TransformerEncoder(
            input_size, config.dim, config.heads, config.layers, config.ff, config.dropout
        )
        self.output_size = config.dim

    def forward(self, sequence: VisualSequence) -> VisualSequence:
        features = self.core(sequence.features, sequence.lengths)
        features = features.masked_fill(sequence.padding_mask()[..., None], 0.0)
        return VisualSequence(
            features, sequence.lengths, sequence.stride, sequence.offset, sequence.host_lengths
        )


SequenceEncoder = MultiscaleRecurrent | IdentityEncoder | TransformerSequenceEncoder


def build_encoder(config: EncoderConfig | TransformerEncoderConfig, input_size: int) -> SequenceEncoder:
    if isinstance(config, TransformerEncoderConfig):
        return TransformerSequenceEncoder(config, input_size)
    if config.type == "none":
        return IdentityEncoder(input_size)
    return MultiscaleRecurrent(config, input_size)

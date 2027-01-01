"""A perfect CTC model for tests: it emits the true text of synthetic lines (with their exact alignments)
in the padded frame layout of a PERO engine."""

from __future__ import annotations

import torch

from pero_training.contracts import LineBatch, LineRecord, tokens_within
from pero_training.models.ctc import CtcOutput
from pero_training.text.normalization import NormalizationPolicy

STRIDE = 2
PADDING = 32  # emulate the engine's left padding: frames start before the line


class OracleFrames:
    """CTC outputs that emit each unit's symbol at the frames whose centres lie inside the unit's known
    (synthetic) extent, as a perfectly trained model would, with the engine's padded frame layout."""

    def __init__(self, records: list[LineRecord], characters: str, line_height: int = 48) -> None:
        self.truth = {r.line_id: r for r in records}
        self.characters = tuple(characters)
        self.normalization = NormalizationPolicy.NFC
        self.line_height = line_height
        self.channel_order = "bgr"
        self.device = torch.device("cpu")
        self.provenance = "oracle"

    def __call__(self, batch: LineBatch) -> CtcOutput:
        offset = STRIDE / 2 - PADDING
        frames = int(tokens_within(batch.images.shape[3] + PADDING, STRIDE, offset))
        blank = len(self.characters)
        logits = torch.full((batch.batch_size, frames, blank + 1), -8.0)
        logits[:, :, blank] = 8.0
        for row, (line_id, placement) in enumerate(zip(batch.sample_ids, batch.placements, strict=True)):
            record, line_slice = self.truth[line_id], placement.slices[0]
            assert record.alignment is not None
            centres = [line_slice.input_to_crop(offset + t * STRIDE) for t in range(frames)]
            for span in record.alignment.spans:
                label = self.characters.index(record.text[span.text_start : span.text_end])
                inside = [t for t, x in enumerate(centres) if span.x_start <= x < span.x_end]
                if not inside:
                    middle = (span.x_start + span.x_end) / 2
                    inside = [min(range(frames), key=lambda t: abs(centres[t] - middle))]
                for t in inside:
                    logits[row, t, :] = -8.0
                    logits[row, t, label] = 8.0
        lengths = tokens_within(batch.context_widths() + PADDING, STRIDE, offset)
        return CtcOutput(logits, lengths, float(STRIDE), offset)

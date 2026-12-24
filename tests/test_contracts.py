import numpy as np
import pytest
import torch

from pero_training.contracts import (
    AlignedSpan,
    Alignment,
    AlignmentSource,
    AlignmentStatus,
    ContractError,
    LineBatch,
    LineRecord,
    SamplePlacement,
    SourceSlice,
    TargetBatch,
    VisualSequence,
    tokens_within,
)


def image(width: int = 20, height: int = 8) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def aligned(text: str, width: float = 2.0) -> Alignment:
    spans = tuple(AlignedSpan(i, i + 1, i * width, (i + 1) * width) for i in range(len(text)))
    return Alignment(AlignmentSource.SYNTHETIC, AlignmentStatus.ALIGNED, spans)


class TestLineRecord:
    def test_valid_record(self) -> None:
        record = LineRecord("l1", image(), "abc", alignment=aligned("abc"))
        assert (record.height, record.width) == (8, 20)

    @pytest.mark.parametrize(
        "bad",
        [
            np.zeros((8, 20), dtype=np.uint8),
            np.zeros((8, 20, 3), dtype=np.float32),
            np.zeros((8, 20, 4), dtype=np.uint8),
            np.zeros((0, 20, 3), dtype=np.uint8),
        ],
    )
    def test_rejects_bad_images(self, bad: np.ndarray) -> None:
        with pytest.raises(ContractError):
            LineRecord("l1", bad, "abc")

    def test_rejects_empty_id(self) -> None:
        with pytest.raises(ContractError):
            LineRecord("", image(), "abc")

    def test_text_is_kept_raw(self) -> None:
        decomposed = "e\u0301"  # e + combining acute, deliberately not NFC
        assert LineRecord("l1", image(), decomposed).text == decomposed

    def test_alignment_must_fit_text_and_width(self) -> None:
        with pytest.raises(ContractError, match="len"):
            LineRecord("l1", image(), "ab", alignment=aligned("abc"))
        with pytest.raises(ContractError, match="crop width"):
            LineRecord("l1", image(width=4), "abc", alignment=aligned("abc"))

    def test_margins_surround_the_plain_crop(self) -> None:
        wide = np.zeros((12, 26, 3), dtype=np.uint8)
        wide[2:10, 3:23] = 7
        record = LineRecord("l1", wide, "abc", margins=(2, 3))
        assert (record.plain_height, record.plain_width) == (8, 20)
        assert record.plain_image().shape == (8, 20, 3) and np.all(record.plain_image() == 7)
        with pytest.raises(ContractError, match="crop width"):  # alignments refer to the plain crop
            LineRecord("l1", wide, "abc", alignment=aligned("abc", width=8.0), margins=(2, 3))
        for bad in [(-1, 0), (6, 0), (0, 13)]:
            with pytest.raises(ContractError, match="margins"):
                LineRecord("l1", wide, "abc", margins=bad)


class TestAlignment:
    def test_aligned_status_requires_full_coverage(self) -> None:
        partial = Alignment(AlignmentSource.CTC, AlignmentStatus.ALIGNED, (AlignedSpan(0, 1, 0, 2),))
        with pytest.raises(ContractError, match="whole text"):
            partial.validate_for("ab", 10)
        Alignment(AlignmentSource.CTC, AlignmentStatus.PARTIAL, (AlignedSpan(0, 1, 0, 2),)).validate_for(
            "ab", 10
        )

    def test_multi_codepoint_span(self) -> None:
        text = "e\u0301x"
        alignment = Alignment(
            AlignmentSource.CTC,
            AlignmentStatus.ALIGNED,
            (AlignedSpan(0, 2, 0, 3), AlignedSpan(2, 3, 3, 5)),
        )
        alignment.validate_for(text, 5)

    def test_failed_has_no_spans(self) -> None:
        Alignment(AlignmentSource.CTC, AlignmentStatus.FAILED)
        with pytest.raises(ContractError):
            Alignment(AlignmentSource.CTC, AlignmentStatus.FAILED, (AlignedSpan(0, 1, 0, 1),))
        with pytest.raises(ContractError):
            Alignment(AlignmentSource.CTC, AlignmentStatus.ALIGNED)

    def test_rejects_overlap_and_non_monotonic(self) -> None:
        with pytest.raises(ContractError):
            Alignment(
                AlignmentSource.CTC,
                AlignmentStatus.PARTIAL,
                (AlignedSpan(0, 2, 0, 1), AlignedSpan(1, 3, 1, 2)),
            )
        with pytest.raises(ContractError):
            Alignment(
                AlignmentSource.CTC,
                AlignmentStatus.PARTIAL,
                (AlignedSpan(0, 1, 5, 6), AlignedSpan(1, 2, 0, 1)),
            )

    def test_spans_within(self) -> None:
        spans = aligned("abcd").spans_within(2.0, 6.0)
        assert [(s.text_start, s.text_end) for s in spans] == [(1, 2), (2, 3)]


class TestPlacement:
    def test_whole_line_with_margins(self) -> None:
        placement = SamplePlacement.whole_line(
            "l1", line_width=20, text_length=3, scale=1.6, left_margin=32, right_margin=32
        )
        (line_slice,) = placement.slices
        assert line_slice.starts_line and line_slice.ends_line
        assert line_slice.crop_to_input(0.0) == 32
        assert line_slice.input_end == pytest.approx(64.0)
        assert placement.context_width == 96
        assert line_slice.input_to_crop(line_slice.crop_to_input(7.5)) == pytest.approx(7.5)

    def test_window_of_partial_slices(self) -> None:
        # The end of line "a" (crop 50..100, text 5..9) and the start of line "b" (crop 0..40, text 0..3),
        # separated by a 10 px gap; scale 0.5.
        first = SourceSlice("a", 50, 100, 5, 9, input_start=0, scale=0.5, line_width=100, line_text_length=9)
        second = SourceSlice("b", 0, 40, 0, 3, input_start=35, scale=0.5, line_width=80, line_text_length=7)
        placement = SamplePlacement((first, second), context_width=64)
        assert (first.starts_line, first.ends_line) == (False, True)
        assert (second.starts_line, second.ends_line) == (True, False)
        assert first.crop_to_input(60) == 5
        assert second.input_to_crop(45) == 20
        assert placement.slice_at(10) is first
        assert placement.slice_at(30) is None  # gap
        assert placement.slice_at(40) is second

    def test_rejects_overlapping_or_out_of_range_slices(self) -> None:
        first = SourceSlice.whole_line("a", 50, 3, scale=1.0)
        with pytest.raises(ContractError, match="overlap"):
            SamplePlacement((first, SourceSlice.whole_line("b", 10, 1, 1.0, input_start=40)), 100)
        with pytest.raises(ContractError, match="context width"):
            SamplePlacement((first,), 40)
        with pytest.raises(ContractError, match="crop range"):
            SourceSlice("a", 0, 60, 0, 3, 0, 1.0, line_width=50, line_text_length=3)
        with pytest.raises(ContractError, match="text range"):
            SourceSlice("a", 0, 50, 2, 4, 0, 1.0, line_width=50, line_text_length=3)


class TestBatches:
    def test_left_margin_end_to_end(self) -> None:
        # 32 px left margin, 32 px of line, 32 px right margin, batch padded to 128 px; stride 4 with
        # token t centred at 2 + 4t. Context tokens are 0..23 (a prefix), line content is tokens 8..15.
        placement = SamplePlacement.whole_line("l1", 32, 4, left_margin=32, right_margin=32)
        short = SamplePlacement.whole_line("l2", 16, 2)
        batch = LineBatch(torch.zeros(2, 3, 8, 128), (placement, short), ("l1", "l2"))
        assert batch.context_mask()[0].sum() == 96
        assert batch.content_mask()[0].nonzero().flatten().tolist() == list(range(32, 64))
        assert batch.content_mask()[1].sum() == 16

        lengths = tokens_within(batch.context_widths(), stride=4, offset=2)
        assert lengths.tolist() == [24, 4]
        sequence = VisualSequence(torch.zeros(2, 32, 5), lengths, stride=4.0, offset=2.0)
        assert sequence.padding_mask()[0].tolist() == [False] * 24 + [True] * 8
        (line_slice,) = placement.slices
        assert sequence.token_range(line_slice.input_start, line_slice.input_end) == (8, 16)
        assert line_slice.input_to_crop(sequence.token_to_input_x(8)) == 2.0

    def test_context_must_fit_batch(self) -> None:
        with pytest.raises(ContractError):
            LineBatch(torch.zeros(1, 3, 8, 10), (SamplePlacement.whole_line("a", 11, 1),), ("a",))

    def test_target_batch(self) -> None:
        TargetBatch(torch.zeros(2, 4, dtype=torch.int64), torch.tensor([4, 0]), pad_id=0)
        with pytest.raises(ContractError):
            TargetBatch(torch.zeros(2, 4, dtype=torch.int64), torch.tensor([5, 0]), pad_id=0)
        with pytest.raises(ContractError):
            TargetBatch(torch.zeros(2, 4, dtype=torch.int64), torch.tensor([-1, 0]), pad_id=0)
        with pytest.raises(ContractError):
            TargetBatch(
                torch.zeros(2, 4, dtype=torch.int64), torch.tensor([1, 0], dtype=torch.int32), pad_id=0
            )

    def test_visual_sequence_lengths(self) -> None:
        with pytest.raises(ContractError):
            VisualSequence(torch.zeros(1, 5, 3), torch.tensor([6]), stride=4.0)
        with pytest.raises(ContractError):
            VisualSequence(torch.zeros(1, 5, 3), torch.tensor([-1]), stride=4.0)
        with pytest.raises(ContractError):
            VisualSequence(torch.zeros(1, 5, 3), torch.tensor([2.0]), stride=4.0)

    def test_tokens_within(self) -> None:
        assert tokens_within(torch.tensor([0, 1, 2, 3, 6, 7]), stride=4, offset=2).tolist() == [
            0,
            0,
            0,
            1,
            1,
            2,
        ]
        assert tokens_within(8, stride=4, offset=0).item() == 2

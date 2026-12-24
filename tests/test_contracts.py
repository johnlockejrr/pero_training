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
    LinePlacement,
    LineRecord,
    TargetBatch,
    VisualSequence,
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


class TestBatches:
    def test_line_placement_roundtrip(self) -> None:
        placement = LinePlacement(scale=1.5, left_pad=32, valid_width=60)
        assert placement.input_to_crop(placement.crop_to_input(17.0)) == pytest.approx(17.0)
        assert placement.crop_to_input(0.0) == 32

    def test_valid_mask(self) -> None:
        batch = LineBatch(
            images=torch.zeros(2, 3, 8, 10),
            placements=(LinePlacement(1.0, 0, 10), LinePlacement(1.0, 2, 3)),
            line_ids=("a", "b"),
        )
        mask = batch.valid_mask()
        assert mask[0].all()
        assert mask[1].tolist() == [False, False, True, True, True] + [False] * 5

    def test_placement_must_fit(self) -> None:
        with pytest.raises(ContractError):
            LineBatch(torch.zeros(1, 3, 8, 10), (LinePlacement(1.0, 5, 6),), ("a",))

    def test_target_batch(self) -> None:
        TargetBatch(torch.zeros(2, 4, dtype=torch.int64), torch.tensor([4, 0]), pad_id=0)
        with pytest.raises(ContractError):
            TargetBatch(torch.zeros(2, 4, dtype=torch.int64), torch.tensor([5, 0]), pad_id=0)

    def test_visual_sequence(self) -> None:
        sequence = VisualSequence(torch.zeros(2, 5, 3), torch.tensor([5, 2]), stride=4.0, offset=2.0)
        assert sequence.padding_mask().tolist() == [[False] * 5, [False, False, True, True, True]]
        assert sequence.token_to_input_x(3) == 14.0

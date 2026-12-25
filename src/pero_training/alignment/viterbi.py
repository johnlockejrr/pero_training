"""Batched CTC forced alignment (Viterbi): the most probable CTC path that spells a given label sequence.

The path runs over the extended sequence ``blank, l1, blank, l2, ..., lL, blank`` (state ``2j + 1`` emits
label ``j``). From one frame to the next a path stays in its state, moves to the next one, or skips a blank
between two labels that differ: equal adjacent labels need a blank frame between them, so repeated
characters are never merged. A path starts in the first blank or the first label and ends in the last
label or the last blank. A target needs ``L`` plus the number of equal adjacent labels frames
(`pero_training.models.ctc.required_frames`); a target that does not fit its frames has no path.

Label ``WILDCARD`` (-1) stands for a character the model cannot produce: its emission score is that of the
best text class at each frame, so it takes frames like any character without pretending to know which;
it is never equal to its neighbours (two wildcards may be different characters).

The whole computation is vectorized over the batch and the states and loops over frames only, so it runs
on the GPU as well. It is equivalent to ``pero_ocr.core.force_alignment.force_align`` (tested against it
when pero-ocr is installed) up to the choice among equally probable paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

WILDCARD = -1
_NEG = -1e30  # finite "-inf": keeps max/argmax well defined for unreachable states


@dataclass(frozen=True, slots=True)
class AlignedPath:
    """The forced path of one line: label ``j`` is emitted at frames ``[starts[j], ends[j])`` (consecutive
    frames of its state; at least one), with ``scores[j]`` the mean emission probability of those frames.
    ``log_probability`` is the path's total log-probability over the line's valid frames."""

    starts: tuple[int, ...]
    ends: tuple[int, ...]
    scores: tuple[float, ...]
    log_probability: float
    frames: int


def forced_align(
    log_probs: torch.Tensor, lengths: torch.Tensor, targets: Sequence[Sequence[int]], blank: int
) -> list[AlignedPath | None]:
    """Forced paths of ``targets`` (label lists; :data:`WILDCARD` allowed) through ``log_probs``
    ``[B, T, C]`` (log-softmax outputs; frames at or beyond ``lengths[b]`` are ignored). ``None`` for a
    line whose target has no path (too few frames). Empty targets give the all-blank path."""
    batch, frames, classes = log_probs.shape
    if len(targets) != batch:
        raise ValueError(f"{len(targets)} targets for a batch of {batch}")
    if not 0 <= blank < classes:
        raise ValueError(f"blank {blank} outside {classes} classes")
    device = log_probs.device
    log_probs = log_probs.float()
    lengths = lengths.to(device=device, dtype=torch.int64).clamp(max=frames)
    label_counts = torch.tensor([len(t) for t in targets], dtype=torch.int64, device=device)
    longest = max([0, *(len(t) for t in targets)])
    states = 2 * longest + 1
    for target in targets:
        for label in target:
            if label != WILDCARD and not (0 <= label < classes and label != blank):
                raise ValueError(f"invalid label {label} (blank {blank}, {classes} classes)")

    labels = torch.full((batch, max(longest, 1)), blank, dtype=torch.int64)
    for row, target in enumerate(targets):
        if target:
            labels[row, : len(target)] = torch.tensor(list(target), dtype=torch.int64)
    labels = labels.to(device)
    extended = torch.full((batch, states), blank, dtype=torch.int64, device=device)
    extended[:, 1::2] = labels[:, :longest]
    wild = extended == WILDCARD
    valid_state = torch.arange(states, device=device)[None, :] < (2 * label_counts + 1)[:, None]

    # A skip from s-2 to s is allowed for label states whose label differs from the previous label.
    skip = torch.zeros(batch, states, dtype=torch.bool, device=device)
    if longest > 1:
        previous, current = extended[:, 1:-2:2], extended[:, 3::2]
        skip[:, 3::2] = (previous != current) | (previous == WILDCARD) | (current == WILDCARD)

    is_blank = torch.arange(classes, device=device) == blank
    best_text = log_probs.masked_fill(is_blank, float("-inf")).amax(dim=-1)  # [B, T]

    # Emission scores of every state at every frame [B, T, S].
    emission = log_probs.gather(2, extended.clamp(min=0)[:, None, :].expand(batch, frames, states))
    emission = torch.where(wild[:, None, :], best_text[:, :, None], emission)
    emission = emission.masked_fill(~valid_state[:, None, :], _NEG)

    # padded[:, 2:] holds the scores, so that padded[:, 1:-1] and padded[:, :-2] are the scores of the
    # previous and the second previous state.
    padded = torch.full((batch, states + 2), _NEG, device=device)
    if frames:
        padded[:, 2] = emission[:, 0, 0]
        if states > 1:
            padded[:, 3] = emission[:, 0, 1]
    no_skip = ~skip
    back = torch.zeros(batch, frames, states, dtype=torch.int8, device=device)
    inside = torch.arange(frames, device=device)[None, :] < lengths[:, None]  # [B, T]
    outside = ~inside
    for t in range(1, frames):
        jump = padded[:, :-2].masked_fill(no_skip, _NEG)
        best, choice = torch.stack([padded[:, 2:], padded[:, 1:-1], jump], dim=-1).max(dim=-1)
        padded[:, 2:] = torch.where(inside[:, t, None], best + emission[:, t], padded[:, 2:])
        back[:, t] = choice.to(torch.int8).masked_fill_(outside[:, t, None], 0)
    score = padded[:, 2:]

    # Final state: the last blank or the last label, whichever scores better.
    rows = torch.arange(batch, device=device)
    last_blank = 2 * label_counts
    end_blank = score[rows, last_blank]
    end_label = torch.where(label_counts > 0, score[rows, (last_blank - 1).clamp(min=0)], _NEG)
    state = torch.where(end_label > end_blank, last_blank - 1, last_blank)
    total = torch.maximum(end_blank, end_label)

    # Backtrack all lines together; path[b, t] is the state at frame t (-1 beyond the line's frames).
    path = torch.full((batch, frames), -1, dtype=torch.int64, device=device)
    for t in range(frames - 1, -1, -1):
        path[:, t] = torch.where(inside[:, t], state, -1)
        state = state - back[rows, t, state].to(torch.int64)  # back is 0 beyond a line's frames

    # Frame ranges and mean emission probabilities of the label states.
    frame_ids = torch.arange(frames, device=device)[None, :].expand(batch, frames)
    on_label = (path >= 0) & (path % 2 == 1)
    label_of = torch.where(on_label, (path - 1) // 2, longest)  # `longest` collects the other frames
    size = longest + 1
    big = torch.full((batch, size), frames, dtype=torch.int64, device=device)
    start = big.scatter_reduce(1, label_of, frame_ids, reduce="amin")
    end = torch.zeros(batch, size, dtype=torch.int64, device=device).scatter_reduce(
        1, label_of, frame_ids + 1, reduce="amax"
    )
    frame_scores = emission.gather(2, path.clamp(min=0)[:, :, None])[:, :, 0].exp()
    sums = torch.zeros(batch, size, device=device).scatter_add(1, label_of, frame_scores)
    counts = torch.zeros(batch, size, device=device).scatter_add(1, label_of, on_label.float())

    feasible = (total > _NEG / 2) & (lengths > 0) | (label_counts == 0) & (lengths == 0)
    start, end, sums, counts = start.cpu(), end.cpu(), sums.cpu(), counts.cpu()
    totals, lengths_list = total.cpu().tolist(), lengths.cpu().tolist()
    results: list[AlignedPath | None] = []
    for row, target in enumerate(targets):
        if not bool(feasible[row]):
            results.append(None)
            continue
        count = len(target)
        results.append(
            AlignedPath(
                tuple(start[row, :count].tolist()),
                tuple(end[row, :count].tolist()),
                tuple((sums[row, :count] / counts[row, :count].clamp(min=1)).tolist()),
                float(totals[row]) if lengths_list[row] else 0.0,
                int(lengths_list[row]),
            )
        )
    return results

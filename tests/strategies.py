"""Shared generators and oracles for the property tests.

The generators build encoded sequences that give the aligners something to bite on: repeats for the gapped
aligners, and long match runs broken by mismatch runs for the ungapped ones. The oracles are deliberately
naive re-implementations, written from the textbook recurrences rather than from the Rust.
"""

import dataclasses

import numpy as np
from hypothesis import strategies as st

from seq_smith import Alignment, FragmentType, make_score_matrix

ALPHABET = "ACGT"
ALPHABET_SIZE = len(ALPHABET)

# A stand-in for minus infinity that survives a few additions without wrapping.
_UNREACHABLE = -(10**9)


@dataclasses.dataclass(frozen=True)
class Scoring:
    match: int
    mismatch: int
    gap_open: int
    gap_extend: int

    @property
    def matrix(self) -> np.ndarray:
        return make_score_matrix(ALPHABET, self.match, self.mismatch)


@st.composite
def scorings(draw: st.DrawFn, *, min_mismatch: int = -3) -> Scoring:
    """A match/mismatch matrix and affine gap penalties."""
    return Scoring(
        match=draw(st.integers(1, 3)),
        mismatch=draw(st.integers(min_mismatch, 0)),
        gap_open=draw(st.integers(-4, -1)),
        gap_extend=draw(st.integers(-3, -1)),
    )


def sequences(min_size: int = 1, max_size: int = 24) -> st.SearchStrategy[bytes]:
    """An encoded sequence, biased towards repeats so that gap placement is ambiguous."""
    symbols = st.integers(0, ALPHABET_SIZE - 1)
    random = st.lists(symbols, min_size=min_size, max_size=max_size).map(bytes)
    repeated = st.tuples(
        st.lists(symbols, min_size=1, max_size=4),
        st.integers(min_size, max_size),
    ).map(lambda unit_and_len: bytes(unit_and_len[0][i % len(unit_and_len[0])] for i in range(unit_and_len[1])))
    return st.one_of(random, repeated)


@st.composite
def related_sequences(draw: st.DrawFn, *, max_blocks: int = 8, max_block: int = 14) -> tuple[bytes, bytes]:
    """Two sequences that share a diagonal made of alternating match runs and mismatch runs.

    This is the shape an HSP has, and the shape k-mer seeding depends on: independent random sequences over
    a four-letter alphabet almost never share a run long enough to seed.
    """
    blocks = draw(
        st.lists(st.tuples(st.booleans(), st.integers(1, max_block)), min_size=1, max_size=max_blocks),
    )
    seqa: list[int] = []
    seqb: list[int] = []
    for is_match, length in blocks:
        for _ in range(length):
            symbol = draw(st.integers(0, ALPHABET_SIZE - 1))
            seqa.append(symbol)
            seqb.append(symbol if is_match else (symbol + draw(st.integers(1, ALPHABET_SIZE - 1))) % ALPHABET_SIZE)
    # An unrelated prefix on either side moves the shared diagonal off the main one.
    prefix = st.lists(st.integers(0, ALPHABET_SIZE - 1), max_size=4)
    return bytes(draw(prefix) + seqa), bytes(draw(prefix) + seqb)


def gotoh_score(seqa: bytes, seqb: bytes, scoring: Scoring, mode: str) -> int:  # noqa: C901
    """The optimal score for `mode`, from the three-matrix Gotoh recurrence."""
    matrix = scoring.matrix
    len_a, len_b = len(seqa), len(seqb)
    # In which sequences are unaligned leading and trailing symbols free?
    free_a = mode in {"local", "overlap", "local_global"}
    free_b = mode in {"local", "overlap"}

    best = [[_UNREACHABLE] * (len_b + 1) for _ in range(len_a + 1)]
    b_gap = [[_UNREACHABLE] * (len_b + 1) for _ in range(len_a + 1)]  # ends with a symbol of A against a gap
    a_gap = [[_UNREACHABLE] * (len_b + 1) for _ in range(len_a + 1)]  # ends with a symbol of B against a gap
    best[0][0] = 0
    for i in range(1, len_a + 1):
        best[i][0] = 0 if free_a else scoring.gap_open + scoring.gap_extend * (i - 1)
        if not free_a:
            b_gap[i][0] = best[i][0]
    for j in range(1, len_b + 1):
        best[0][j] = 0 if free_b else scoring.gap_open + scoring.gap_extend * (j - 1)
        if not free_b:
            a_gap[0][j] = best[0][j]

    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            b_gap[i][j] = max(best[i - 1][j] + scoring.gap_open, b_gap[i - 1][j] + scoring.gap_extend)
            a_gap[i][j] = max(best[i][j - 1] + scoring.gap_open, a_gap[i][j - 1] + scoring.gap_extend)
            cell = max(best[i - 1][j - 1] + int(matrix[seqa[i - 1], seqb[j - 1]]), b_gap[i][j], a_gap[i][j])
            best[i][j] = max(cell, 0) if mode == "local" else cell

    last_row = [best[i][len_b] for i in range(1, len_a + 1)]
    last_col = [best[len_a][j] for j in range(1, len_b + 1)]
    if mode == "global":
        return best[len_a][len_b]
    if mode == "local":
        return max(max(row) for row in best)
    if mode == "local_global":
        return max(last_row)
    if mode == "overlap":
        return max(last_row + last_col)
    raise ValueError(mode)


def unit_scores(seqa: bytes, seqb: bytes, alignment: Alignment, scoring: Scoring) -> list[int]:
    """The alignment's score, split into its units: one per aligned pair, one per whole gap."""
    matrix = scoring.matrix
    units: list[int] = []
    for fragment in alignment.fragments:
        if fragment.fragment_type == FragmentType.Match:
            units.extend(
                int(matrix[seqa[fragment.sa_start + i], seqb[fragment.sb_start + i]]) for i in range(fragment.len)
            )
        else:
            units.append(scoring.gap_open + scoring.gap_extend * (fragment.len - 1))
    return units


def diagonal_scores(seqa: bytes, seqb: bytes, matrix: np.ndarray, diagonal: int) -> list[int]:
    """The substitution scores along one diagonal, where `diagonal` is `sa_start - sb_start`."""
    a_origin, b_origin = max(diagonal, 0), max(-diagonal, 0)
    length = min(len(seqa) - a_origin, len(seqb) - b_origin)
    return [int(matrix[seqa[a_origin + i], seqb[b_origin + i]]) for i in range(length)]


def diagonals(seqa: bytes, seqb: bytes) -> range:
    return range(-(len(seqb) - 1), len(seqa))


def best_ungapped_score(seqa: bytes, seqb: bytes, matrix: np.ndarray) -> int:
    """The best score of any ungapped local alignment: the maximum-sum run over every diagonal."""
    best = 0
    for diagonal in diagonals(seqa, seqb):
        running = 0
        for score in diagonal_scores(seqa, seqb, matrix, diagonal):
            running = max(running + score, 0)
            best = max(best, running)
    return best


def match_runs(seqa: bytes, seqb: bytes, diagonal: int, min_len: int) -> list[int]:
    """The lengths of the maximal runs of identical symbols on a diagonal that are at least `min_len` long."""
    a_origin, b_origin = max(diagonal, 0), max(-diagonal, 0)
    length = min(len(seqa) - a_origin, len(seqb) - b_origin)
    runs: list[int] = []
    run = 0
    for i in range(length + 1):
        if i < length and seqa[a_origin + i] == seqb[b_origin + i]:
            run += 1
            continue
        if run >= min_len:
            runs.append(run)
        run = 0
    return runs

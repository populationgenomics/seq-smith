"""Property tests: relationships that must hold for every input the strategies can build.

Each aligner is checked against a naive oracle and against the invariants its result type promises. A
property that fails today is marked as a strict expected failure with the defect it pins, and carries the
shrunk counterexample as an explicit example, so it fails the same way on every run and starts failing the
suite the moment the defect is fixed. `pytest --runxfail tests/test_properties.py` shows the failures.
"""

import itertools
from collections.abc import Callable

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from strategies import (
    ALPHABET,
    ALPHABET_SIZE,
    Scoring,
    best_ungapped_score,
    diagonal_scores,
    diagonals,
    gotoh_score,
    match_runs,
    related_sequences,
    scorings,
    sequences,
    unit_scores,
)

from seq_smith import (
    Alignment,
    FragmentType,
    encode,
    global_align,
    global_align_many,
    local_align,
    local_align_many,
    local_global_align,
    local_global_align_many,
    overlap_align,
    overlap_align_many,
    top_k_ungapped_local_align,
    top_k_ungapped_local_align_kmer,
    top_k_ungapped_local_align_many,
)

ALIGNERS: dict[str, Callable[..., Alignment]] = {
    "global": global_align,
    "local": local_align,
    "local_global": local_global_align,
    "overlap": overlap_align,
}
MANY_ALIGNERS: dict[str, Callable[..., list[Alignment]]] = {
    "global": global_align_many,
    "local": local_align_many,
    "local_global": local_global_align_many,
    "overlap": overlap_align_many,
}
MODES = list(ALIGNERS)

# More candidates than any pair of generated sequences can produce, so nothing is cut off by `k`.
EVERYTHING = 10_000
# No k-mer is common enough to be skipped.
NO_HIT_CAP = 10**9


def dna(text: str) -> bytes:
    return encode(text, ALPHABET)


def align(mode: str, seqa: bytes, seqb: bytes, scoring: Scoring) -> Alignment:
    return ALIGNERS[mode](seqa, seqb, scoring.matrix, scoring.gap_open, scoring.gap_extend)


def _one(mode: str) -> Callable[[bytes, bytes, Scoring], object]:
    return lambda seqa, seqb, scoring: align(mode, seqa, seqb, scoring)


def _many(mode: str) -> Callable[[bytes, bytes, Scoring], object]:
    return lambda seqa, seqb, scoring: MANY_ALIGNERS[mode](
        seqa,
        [seqb],
        scoring.matrix,
        scoring.gap_open,
        scoring.gap_extend,
    )


# Every function that scores a pair of sequences, called on one pair.
ENTRY_POINTS: dict[str, Callable[[bytes, bytes, Scoring], object]] = {
    **{mode: _one(mode) for mode in MODES},
    **{f"{mode}_many": _many(mode) for mode in MODES},
    "ungapped": lambda seqa, seqb, scoring: top_k_ungapped_local_align(seqa, seqb, scoring.matrix, EVERYTHING),
    "ungapped_many": lambda seqa, seqb, scoring: top_k_ungapped_local_align_many(
        seqa,
        [seqb],
        scoring.matrix,
        EVERYTHING,
    ),
    "ungapped_kmer": lambda seqa, seqb, scoring: top_k_ungapped_local_align_kmer(
        seqa,
        seqb,
        scoring.matrix,
        EVERYTHING,
        2,
        NO_HIT_CAP,
    ),
}


def spans(alignment: Alignment) -> tuple[tuple[int, int], tuple[int, int]]:
    """The half-open ranges of A and of B that a non-empty alignment covers."""
    first, last = alignment.fragments[0], alignment.fragments[-1]
    a_end = last.sa_start + (last.len if last.fragment_type != FragmentType.AGap else 0)
    b_end = last.sb_start + (last.len if last.fragment_type != FragmentType.BGap else 0)
    return (first.sa_start, a_end), (first.sb_start, b_end)


def summary(alignments: list[Alignment]) -> list[tuple[int, int, int, int]]:
    return [(a.score, a.fragments[0].sa_start, a.fragments[0].sb_start, a.fragments[0].len) for a in alignments]


def assert_stats_count_the_columns(seqa: bytes, seqb: bytes, alignment: Alignment) -> None:
    stats = alignment.stats
    # FragmentType is not hashable, so the census is keyed by position rather than by the enum.
    kinds = [FragmentType.Match, FragmentType.AGap, FragmentType.BGap]
    lengths = [0, 0, 0]
    identical = 0
    for fragment in alignment.fragments:
        lengths[kinds.index(fragment.fragment_type)] += fragment.len
        if fragment.fragment_type == FragmentType.Match:
            identical += sum(seqa[fragment.sa_start + i] == seqb[fragment.sb_start + i] for i in range(fragment.len))
    matched, a_gaps, b_gaps = lengths
    assert stats.num_a_gaps == a_gaps
    assert stats.num_b_gaps == b_gaps
    assert stats.num_exact_matches == identical
    assert stats.num_exact_matches + stats.num_positive_mismatches + stats.num_negative_mismatches == matched
    assert stats.len == sum(lengths)


# --- Gapped aligners ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@given(seqa=sequences(), seqb=sequences(), scoring=scorings())
def test_score_is_optimal(mode: str, seqa: bytes, seqb: bytes, scoring: Scoring) -> None:
    """The reported score is the optimum of the textbook recurrence."""
    assert align(mode, seqa, seqb, scoring).score == gotoh_score(seqa, seqb, scoring, mode)


@pytest.mark.parametrize("mode", MODES)
@given(seqa=sequences(), seqb=sequences(), scoring=scorings())
def test_fragments_are_a_path_that_earns_the_score(mode: str, seqa: bytes, seqb: bytes, scoring: Scoring) -> None:
    """The fragments stay inside both sequences, each starts where the last ended, and they sum to the score."""
    alignment = align(mode, seqa, seqb, scoring)
    assert sum(unit_scores(seqa, seqb, alignment, scoring)) == alignment.score

    for fragment in alignment.fragments:
        assert fragment.len > 0
        assert fragment.sa_start >= 0
        assert fragment.sb_start >= 0
        assert fragment.sa_start + (fragment.len if fragment.fragment_type != FragmentType.AGap else 0) <= len(seqa)
        assert fragment.sb_start + (fragment.len if fragment.fragment_type != FragmentType.BGap else 0) <= len(seqb)
    for previous, following in itertools.pairwise(alignment.fragments):
        a_end = previous.sa_start + (previous.len if previous.fragment_type != FragmentType.AGap else 0)
        b_end = previous.sb_start + (previous.len if previous.fragment_type != FragmentType.BGap else 0)
        assert (following.sa_start, following.sb_start) == (a_end, b_end)


@pytest.mark.parametrize("mode", ["global", "local_global", "overlap"])
@given(seqa=sequences(), seqb=sequences(), scoring=scorings())
def test_alignment_reaches_the_ends_its_mode_requires(mode: str, seqa: bytes, seqb: bytes, scoring: Scoring) -> None:
    """Global covers both sequences, local-global all of B, and an overlap starts and ends on a sequence end."""
    alignment = align(mode, seqa, seqb, scoring)
    (a_start, a_end), (b_start, b_end) = spans(alignment)
    if mode == "global":
        assert (a_start, a_end) == (0, len(seqa))
    if mode in {"global", "local_global"}:
        assert (b_start, b_end) == (0, len(seqb))
    if mode == "overlap":
        assert a_start == 0 or b_start == 0
        assert a_end == len(seqa) or b_end == len(seqb)


@pytest.mark.parametrize("mode", MODES)
@given(seqa=sequences(), seqb=sequences(), scoring=scorings())
def test_stats_count_the_columns(mode: str, seqa: bytes, seqb: bytes, scoring: Scoring) -> None:
    """The statistics are a census of the alignment's columns."""
    assert_stats_count_the_columns(seqa, seqb, align(mode, seqa, seqb, scoring))


@pytest.mark.parametrize("mode", MODES)
@given(seqa=sequences(), seqbs=st.lists(sequences(), max_size=5), scoring=scorings(), threads=st.integers(1, 3))
def test_many_agrees_with_one_at_a_time(
    mode: str,
    seqa: bytes,
    seqbs: list[bytes],
    scoring: Scoring,
    threads: int,
) -> None:
    """The parallel entry point returns what the single one does, in input order."""
    many = MANY_ALIGNERS[mode](seqa, seqbs, scoring.matrix, scoring.gap_open, scoring.gap_extend, num_threads=threads)
    singles = [align(mode, seqa, seqb, scoring) for seqb in seqbs]
    assert [(a.score, a.fragments) for a in many] == [(a.score, a.fragments) for a in singles]


@pytest.mark.xfail(
    strict=True,
    reason="local_align keeps zero-scoring flanks: traceback runs through cells that score exactly 0, "
    "and a later cell that ties the maximum replaces the earlier one",
)
@given(seqa=sequences(), seqb=sequences(), scoring=scorings())
@example(seqa=dna("ACGGG"), seqb=dna("ATGGG"), scoring=Scoring(1, -1, -2, -1))  # a leading flank: A, then a mismatch
@example(seqa=dna("GGGTA"), seqb=dna("GGGCA"), scoring=Scoring(1, -1, -2, -1))  # a trailing flank: a mismatch, then A
def test_local_alignment_has_no_worthless_flank(seqa: bytes, seqb: bytes, scoring: Scoring) -> None:
    """Trimming any prefix or suffix off a local alignment lowers its score.

    This is what Smith-Waterman promises: traceback stops at the first cell that scores zero, and the end is
    the first cell to reach the maximum. A flank that sums to zero or less is not part of the local alignment.
    """
    alignment = align("local", seqa, seqb, scoring)
    units = unit_scores(seqa, seqb, alignment, scoring)
    assert bool(units) == (alignment.score > 0), f"an alignment that scores {alignment.score} has units {units}"
    for cut in range(1, len(units)):
        assert sum(units[:cut]) > 0, f"the first {cut} units add nothing: {units}"
        assert sum(units[cut:]) > 0, f"the last {len(units) - cut} units add nothing: {units}"


@pytest.mark.xfail(
    strict=True,
    reason="a symbol outside the score matrix indexes it unchecked and panics, "
    "surfacing as pyo3_runtime.PanicException (a BaseException) instead of ValueError",
)
@pytest.mark.parametrize("entry_point", list(ENTRY_POINTS))
@given(
    seqa=sequences(),
    seqb=sequences(),
    scoring=scorings(),
    position=st.integers(0, 1000),
    symbol=st.integers(ALPHABET_SIZE, 255),
    in_a=st.booleans(),
)
@example(seqa=dna("A"), seqb=dna("A"), scoring=Scoring(1, -1, -2, -1), position=0, symbol=ALPHABET_SIZE, in_a=False)
def test_symbol_outside_the_matrix_is_a_value_error(  # noqa: PLR0913
    entry_point: str,
    seqa: bytes,
    seqb: bytes,
    scoring: Scoring,
    position: int,
    symbol: int,
    in_a: bool,
) -> None:
    """A sequence the matrix cannot score is rejected as bad input, like every other bad argument.

    The seeded scan only scores the diagonals it seeds, so a bad symbol elsewhere is silently accepted
    rather than panicking; that fails this property just the same.
    """
    target = bytearray(seqa if in_a else seqb)
    target[position % len(target)] = symbol
    seqa, seqb = (bytes(target), seqb) if in_a else (seqa, bytes(target))
    try:
        ENTRY_POINTS[entry_point](seqa, seqb, scoring)
    except ValueError:
        return
    except BaseException as error:  # noqa: BLE001
        raise AssertionError(f"raised {type(error).__name__}: {error}") from None
    raise AssertionError("accepted a symbol the matrix has no row for")


# --- Ungapped top-k ----------------------------------------------------------------------------------------


@given(pair=st.one_of(related_sequences(), st.tuples(sequences(), sequences())), scoring=scorings(min_mismatch=-3))
def test_top_ungapped_alignment_is_the_best_run_on_any_diagonal(pair: tuple[bytes, bytes], scoring: Scoring) -> None:
    """The first alignment scores what the maximum-sum run over every diagonal scores."""
    seqa, seqb = pair
    alignments = top_k_ungapped_local_align(seqa, seqb, scoring.matrix, 1)
    assert (alignments[0].score if alignments else 0) == best_ungapped_score(seqa, seqb, scoring.matrix)


@given(
    pair=st.one_of(related_sequences(), st.tuples(sequences(), sequences())),
    scoring=scorings(),
    k=st.integers(0, 12),
    filter_a=st.booleans(),
    filter_b=st.booleans(),
    threads=st.integers(1, 3),
)
def test_ungapped_alignments_are_ranked_valid_and_disjoint(  # noqa: PLR0913
    pair: tuple[bytes, bytes],
    scoring: Scoring,
    k: int,
    filter_a: bool,
    filter_b: bool,
    threads: int,
) -> None:
    """At most `k` single-fragment alignments, best first, each earning its score, none overlapping as asked."""
    seqa, seqb = pair
    alignments = top_k_ungapped_local_align(
        seqa,
        seqb,
        scoring.matrix,
        k,
        filter_overlap_a=filter_a,
        filter_overlap_b=filter_b,
    )
    assert len(alignments) <= k
    scores = [alignment.score for alignment in alignments]
    assert scores == sorted(scores, reverse=True)

    a_ranges, b_ranges = [], []
    for alignment in alignments:
        (fragment,) = alignment.fragments
        assert fragment.fragment_type == FragmentType.Match
        assert alignment.score > 0
        assert sum(unit_scores(seqa, seqb, alignment, scoring)) == alignment.score
        assert_stats_count_the_columns(seqa, seqb, alignment)
        a_ranges.append((fragment.sa_start, fragment.sa_start + fragment.len))
        b_ranges.append((fragment.sb_start, fragment.sb_start + fragment.len))
    for filtered, ranges in ((filter_a, a_ranges), (filter_b, b_ranges)):
        if filtered:
            ordered = sorted(ranges)
            assert all(end <= start for (_, end), (start, _) in itertools.pairwise(ordered))

    # A smaller k is a prefix of a larger one: the ranking does not depend on where it is cut.
    everything = top_k_ungapped_local_align(
        seqa,
        seqb,
        scoring.matrix,
        EVERYTHING,
        filter_overlap_a=filter_a,
        filter_overlap_b=filter_b,
    )
    assert summary(alignments) == summary(everything)[:k]

    # The parallel entry point returns the same ranking for each B, in input order, whatever the thread count.
    others = [seqb[::-1], seqa]
    via_many = top_k_ungapped_local_align_many(
        seqa,
        [seqb, *others],
        scoring.matrix,
        k,
        num_threads=threads,
        filter_overlap_a=filter_a,
        filter_overlap_b=filter_b,
    )
    singles = [
        top_k_ungapped_local_align(seqa, other, scoring.matrix, k, filter_overlap_a=filter_a, filter_overlap_b=filter_b)
        for other in others
    ]
    assert [summary(found) for found in via_many] == [summary(found) for found in [alignments, *singles]]


@pytest.mark.xfail(
    strict=True,
    reason="the result vector is allocated with capacity k up front, so a k far above the number of "
    "candidates panics with 'capacity overflow' instead of returning every candidate",
)
# Only values whose allocation request overflows are drawn. A k between "more than there are" and these
# makes the allocator abort the interpreter, which no test can report.
@given(pair=related_sequences(max_blocks=4), scoring=scorings(), k=st.integers(2**60, 2**63 - 1))
@example(pair=(dna("A"), dna("A")), scoring=Scoring(1, -1, -2, -1), k=2**62)
def test_k_beyond_the_candidates_returns_them_all(pair: tuple[bytes, bytes], scoring: Scoring, k: int) -> None:
    """`k` is a limit, not a size: asking for more alignments than exist returns the ones that do."""
    seqa, seqb = pair
    try:
        alignments = top_k_ungapped_local_align(seqa, seqb, scoring.matrix, k)
    except BaseException as error:  # noqa: BLE001
        raise AssertionError(f"raised {type(error).__name__}: {error}") from None
    assert summary(alignments) == summary(top_k_ungapped_local_align(seqa, seqb, scoring.matrix, EVERYTHING))


# --- K-mer seeded top-k ------------------------------------------------------------------------------------


@given(
    pair=related_sequences(),
    scoring=scorings(),
    k=st.integers(0, 12),
    kmer_size=st.integers(1, 8),
    max_hit_gap=st.integers(0, 12),
    filter_a=st.booleans(),
    filter_b=st.booleans(),
)
def test_seeding_disabled_is_the_exhaustive_scan(  # noqa: PLR0913
    pair: tuple[bytes, bytes],
    scoring: Scoring,
    k: int,
    kmer_size: int,
    max_hit_gap: int,
    filter_a: bool,
    filter_b: bool,
) -> None:
    """`min_kmer_hits_per_span=0` is documented as the exhaustive scan, whatever the other seeding knobs say."""
    seqa, seqb = pair
    seeded = top_k_ungapped_local_align_kmer(
        seqa,
        seqb,
        scoring.matrix,
        k,
        kmer_size,
        NO_HIT_CAP,
        max_hit_gap=max_hit_gap,
        min_kmer_hits_per_span=0,
        filter_overlap_a=filter_a,
        filter_overlap_b=filter_b,
    )
    exhaustive = top_k_ungapped_local_align(
        seqa,
        seqb,
        scoring.matrix,
        k,
        filter_overlap_a=filter_a,
        filter_overlap_b=filter_b,
    )
    assert summary(seeded) == summary(exhaustive)


@given(
    pair=related_sequences(),
    scoring=scorings(),
    kmer_size=st.integers(1, 5),
    max_hit_gap=st.integers(0, 12),
    min_hits=st.integers(1, 3),
)
def test_seeded_alignments_are_real_and_never_beat_the_exhaustive_scan(
    pair: tuple[bytes, bytes],
    scoring: Scoring,
    kmer_size: int,
    max_hit_gap: int,
    min_hits: int,
) -> None:
    """Seeding only ever loses alignments: what it returns earns its score and is ranked best first."""
    seqa, seqb = pair
    alignments = top_k_ungapped_local_align_kmer(
        seqa,
        seqb,
        scoring.matrix,
        EVERYTHING,
        kmer_size,
        NO_HIT_CAP,
        max_hit_gap=max_hit_gap,
        min_kmer_hits_per_span=min_hits,
        filter_overlap_a=False,
        filter_overlap_b=False,
    )
    scores = [alignment.score for alignment in alignments]
    assert scores == sorted(scores, reverse=True)
    on_diagonal: dict[int, list[tuple[int, int]]] = {}
    for alignment in alignments:
        (fragment,) = alignment.fragments
        assert sum(unit_scores(seqa, seqb, alignment, scoring)) == alignment.score
        # No run on the alignment's own diagonal scores more than the best run there.
        diagonal = fragment.sa_start - fragment.sb_start
        on_diagonal.setdefault(diagonal, []).append((fragment.sa_start, fragment.sa_start + fragment.len))
        running = best = 0
        for score in diagonal_scores(seqa, seqb, scoring.matrix, diagonal):
            running = max(running + score, 0)
            best = max(best, running)
        assert alignment.score <= best
    # Two spans on one diagonal never report the same stretch of it twice.
    for diagonal, ranges in on_diagonal.items():
        ordered = sorted(ranges)
        assert all(end <= start for (_, end), (start, _) in itertools.pairwise(ordered)), (diagonal, ordered)


@given(
    pair=related_sequences(),
    scoring=scorings(min_mismatch=-3),
    kmer_size=st.integers(1, 5),
    max_hit_gap=st.integers(0, 12),
)
# On the main diagonal: 6 matches, 5 mismatches, 2 matches, 3 mismatches, 10 matches. The first span's scan
# carries on through the 2 matches and stops in the mismatches after them; those 2 matches open the second
# span, which also holds the run of 10. Skipping that span because it starts before the scan stopped lost the run.
@example(
    pair=(dna("ACGTACGTACGTACGTACGTACGTAC"), dna("ACGTACACGTATATACACGTACGTAC")),
    scoring=Scoring(1, -1, -2, -1),
    kmer_size=2,
    max_hit_gap=6,
)
def test_every_seeded_match_run_is_reported(
    pair: tuple[bytes, bytes],
    scoring: Scoring,
    kmer_size: int,
    max_hit_gap: int,
) -> None:
    """A run of `L >= kmer_size` identical symbols seeds its diagonal, which then reports at least `L` matches.

    Every k-mer of the run is a hit, and extension cannot stop inside a run of matches, so some scan crosses
    the whole run and peaks at no less than the run is worth. This holds however the hits are grouped into
    spans, which is why it is stated without reference to `max_hit_gap`.
    """
    seqa, seqb = pair
    alignments = top_k_ungapped_local_align_kmer(
        seqa,
        seqb,
        scoring.matrix,
        EVERYTHING,
        kmer_size,
        NO_HIT_CAP,
        max_hit_gap=max_hit_gap,
        min_kmer_hits_per_span=1,
        filter_overlap_a=False,
        filter_overlap_b=False,
    )
    best_on: dict[int, int] = {}
    for alignment in alignments:
        (fragment,) = alignment.fragments
        diagonal = fragment.sa_start - fragment.sb_start
        best_on[diagonal] = max(best_on.get(diagonal, 0), alignment.score)

    for diagonal in diagonals(seqa, seqb):
        for run in match_runs(seqa, seqb, diagonal, kmer_size):
            assert best_on.get(diagonal, 0) >= run * scoring.match, (
                f"diagonal {diagonal} has a run of {run} matches but reports {best_on.get(diagonal, 0)}: "
                f"{summary(alignments)}"
            )

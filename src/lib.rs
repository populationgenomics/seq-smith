use numpy::ndarray::{Array1, Array2};
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3::wrap_pyfunction;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// Represents the type of an alignment fragment.
#[pyclass(eq, from_py_object)]
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
enum FragmentType {
    AGap = 0,
    BGap = 1,
    Match = 2,
}

/// Represents a single fragment within a sequence alignment.
///
/// Args:
///     fragment_type (FragmentType): The type of the fragment (e.g., Match, AGap, BGap).
///     sa_start (int): The starting position in sequence A.
///     sb_start (int): The starting position in sequence B.
///     len (int): The length of the fragment.
#[pyclass]
#[derive(PartialEq, Eq, Debug, Clone)]
struct AlignmentFragment {
    #[pyo3(get, set)]
    fragment_type: FragmentType,
    #[pyo3(get)]
    sa_start: i32,
    #[pyo3(get)]
    sb_start: i32,
    #[pyo3(get)]
    len: i32,
}

#[pymethods]
impl AlignmentFragment {
    #[new]
    fn new(fragment_type: FragmentType, sa_start: i32, sb_start: i32, len: i32) -> Self {
        AlignmentFragment {
            fragment_type,
            sa_start,
            sb_start,
            len,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "AlignmentFragment(fragment_type={:?}, sa_start={}, sb_start={}, len={})",
            self.fragment_type, self.sa_start, self.sb_start, self.len
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.fragment_type == other.fragment_type
            && self.sa_start == other.sa_start
            && self.sb_start == other.sb_start
            && self.len == other.len
    }
}

/// Represents detailed statistics about an alignment.
#[pyclass]
#[derive(Debug, Clone, Copy, Default)]
struct AlignmentStats {
    #[pyo3(get)]
    num_exact_matches: i32,
    #[pyo3(get)]
    num_positive_mismatches: i32,
    #[pyo3(get)]
    num_negative_mismatches: i32,
    #[pyo3(get)]
    num_a_gaps: i32,
    #[pyo3(get)]
    num_b_gaps: i32,
}

#[pymethods]
impl AlignmentStats {
    #[getter]
    fn len(&self) -> i32 {
        self.num_exact_matches
            + self.num_positive_mismatches
            + self.num_negative_mismatches
            + self.num_a_gaps
            + self.num_b_gaps
    }
}

/// Represents a complete sequence alignment.
///
/// Args:
///     fragments (list[AlignmentFragment]): A list of alignment fragments.
///     score (int): The total score of the alignment.
///     stats (AlignmentStats): Statistics about the alignment.
#[pyclass]
#[derive(Debug, Clone)]
struct Alignment {
    #[pyo3(get)]
    fragments: Vec<AlignmentFragment>,
    #[pyo3(get)]
    score: i32,
    #[pyo3(get)]
    stats: AlignmentStats,
}

/// Rejects a sequence holding a symbol the score matrix has no row for.
///
/// The aligners index the matrix with sequence bytes on their hot paths, so
/// this is the one place a bad symbol is caught and named.
fn check_symbols(name: &str, seq: &[u8], alphabet_size: usize) -> PyResult<()> {
    match seq
        .iter()
        .position(|&symbol| symbol as usize >= alphabet_size)
    {
        None => Ok(()),
        Some(pos) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "{name}[{pos}] is {}, but the score matrix only covers symbols below {alphabet_size}.",
            seq[pos]
        ))),
    }
}

struct AlignmentParams<'a> {
    sa: &'a Vec<u8>,
    sb: &'a Vec<u8>,
    score_matrix: &'a Array2<i32>,
    gap_open: i32,
    gap_extend: i32,
}

impl<'a> AlignmentParams<'a> {
    fn new(
        seqa: &'a Vec<u8>,
        seqb: &'a Vec<u8>,
        score_matrix: &'a Array2<i32>,
        gap_open: i32,
        gap_extend: i32,
    ) -> PyResult<Self> {
        if seqa.is_empty() || seqb.is_empty() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Input sequences cannot be empty.",
            ));
        }
        if score_matrix.ndim() != 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Score matrix must be 2-dimensional.",
            ));
        }
        let (rows, cols) = score_matrix.dim();
        if rows != cols {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Score matrix must be square.",
            ));
        }
        check_symbols("seqa", seqa, rows)?;
        check_symbols("seqb", seqb, rows)?;
        if gap_open >= 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Gap open penalty must be negative.",
            ));
        }
        if gap_extend >= 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Gap extend penalty must be negative.",
            ));
        }
        Ok(Self {
            sa: seqa,
            sb: seqb,
            score_matrix,
            gap_open,
            gap_extend,
        })
    }

    #[inline(always)]
    fn match_score(&self, row: usize, col: usize) -> i32 {
        self.score_matrix[[self.sa[col] as usize, self.sb[row] as usize]]
    }

    #[inline(always)]
    fn gap_cost(&self, gap_len: i32) -> i32 {
        if gap_len == 0 {
            0
        } else {
            self.gap_open
                .saturating_add(self.gap_extend.saturating_mul(gap_len - 1))
        }
    }
}

struct UngappedAlignmentParams<'a> {
    sa: &'a Vec<u8>,
    sb: &'a Vec<u8>,
    score_matrix: &'a Array2<i32>,
}

impl<'a> UngappedAlignmentParams<'a> {
    fn new(seqa: &'a Vec<u8>, seqb: &'a Vec<u8>, score_matrix: &'a Array2<i32>) -> PyResult<Self> {
        if seqa.is_empty() || seqb.is_empty() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Input sequences cannot be empty.",
            ));
        }
        if score_matrix.ndim() != 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Score matrix must be 2-dimensional.",
            ));
        }
        let (rows, cols) = score_matrix.dim();
        if rows != cols {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Score matrix must be square.",
            ));
        }
        check_symbols("seqa", seqa, rows)?;
        check_symbols("seqb", seqb, rows)?;
        Ok(Self {
            sa: seqa,
            sb: seqb,
            score_matrix,
        })
    }

    #[inline(always)]
    fn match_score(&self, row: usize, col: usize) -> i32 {
        self.score_matrix[[self.sa[col] as usize, self.sb[row] as usize]]
    }
}

struct AlignmentData {
    curr_score: Array1<i32>,
    prev_score: Array1<i32>,
    dir_matrix: Array2<Direction>,
    hgap_pos: Array1<i32>,
    hgap_score: Array1<i32>,
    vgap_pos: i32,
    vgap_score: i32,
}

impl AlignmentData {
    fn new(params: &AlignmentParams) -> Self {
        unsafe {
            Self {
                curr_score: Array1::uninit(params.sb.len()).assume_init(),
                prev_score: Array1::uninit(params.sb.len()).assume_init(),
                dir_matrix: Array2::uninit((params.sa.len(), params.sb.len())).assume_init(),
                hgap_pos: Array1::uninit(params.sb.len()).assume_init(),
                hgap_score: Array1::uninit(params.sb.len()).assume_init(),
                vgap_pos: -1,
                vgap_score: 0,
            }
        }
    }

    #[allow(dead_code)]
    fn debug_col_scores(&self, col: usize) {
        let sb_len = self.curr_score.len();
        let mut line = format!("[{}]", col);
        for row in 0..sb_len {
            let dir_char = match self.dir_matrix[[col, row]].kind() {
                DirectionKind::Match => "\\",
                DirectionKind::GapA(_) => "-",
                DirectionKind::GapB(_) => "|",
                DirectionKind::Stop => "*",
            };
            let score = self.curr_score[row];
            line.push_str(&format!(" {} {:<3}", dir_char, score));
        }
        eprintln!("{}", line);
    }

    #[inline(always)]
    fn swap_scores(&mut self) {
        std::mem::swap(&mut self.curr_score, &mut self.prev_score);
    }

    #[inline(always)]
    fn compute_cell(&self, row: usize, col: usize, mut score: i32) -> (i32, Direction) {
        let mut dir = Direction::MATCH;
        if score < self.vgap_score {
            score = self.vgap_score;
            dir = Direction::gap_a((row as i32).saturating_sub(self.vgap_pos));
        }
        if score < self.hgap_score[row] {
            score = self.hgap_score[row];
            dir = Direction::gap_b((col as i32).saturating_sub(self.hgap_pos[row]));
        }
        (score, dir)
    }

    #[inline(always)]
    fn compute_cell_clipped(&self, row: usize, col: usize, score: i32) -> (i32, Direction) {
        let (score, dir) = self.compute_cell(row, col, score);
        // A cell worth exactly zero is a stop too: whatever leads up to it
        // adds nothing, so a local alignment must not begin with it.
        if score <= 0 {
            (0, Direction::STOP)
        } else {
            (score, dir)
        }
    }

    #[inline(always)]
    fn update_gaps(&mut self, row: usize, col: usize, score: i32, params: &AlignmentParams) {
        if score.saturating_add(params.gap_open)
            >= self.vgap_score.saturating_add(params.gap_extend)
        {
            self.vgap_score = score.saturating_add(params.gap_open);
            self.vgap_pos = row as i32;
        } else {
            self.vgap_score = self.vgap_score.saturating_add(params.gap_extend);
        }
        if score.saturating_add(params.gap_open)
            >= self.hgap_score[row].saturating_add(params.gap_extend)
        {
            self.hgap_score[row] = score.saturating_add(params.gap_open);
            self.hgap_pos[row] = col as i32;
        } else {
            self.hgap_score[row] = self.hgap_score[row].saturating_add(params.gap_extend);
        }
    }

    #[inline(always)]
    fn write_cell(&mut self, row: usize, col: usize, score: i32, dir: Direction) {
        self.dir_matrix[[col, row]] = dir;
        self.curr_score[row] = score;
    }

    #[inline(always)]
    fn compute_and_write_cell(
        &mut self,
        row: usize,
        col: usize,
        match_score: i32,
    ) -> (i32, Direction) {
        let (score, dir) = self.compute_cell(row, col, match_score);
        self.write_cell(row, col, score, dir);
        (score, dir)
    }
}

#[derive(Clone, Copy, Debug)]
struct Direction(i32);

enum DirectionKind {
    Match,
    Stop,
    GapA(i32),
    GapB(i32),
}

impl Direction {
    const MATCH: Self = Self(0);
    const STOP: Self = Self(i32::MIN);

    #[inline(always)]
    fn gap_a(len: i32) -> Self {
        debug_assert!(len > 0);
        Self(-len)
    }

    #[inline(always)]
    fn gap_b(len: i32) -> Self {
        debug_assert!(len > 0);
        Self(len)
    }

    #[inline(always)]
    fn kind(&self) -> DirectionKind {
        match self.0 {
            0 => DirectionKind::Match,
            i32::MIN => DirectionKind::Stop,
            val if val < 0 => DirectionKind::GapA(-val),
            val => DirectionKind::GapB(val),
        }
    }
}

fn traceback(
    data: &AlignmentData,
    params: &AlignmentParams,
    s_col: usize,
    s_row: usize,
    global_a: bool,
    global_b: bool,
) -> (Vec<AlignmentFragment>, AlignmentStats) {
    let mut result = Vec::new();
    let mut stats = AlignmentStats::default();

    let mut s_col = s_col as i32;
    let mut s_row = s_row as i32;
    let mut d_kind = DirectionKind::Match;

    while s_col >= 0 && s_row >= 0 {
        d_kind = data.dir_matrix[[s_col as usize, s_row as usize]].kind();

        let mut temp = AlignmentFragment {
            fragment_type: FragmentType::Match,
            sa_start: 0,
            sb_start: 0,
            len: 0,
        };

        match d_kind {
            DirectionKind::Stop => break,
            DirectionKind::GapA(len) => {
                s_row -= len;
                temp.fragment_type = FragmentType::AGap;
                temp.len = len;
                stats.num_a_gaps += len;
            }
            DirectionKind::GapB(len) => {
                s_col -= len;
                temp.fragment_type = FragmentType::BGap;
                temp.len = len;
                stats.num_b_gaps += len;
            }
            DirectionKind::Match => {
                let mut count = 0;
                loop {
                    // Statistics calculation
                    if params.sa[s_col as usize] == params.sb[s_row as usize] {
                        stats.num_exact_matches += 1;
                    } else {
                        let score = params.match_score(s_row as usize, s_col as usize);
                        if score > 0 {
                            stats.num_positive_mismatches += 1;
                        } else {
                            stats.num_negative_mismatches += 1;
                        }
                    }

                    s_col -= 1;
                    s_row -= 1;
                    count += 1;
                    if s_col < 0 || s_row < 0 {
                        break;
                    }
                    if !matches!(
                        data.dir_matrix[[s_col as usize, s_row as usize]].kind(),
                        DirectionKind::Match
                    ) {
                        break;
                    }
                }
                temp.fragment_type = FragmentType::Match;
                temp.len = count;
            }
        }
        temp.sa_start = s_col + 1;
        temp.sb_start = s_row + 1;
        result.push(temp);
    }

    if !matches!(d_kind, DirectionKind::Stop) {
        if global_b && s_row >= 0 {
            result.push(AlignmentFragment {
                fragment_type: FragmentType::AGap,
                sa_start: 0,
                sb_start: 0,
                len: s_row + 1,
            });
            stats.num_a_gaps += s_row + 1;
        }
        if global_a && s_col >= 0 {
            result.push(AlignmentFragment {
                fragment_type: FragmentType::BGap,
                sa_start: 0,
                sb_start: 0,
                len: s_col + 1,
            });
            stats.num_b_gaps += s_col + 1;
        }
    }
    result.reverse();
    (result, stats)
}

fn _local_align_core(params: AlignmentParams) -> PyResult<Alignment> {
    let mut data = AlignmentData::new(&params);

    let mut max_score = 0;
    let mut max_row = 0;
    let mut max_col = 0;

    // The first cell to reach the maximum ends the alignment. Taking a later
    // cell that ties it would keep any tail that adds nothing.
    let mut update_max_score = |score: i32, row: usize, col: usize| {
        if score > max_score {
            max_row = row;
            max_col = col;
            max_score = score;
        }
    };

    for row in 0..params.sb.len() {
        data.hgap_pos[row] = -1;
        data.hgap_score[row] = params.gap_open;
        data.prev_score[row] = 0;
    }

    for col in 0..params.sa.len() {
        data.vgap_pos = -1;
        data.vgap_score = params.gap_open;

        let (score, dir) = data.compute_cell_clipped(0, col, params.match_score(0, col));
        update_max_score(score, 0, col);
        data.write_cell(0, col, score, dir);
        data.update_gaps(0, col, score, &params);

        for row in 1..params.sb.len() {
            let match_score = data.prev_score[row - 1].saturating_add(params.match_score(row, col));
            let (score, dir) = data.compute_cell_clipped(row, col, match_score);
            update_max_score(score, row, col);
            data.write_cell(row, col, score, dir);
            data.update_gaps(row, col, score, &params);
        }
        data.swap_scores();
    }

    let (fragments, stats) = traceback(&data, &params, max_col, max_row, false, false);

    Ok(Alignment {
        fragments,
        score: max_score,
        stats,
    })
}

/// Performs a local alignment between two sequences using the Smith-Waterman algorithm.
///
/// Args:
///     seqa (bytes): The first sequence as a byte array.
///     seqb (bytes): The second sequence as a byte array.
///     score_matrix (numpy.ndarray): A 2D numpy array representing the scoring matrix.
///     gap_open (int): The penalty for opening a gap. Must be negative.
///     gap_extend (int): The penalty for extending a gap. Must be negative.
///
/// Raises:
///     ValueError: If any of the following are true:
///         * input sequences are empty
///         * gap penalties are not negative.
///         * score matrix is not 2-dimensional and square.
///
/// Returns:
///     Alignment: An Alignment object containing the score and alignment fragments.
#[pyfunction]
fn local_align<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqb: &Bound<'py, PyBytes>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
) -> PyResult<Alignment> {
    let seqa = seqa.as_bytes().to_vec();
    let seqb = seqb.as_bytes().to_vec();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        let params = AlignmentParams::new(&seqa, &seqb, &score_matrix, gap_open, gap_extend)?;
        _local_align_core(params)
    })
}

/// Performs local alignment of one sequence against many sequences in parallel.
#[pyfunction]
#[pyo3(signature = (seqa, seqbs, score_matrix, gap_open, gap_extend, num_threads=None))]
fn local_align_many<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqbs: Vec<Bound<'py, PyBytes>>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
    num_threads: Option<usize>,
) -> PyResult<Vec<Alignment>> {
    let seqa = seqa.as_bytes().to_vec();
    let seqbs: Vec<Vec<u8>> = seqbs.iter().map(|s| s.as_bytes().to_vec()).collect();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        _align_many_core(
            seqa,
            seqbs,
            score_matrix,
            gap_open,
            gap_extend,
            num_threads,
            _local_align_core,
        )
    })
}

fn _global_align_core(params: AlignmentParams) -> PyResult<Alignment> {
    let mut data = AlignmentData::new(&params);

    for row in 0..params.sb.len() {
        let score = params.gap_cost(row as i32 + 1);
        data.prev_score[row] = score;
        data.hgap_pos[row] = -1;
        data.hgap_score[row] = score.saturating_add(params.gap_open);
    }

    for col in 0..params.sa.len() {
        data.vgap_pos = -1;
        data.vgap_score = params
            .gap_cost(col as i32 + 1)
            .saturating_add(params.gap_open);

        let match_score = params
            .match_score(0, col)
            .saturating_add(params.gap_cost(col as i32));

        let (score, _) = data.compute_and_write_cell(0, col, match_score);
        data.update_gaps(0, col, score, &params);

        for row in 1..params.sb.len() {
            let match_score = data.prev_score[row - 1].saturating_add(params.match_score(row, col));
            let (score, _) = data.compute_and_write_cell(row, col, match_score);
            data.update_gaps(row, col, score, &params);
        }
        data.swap_scores();
    }

    let final_score = data.prev_score[params.sb.len() - 1];
    let (fragments, stats) = traceback(
        &data,
        &params,
        params.sa.len() - 1,
        params.sb.len() - 1,
        true,
        true,
    );

    Ok(Alignment {
        fragments,
        score: final_score,
        stats,
    })
}

/// Performs a global alignment between two sequences using the Needleman-Wunsch algorithm.
///
/// Args:
///     seqa (bytes): The first sequence as a byte array.
///     seqb (bytes): The second sequence as a byte array.
///     score_matrix (numpy.ndarray): A 2D numpy array representing the scoring matrix.
///     gap_open (int): The penalty for opening a gap. Must be negative.
///     gap_extend (int): The penalty for extending a gap. Must be negative.
///
/// Raises:
///     ValueError: If any of the following are true:
///         * input sequences are empty
///         * gap penalties are not negative.
///         * score matrix is not 2-dimensional and square.
///
/// Returns:
///     Alignment: An Alignment object containing the score and alignment fragments.
#[pyfunction]
fn global_align<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqb: &Bound<'py, PyBytes>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
) -> PyResult<Alignment> {
    let seqa = seqa.as_bytes().to_vec();
    let seqb = seqb.as_bytes().to_vec();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        let params = AlignmentParams::new(&seqa, &seqb, &score_matrix, gap_open, gap_extend)?;
        _global_align_core(params)
    })
}

/// Performs global alignment of one sequence against many sequences in parallel.
#[pyfunction]
#[pyo3(signature = (seqa, seqbs, score_matrix, gap_open, gap_extend, num_threads=None))]
fn global_align_many<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqbs: Vec<Bound<'py, PyBytes>>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
    num_threads: Option<usize>,
) -> PyResult<Vec<Alignment>> {
    let seqa = seqa.as_bytes().to_vec();
    let seqbs: Vec<Vec<u8>> = seqbs.iter().map(|s| s.as_bytes().to_vec()).collect();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        _align_many_core(
            seqa,
            seqbs,
            score_matrix,
            gap_open,
            gap_extend,
            num_threads,
            _global_align_core,
        )
    })
}

fn _local_global_align_core(params: AlignmentParams) -> PyResult<Alignment> {
    let mut data = AlignmentData::new(&params);

    let mut max_score = i32::MIN;
    let mut max_row = 0;
    let mut max_col = 0;

    for row in 0..params.sb.len() {
        let score = params.gap_cost(row as i32 + 1);
        data.prev_score[row] = score;
        data.hgap_pos[row] = -1;
        data.hgap_score[row] = score.saturating_add(params.gap_open);
    }

    for col in 0..params.sa.len() {
        data.vgap_pos = -1;
        data.vgap_score = params.gap_open;

        let (score, _) = data.compute_and_write_cell(0, col, params.match_score(0, col));
        data.update_gaps(0, col, score, &params);

        for row in 1..params.sb.len() {
            let match_score = data.prev_score[row - 1].saturating_add(params.match_score(row, col));
            let (score, _) = data.compute_and_write_cell(row, col, match_score);
            data.update_gaps(row, col, score, &params);
        }

        if data.curr_score[params.sb.len() - 1] >= max_score {
            max_row = params.sb.len() - 1;
            max_col = col;
            max_score = data.curr_score[params.sb.len() - 1];
        }
        data.swap_scores();
    }

    let (fragments, stats) = traceback(&data, &params, max_col, max_row, false, true);

    Ok(Alignment {
        fragments,
        score: max_score,
        stats,
    })
}

/// Performs a local-global alignment. This alignment finds the best local alignment of `seqa`
/// within `seqb`, but `seqb` must be aligned globally.
///
/// Args:
///     seqa (bytes): The first sequence as a byte array.
///     seqb (bytes): The second sequence as a byte array.
///     score_matrix (numpy.ndarray): A 2D numpy array representing the scoring matrix.
///     gap_open (int): The penalty for opening a gap. Must be negative.
///     gap_extend (int): The penalty for extending a gap. Must be negative.
///
/// Raises:
///     ValueError: If any of the following are true:
///         * input sequences are empty
///         * gap penalties are not negative.
///         * score matrix is not 2-dimensional and square.
///
/// Returns:
///     Alignment: An Alignment object containing the score and alignment fragments.
#[pyfunction]
fn local_global_align<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqb: &Bound<'py, PyBytes>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
) -> PyResult<Alignment> {
    let seqa = seqa.as_bytes().to_vec();
    let seqb = seqb.as_bytes().to_vec();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        let params = AlignmentParams::new(&seqa, &seqb, &score_matrix, gap_open, gap_extend)?;
        _local_global_align_core(params)
    })
}

/// Performs local-global alignment of one sequence against many sequences in parallel.
#[pyfunction]
#[pyo3(signature = (seqa, seqbs, score_matrix, gap_open, gap_extend, num_threads=None))]
fn local_global_align_many<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqbs: Vec<Bound<'py, PyBytes>>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
    num_threads: Option<usize>,
) -> PyResult<Vec<Alignment>> {
    let seqa = seqa.as_bytes().to_vec();
    let seqbs: Vec<Vec<u8>> = seqbs.iter().map(|s| s.as_bytes().to_vec()).collect();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        _align_many_core(
            seqa,
            seqbs,
            score_matrix,
            gap_open,
            gap_extend,
            num_threads,
            _local_global_align_core,
        )
    })
}

fn _overlap_align_core(params: AlignmentParams) -> PyResult<Alignment> {
    // An overlap alignment must start on the bottom or right edge of the DP matrix.
    // Gaps at the start are not penalized.

    let mut data = AlignmentData::new(&params);

    let mut max_score = i32::MIN;
    let mut max_row = -1;
    let mut max_col = -1;

    let mut update_max_score = |score: i32, row: usize, col: usize| {
        if score >= max_score {
            max_row = row as i32;
            max_col = col as i32;
            max_score = score;
        }
    };

    for row in 0..params.sb.len() {
        data.prev_score[row] = 0;
        data.hgap_pos[row] = -1;
        data.hgap_score[row] = params.gap_open;
    }

    for col in 0..params.sa.len() {
        data.vgap_pos = -1;
        data.vgap_score = params.gap_open;

        let (score, dir) = data.compute_cell(0, col, params.match_score(0, col));

        data.write_cell(0, col, score, dir);
        data.update_gaps(0, col, score, &params);

        for row in 1..params.sb.len() {
            let match_score = data.prev_score[row - 1].saturating_add(params.match_score(row, col));
            let (score, dir) = data.compute_cell(row, col, match_score);

            data.write_cell(row, col, score, dir);
            data.update_gaps(row, col, score, &params);
        }
        update_max_score(
            data.curr_score[params.sb.len() - 1],
            params.sb.len() - 1,
            col,
        );
        data.swap_scores();
    }
    for row in 0..params.sb.len() {
        update_max_score(data.prev_score[row], row, params.sa.len() - 1);
    }

    if max_score == i32::MIN {
        return Ok(Alignment {
            fragments: Vec::new(),
            score: 0,
            stats: AlignmentStats::default(),
        });
    }
    let (fragments, stats) = traceback(
        &data,
        &params,
        max_col as usize,
        max_row as usize,
        false,
        false,
    );

    Ok(Alignment {
        fragments,
        score: max_score,
        stats,
    })
}

/// Performs an overlap alignment between two sequences.
///
/// This alignment type does not penalize gaps at the start or end of either sequence,
/// making it suitable for finding overlaps between sequences.
///
/// Args:
///     seqa (bytes): The first sequence as a byte array.
///     seqb (bytes): The second sequence as a byte array.
///     score_matrix (numpy.ndarray): A 2D numpy array representing the scoring matrix.
///     gap_open (int): The penalty for opening a gap. Must be negative.
///     gap_extend (int): The penalty for extending a gap. Must be negative.
///
/// Raises:
///     ValueError: If any of the following are true:
///         * input sequences are empty
///         * gap penalties are not negative.
///         * score matrix is not 2-dimensional and square.
///
/// Returns:
///     Alignment: An Alignment object containing the score and alignment fragments.
#[pyfunction]
fn overlap_align<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqb: &Bound<'py, PyBytes>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
) -> PyResult<Alignment> {
    let seqa = seqa.as_bytes().to_vec();
    let seqb = seqb.as_bytes().to_vec();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        let params = AlignmentParams::new(&seqa, &seqb, &score_matrix, gap_open, gap_extend)?;
        _overlap_align_core(params)
    })
}

/// Performs overlap alignment of one sequence against many sequences in parallel.
#[pyfunction]
#[pyo3(signature = (seqa, seqbs, score_matrix, gap_open, gap_extend, num_threads=None))]
fn overlap_align_many<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqbs: Vec<Bound<'py, PyBytes>>,
    score_matrix: PyReadonlyArray2<i32>,
    gap_open: i32,
    gap_extend: i32,
    num_threads: Option<usize>,
) -> PyResult<Vec<Alignment>> {
    let seqa = seqa.as_bytes().to_vec();
    let seqbs: Vec<Vec<u8>> = seqbs.iter().map(|s| s.as_bytes().to_vec()).collect();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        _align_many_core(
            seqa,
            seqbs,
            score_matrix,
            gap_open,
            gap_extend,
            num_threads,
            _overlap_align_core,
        )
    })
}

fn _align_many_core<F>(
    seqa: Vec<u8>,
    seqbs: Vec<Vec<u8>>,
    score_matrix: Array2<i32>,
    gap_open: i32,
    gap_extend: i32,
    num_threads: Option<usize>,
    align_func: F,
) -> PyResult<Vec<Alignment>>
where
    F: Fn(AlignmentParams) -> PyResult<Alignment> + Sync + Send,
{
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads.unwrap_or(0)) // 0 tells rayon to use a default number of threads
        .build()
        .map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Failed to create thread pool: {}",
                e
            ))
        })?;

    pool.install(|| {
        seqbs
            .into_par_iter()
            .map(|seqb| {
                let params =
                    AlignmentParams::new(&seqa, &seqb, &score_matrix, gap_open, gap_extend)?;
                align_func(params)
            })
            .collect()
    })
}

#[derive(Eq, PartialEq)]
struct Candidate {
    score: i32,
    sa_start: usize,
    sb_start: usize,
    len: usize,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .cmp(&other.score)
            .then_with(|| self.sa_start.cmp(&other.sa_start))
            .then_with(|| self.sb_start.cmp(&other.sb_start))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_candidate(
    candidates: &mut BinaryHeap<Candidate>,
    score: i32,
    sa_start: usize,
    sb_start: usize,
    len: usize,
) {
    if score > 0 {
        candidates.push(Candidate {
            score,
            sa_start,
            sb_start,
            len,
        });
    }
}

// Smith-Waterman-style positive-segment scan along a single diagonal of the
// (sb x sa) grid, pushing every positive HSP peak it finds into `candidates`.
// The diagonal starts at (start_row, start_col) and runs for `max_len` cells.
#[inline]
// Backward walk from `span_start` along the diagonal, returning the position
// at which a forward Kadane scan -- started fresh with curr_score = 0 -- will
// reproduce the same peak as a full forward scan from position 0.  This is
// the offset where the backward-cumulative sum reached its maximum.
//
// Termination rule (X-drop): stop when `back_sum < back_max - x_drop`.  A
// pure zero-crossing rule (`back_sum < 0`) is too tight: a lead-in of the
// form "(k-1) matches, 1 mismatch, k matches, ..." dips back_sum to -1
// transiently before climbing higher.  Reusing `max_hit_gap` as the X-drop
// budget keeps a single user-facing knob: "how many missing bytes am I
// willing to tunnel through to extend a seeded region?"
fn backward_to_kadane_reset(
    params: &UngappedAlignmentParams,
    origin_row: usize,
    origin_col: usize,
    floor: usize,
    span_start: usize,
    x_drop: i32,
) -> usize {
    let mut back_sum: i32 = 0;
    let mut back_max: i32 = 0;
    let mut new_start: usize = span_start;
    let mut p: usize = span_start;
    // Everything before `floor` was scanned by an earlier span on this
    // diagonal and ended in a reset, so walking into it could only report
    // the same segment twice.
    while p > floor {
        p -= 1;
        let val = params.match_score(origin_row + p, origin_col + p);
        back_sum += val;
        if back_sum > back_max {
            back_max = back_sum;
            new_start = p;
        }
        if back_sum < back_max - x_drop {
            break;
        }
    }
    new_start
}

// Per-span variant of `process_diagonal_into_candidates`.  Extends the span
// backward to the nearest Kadane reset point (cf. `backward_to_kadane_reset`),
// then runs the same positive-segment scan forward, terminating at the first
// Kadane reset that occurs at-or-past `span_end`.  Returns the position
// along the diagonal at or past which the next span on the same diagonal
// may safely be processed (= one past the position where Kadane reset, or
// `max_len` if no reset occurred after `span_end`).
#[allow(clippy::too_many_arguments)]
fn process_span_into_candidates(
    params: &UngappedAlignmentParams,
    candidates: &mut BinaryHeap<Candidate>,
    origin_row: usize,
    origin_col: usize,
    max_len: usize,
    floor: usize,
    span_start: usize,
    span_end: usize,
    x_drop: i32,
) -> usize {
    let new_start =
        backward_to_kadane_reset(params, origin_row, origin_col, floor, span_start, x_drop);

    let mut curr_score: i32 = 0;
    let mut segment_start_idx: usize = new_start;
    let mut peak_score: i32 = 0;
    let mut peak_idx: usize = new_start;
    for i in new_start..max_len {
        let val = params.match_score(origin_row + i, origin_col + i);
        if curr_score == 0 && val <= 0 {
            continue;
        }
        if curr_score == 0 {
            segment_start_idx = i;
        }
        curr_score += val;
        if curr_score <= 0 {
            push_candidate(
                candidates,
                peak_score,
                origin_col + segment_start_idx,
                origin_row + segment_start_idx,
                peak_idx - segment_start_idx + 1,
            );
            curr_score = 0;
            peak_score = 0;
            if i >= span_end {
                // Past the span's last hit and Kadane has just reset --
                // safe to stop and resume from the next position.
                return i + 1;
            }
        } else if curr_score > peak_score {
            peak_score = curr_score;
            peak_idx = i;
        }
    }
    if peak_score > 0 {
        push_candidate(
            candidates,
            peak_score,
            origin_col + segment_start_idx,
            origin_row + segment_start_idx,
            peak_idx - segment_start_idx + 1,
        );
    }
    max_len
}

fn process_diagonal_into_candidates(
    params: &UngappedAlignmentParams,
    candidates: &mut BinaryHeap<Candidate>,
    start_row: usize,
    start_col: usize,
    max_len: usize,
) {
    let mut curr_score: i32 = 0;
    let mut segment_start_idx: usize = 0; // index along diagonal where current positive segment started
    let mut peak_score: i32 = 0;
    let mut peak_idx: usize = 0; // index along diagonal where peak occurred

    for i in 0..max_len {
        let row = start_row + i;
        let col = start_col + i;
        let val = params.match_score(row, col);

        if curr_score == 0 && val <= 0 {
            continue;
        }
        if curr_score == 0 {
            segment_start_idx = i;
        }

        curr_score += val;

        if curr_score <= 0 {
            push_candidate(
                candidates,
                peak_score,
                start_col + segment_start_idx,
                start_row + segment_start_idx,
                peak_idx - segment_start_idx + 1,
            );
            curr_score = 0;
            peak_score = 0;
        } else if curr_score > peak_score {
            peak_score = curr_score;
            peak_idx = i;
        }
    }
    push_candidate(
        candidates,
        peak_score,
        start_col + segment_start_idx,
        start_row + segment_start_idx,
        peak_idx - segment_start_idx + 1,
    );
}

// Pop top-k highest-scoring candidates from the heap, dropping any that overlap
// an already-accepted candidate on the A and/or B axis.  Returns Alignments in
// score-descending order.
fn select_top_k_with_overlap_filter(
    params: &UngappedAlignmentParams,
    mut candidates: BinaryHeap<Candidate>,
    k: usize,
    filter_overlap_a: bool,
    filter_overlap_b: bool,
) -> Vec<Alignment> {
    // `k` is the caller's upper bound, not a size: never reserve more than there are candidates.
    let mut alignments: Vec<Alignment> = Vec::with_capacity(k.min(candidates.len()));

    while alignments.len() < k {
        if let Some(candidate) = candidates.pop() {
            // Check overlap
            let sa_end = candidate.sa_start + candidate.len;
            let sb_end = candidate.sb_start + candidate.len;

            let overlap = alignments.iter().any(|prev| {
                let p_sa_start = prev.fragments[0].sa_start as usize;
                let p_sb_start = prev.fragments[0].sb_start as usize;
                let p_sa_end = p_sa_start + prev.fragments[0].len as usize;
                let p_sb_end = p_sb_start + prev.fragments[0].len as usize;

                // Overlap in A?
                let overlaps_a =
                    filter_overlap_a && candidate.sa_start < p_sa_end && sa_end > p_sa_start;
                // Overlap in B?
                let overlaps_b =
                    filter_overlap_b && candidate.sb_start < p_sb_end && sb_end > p_sb_start;

                overlaps_a || overlaps_b
            });

            if !overlap {
                // Construct Alignment
                let mut stats = AlignmentStats::default();
                for i in 0..candidate.len {
                    let r = candidate.sb_start + i;
                    let c = candidate.sa_start + i;
                    if params.sb[r] == params.sa[c] {
                        stats.num_exact_matches += 1;
                    } else if params.match_score(r, c) > 0 {
                        stats.num_positive_mismatches += 1;
                    } else {
                        stats.num_negative_mismatches += 1;
                    }
                }

                alignments.push(Alignment {
                    fragments: vec![AlignmentFragment {
                        fragment_type: FragmentType::Match,
                        sa_start: candidate.sa_start as i32,
                        sb_start: candidate.sb_start as i32,
                        len: candidate.len as i32,
                    }],
                    score: candidate.score,
                    stats,
                });
            }
        } else {
            break;
        }
    }

    alignments
}

fn _top_k_ungapped_local_align_core(
    params: UngappedAlignmentParams,
    k: usize,
    filter_overlap_a: bool,
    filter_overlap_b: bool,
) -> PyResult<Vec<Alignment>> {
    let sa_len = params.sa.len();
    let sb_len = params.sb.len();

    let mut candidates: BinaryHeap<Candidate> = BinaryHeap::new();

    // Diagonals starting at first row (row=0, col=0..sa_len)
    for start_col in 0..sa_len {
        let max_len = std::cmp::min(sa_len - start_col, sb_len);
        process_diagonal_into_candidates(&params, &mut candidates, 0, start_col, max_len);
    }

    // Diagonals starting at first column (row=1..sb_len, col=0)
    for start_row in 1..sb_len {
        let max_len = std::cmp::min(sa_len, sb_len - start_row);
        process_diagonal_into_candidates(&params, &mut candidates, start_row, 0, max_len);
    }

    Ok(select_top_k_with_overlap_filter(
        &params,
        candidates,
        k,
        filter_overlap_a,
        filter_overlap_b,
    ))
}

// K-mer-seeded variant of `_top_k_ungapped_local_align_core`.  Builds an exact-
// match k-mer index of `seqa`, finds every k-mer hit between `seqa` and `seqb`,
// and runs the diagonal positive-segment scan only on diagonals that contain
// at least one such hit.  Skips diagonals where no k-mer of length `kmer_size`
// matches between the two sequences, which is the source of the speedup over
// the all-diagonals scan.
//
// Correctness: an HSP on a diagonal is found iff at least one window of
// `kmer_size` consecutive exact-match bytes lies on that diagonal between the
// two sequences.  HSPs whose match runs are all strictly shorter than
// `kmer_size` are missed.  For text alphabets and `kmer_size <= 5`, this only
// occurs at very small HSP scores.
#[allow(clippy::too_many_arguments)]
fn _top_k_ungapped_local_align_kmer_core(
    params: UngappedAlignmentParams,
    k: usize,
    kmer_size: usize,
    max_hits_per_kmer: usize,
    max_hit_gap: usize,
    min_kmer_hits_per_span: usize,
    filter_overlap_a: bool,
    filter_overlap_b: bool,
) -> PyResult<Vec<Alignment>> {
    if kmer_size == 0 || kmer_size > 8 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "kmer_size must be in [1, 8]",
        ));
    }

    // `min_kmer_hits_per_span == 0` is the escape hatch: skip the k-mer pass
    // entirely and fall back to the exhaustive all-diagonals scan.  Gives
    // callers a single entry point that can degrade gracefully when the k-mer
    // seeding is unsafe (very short sequences, very small alphabets, or when
    // the caller needs exhaustive coverage of HSPs whose match runs are all
    // shorter than `kmer_size`).
    if min_kmer_hits_per_span == 0 {
        return _top_k_ungapped_local_align_core(params, k, filter_overlap_a, filter_overlap_b);
    }

    let sa_len = params.sa.len();
    let sb_len = params.sb.len();

    if sa_len < kmer_size || sb_len < kmer_size {
        return Ok(Vec::new());
    }

    // Pack a k-mer of size <= 8 into a u64.  The mask isolates the active bytes.
    let kmer_mask: u64 = if kmer_size == 8 {
        u64::MAX
    } else {
        (1u64 << (8 * kmer_size)) - 1
    };

    // K-mer index of seqa: rolling-hashed k-mer -> positions in sa.
    let mut kmer_index: HashMap<u64, Vec<u32>> = HashMap::new();
    {
        let mut rolling: u64 = 0;
        for (i, &byte) in params.sa.iter().enumerate() {
            rolling = ((rolling << 8) | (byte as u64)) & kmer_mask;
            if i + 1 >= kmer_size {
                let pos = (i + 1 - kmer_size) as u32;
                kmer_index.entry(rolling).or_default().push(pos);
            }
        }
    }

    // Walk seqb's k-mers and emit closed spans per diagonal.  A "span" is a
    // cluster of consecutive k-mer hits on the same diagonal in which no two
    // adjacent hits are more than `max_hit_gap` positions apart.  Diagonals
    // are indexed as `diag_idx = sa_pos - sb_pos + (sb_len - 1)`, mapping
    // the [-(sb_len-1), sa_len-1] range to [0, sa_len + sb_len - 2].
    //
    // Per-diagonal open span state (`count == 0` is the "no open span"
    // sentinel) plus a global Vec for closed spans.  Open-span state is
    // ~1.7 MB at n = m = 73K.
    #[derive(Clone, Copy)]
    struct OpenSpan {
        count: u32,
        start_pos: u32,
        last_pos: u32,
    }
    #[derive(Clone, Copy)]
    struct ClosedSpan {
        diag_idx: u32,
        start_pos: u32,
        end_pos: u32,
        count: u32,
    }
    let num_diagonals = sa_len + sb_len - 1;
    let diag_offset = (sb_len - 1) as i64;
    let mut open_spans: Vec<OpenSpan> = vec![
        OpenSpan {
            count: 0,
            start_pos: 0,
            last_pos: 0
        };
        num_diagonals
    ];
    let mut closed_spans: Vec<ClosedSpan> = Vec::new();
    let max_hit_gap_u32 = max_hit_gap as u32;

    {
        let mut rolling: u64 = 0;
        for (i, &byte) in params.sb.iter().enumerate() {
            rolling = ((rolling << 8) | (byte as u64)) & kmer_mask;
            if i + 1 >= kmer_size {
                let sb_pos = (i + 1 - kmer_size) as i64;
                if let Some(positions) = kmer_index.get(&rolling) {
                    // Cap on hits-per-kmer protects against quadratic blowup
                    // on low-complexity stretches (e.g. long runs of spaces).
                    if positions.len() > max_hits_per_kmer {
                        continue;
                    }
                    for &sa_pos in positions {
                        let diag_idx = ((sa_pos as i64) - sb_pos + diag_offset) as usize;
                        // Position along the diagonal of the k-mer's start cell.
                        // For diag >= 0 the diagonal origin is (0, diag), so
                        // this is sb_pos; for diag < 0 the origin is (-diag, 0)
                        // and it is sa_pos.  Both cases reduce to min(sa_pos, sb_pos).
                        let pos = std::cmp::min(sa_pos, sb_pos as u32);
                        let open = &mut open_spans[diag_idx];
                        if open.count == 0 {
                            open.count = 1;
                            open.start_pos = pos;
                            open.last_pos = pos;
                        } else if pos - open.last_pos > max_hit_gap_u32 {
                            closed_spans.push(ClosedSpan {
                                diag_idx: diag_idx as u32,
                                start_pos: open.start_pos,
                                end_pos: open.last_pos,
                                count: open.count,
                            });
                            open.count = 1;
                            open.start_pos = pos;
                            open.last_pos = pos;
                        } else {
                            open.count += 1;
                            open.last_pos = pos;
                        }
                    }
                }
            }
        }
    }

    // Flush remaining open spans.
    for (diag_idx, open) in open_spans.iter().enumerate() {
        if open.count > 0 {
            closed_spans.push(ClosedSpan {
                diag_idx: diag_idx as u32,
                start_pos: open.start_pos,
                end_pos: open.last_pos,
                count: open.count,
            });
        }
    }
    drop(open_spans);

    // Process spans per diagonal in order.  Hit count on a span is a lower
    // bound on the SW score reachable from its seeds: a match-run of length
    // L deposits L - kmer_size + 1 hits, so the `min_kmer_hits_per_span`
    // threshold is effectively a per-span score-floor pre-filter.
    //
    // Dedup: forward Kadane from a span's extension can run past subsequent
    // spans' starts on the same diagonal.  We track `resume_pos` per diagonal
    // (= position before which everything has been scanned).  A span that
    // lies wholly before it is skipped; one that straddles it is scanned
    // from `resume_pos`, because the earlier scan stopped at the first reset
    // past its own span and never saw this span's later hits.
    closed_spans.sort_unstable_by_key(|s| (s.diag_idx, s.start_pos));
    let min_count = min_kmer_hits_per_span as u32;
    let mut candidates: BinaryHeap<Candidate> = BinaryHeap::new();
    let mut current_diag: u32 = u32::MAX;
    let mut resume_pos: usize = 0;
    for span in &closed_spans {
        if span.count < min_count {
            continue;
        }
        if span.diag_idx != current_diag {
            current_diag = span.diag_idx;
            resume_pos = 0;
        }
        let span_start = span.start_pos as usize;
        let span_end = span.end_pos as usize;
        if span_end + kmer_size <= resume_pos {
            continue;
        }
        let span_start = span_start.max(resume_pos);
        let diag = (span.diag_idx as i64) - diag_offset;
        let (origin_row, origin_col) = if diag >= 0 {
            (0usize, diag as usize)
        } else {
            ((-diag) as usize, 0usize)
        };
        let max_len = std::cmp::min(sa_len - origin_col, sb_len - origin_row);
        resume_pos = process_span_into_candidates(
            &params,
            &mut candidates,
            origin_row,
            origin_col,
            max_len,
            resume_pos,
            span_start,
            span_end,
            max_hit_gap as i32,
        );
    }

    Ok(select_top_k_with_overlap_filter(
        &params,
        candidates,
        k,
        filter_overlap_a,
        filter_overlap_b,
    ))
}

/// Finds the top-k non-overlapping ungapped local alignments (HSPs).
///
/// Args:
///     seqa (bytes): The first sequence.
///     seqb (bytes): The second sequence.
///     score_matrix (numpy.ndarray): Scoring matrix.
///     k (int): Number of alignments to return.
///
/// Returns:
///     list[Alignment]: List of top-k non-overlapping alignments.
#[pyfunction]
#[pyo3(signature = (seqa, seqb, score_matrix, k, filter_overlap_a=true, filter_overlap_b=true))]
fn top_k_ungapped_local_align<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqb: &Bound<'py, PyBytes>,
    score_matrix: PyReadonlyArray2<i32>,
    k: usize,
    filter_overlap_a: bool,
    filter_overlap_b: bool,
) -> PyResult<Vec<Alignment>> {
    let seqa = seqa.as_bytes().to_vec();
    let seqb = seqb.as_bytes().to_vec();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        _top_k_ungapped_local_align_core(
            UngappedAlignmentParams::new(&seqa, &seqb, &score_matrix)?,
            k,
            filter_overlap_a,
            filter_overlap_b,
        )
    })
}

/// Finds the top-k non-overlapping ungapped local alignments (HSPs) against many sequences in parallel.
///
/// Args:
///     seqa (bytes): The query sequence.
///     seqbs (list[bytes]): List of target sequences.
///     score_matrix (numpy.ndarray): Scoring matrix.
///     k (int): Number of alignments to return per target sequence.
///     num_threads (int, optional): Number of threads to use. Defaults to all available.
///
/// Returns:
///     list[list[Alignment]]: List of alignment lists.
// The argument list is the Python signature.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (seqa, seqbs, score_matrix, k, num_threads=None, filter_overlap_a=true, filter_overlap_b=true))]
fn top_k_ungapped_local_align_many<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqbs: Vec<Bound<'py, PyBytes>>,
    score_matrix: PyReadonlyArray2<i32>,
    k: usize,
    num_threads: Option<usize>,
    filter_overlap_a: bool,
    filter_overlap_b: bool,
) -> PyResult<Vec<Vec<Alignment>>> {
    let seqa = seqa.as_bytes().to_vec();
    let seqbs: Vec<Vec<u8>> = seqbs.iter().map(|s| s.as_bytes().to_vec()).collect();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.unwrap_or(0))
            .build()
            .map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "Failed to create thread pool: {}",
                    e
                ))
            })?;

        pool.install(|| {
            seqbs
                .into_par_iter()
                .map(|seqb| {
                    _top_k_ungapped_local_align_core(
                        UngappedAlignmentParams::new(&seqa, &seqb, &score_matrix)?,
                        k,
                        filter_overlap_a,
                        filter_overlap_b,
                    )
                })
                .collect()
        })
    })
}

/// Finds the top-k non-overlapping ungapped local alignments (HSPs) using k-mer seeding.
///
/// Functionally equivalent to `top_k_ungapped_local_align` but much faster on long
/// inputs over moderate-sized alphabets.  The algorithm is BLAST-style:
///
///   1. Build a rolling-hash k-mer index of `seqa`.
///   2. Walk `seqb`, collecting k-mer hits into per-diagonal spans -- consecutive
///      hits on the same diagonal whose positions are within `max_hit_gap`.
///   3. For each span with at least `min_kmer_hits_per_span` hits, extend
///      backward along the diagonal to the nearest Kadane reset point and forward
///      with the same positive-segment scan as `top_k_ungapped_local_align`,
///      terminating at the first Kadane reset past the span's last hit.
///   4. Pop top-`k` non-overlapping from the candidate heap.
///
/// Correctness: HSPs whose match runs are all strictly shorter than `kmer_size`
/// are not seeded and so are not found.  For text alphabets and `kmer_size <= 5`,
/// this only occurs at very small HSP scores.  Within the seeded regime, the
/// extension reports the exact same scores as the all-diagonals scan.
///
/// Args:
///     seqa (bytes): The first sequence.
///     seqb (bytes): The second sequence.
///     score_matrix (numpy.ndarray): Scoring matrix.
///     k (int): Maximum number of alignments to return.
///     kmer_size (int): Seed length in bytes; must be in [1, 8].
///     max_hits_per_kmer (int): Skip k-mers that appear more than this many times in
///         `seqa`; protects against quadratic blowup on low-complexity stretches
///         (long runs of spaces, common short fragments, etc.).
///     max_hit_gap (int): Maximum allowed gap between consecutive k-mer hits on the
///         same diagonal for them to be merged into one span.  Larger values merge
///         more aggressively (fewer, larger spans -> more work per span); smaller
///         values fragment more (more spans -> more book-keeping).  Tune to your
///         scoring scheme.  Defaults to 20, suitable for +1 / -1 over text-like
///         alphabets.
///     min_kmer_hits_per_span (int): Require a span to accumulate at least this many
///         k-mer hits before extending it.  A match-run of length `L` deposits
///         `L - kmer_size + 1` hits, so this is a per-span score-floor pre-filter.
///         Defaults to 1 (any span is extended).  Set to 0 to disable k-mer seeding
///         entirely and fall back to the exhaustive all-diagonals scan.
///     filter_overlap_a (bool): Drop later HSPs that overlap an accepted HSP on A.
///     filter_overlap_b (bool): Drop later HSPs that overlap an accepted HSP on B.
///
/// Returns:
///     list[Alignment]: Up to `k` non-overlapping alignments, in descending score order.
// The argument list is the Python signature.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (seqa, seqb, score_matrix, k, kmer_size, max_hits_per_kmer, max_hit_gap=20, min_kmer_hits_per_span=1, filter_overlap_a=true, filter_overlap_b=true))]
fn top_k_ungapped_local_align_kmer<'py>(
    py: Python<'py>,
    seqa: &Bound<'py, PyBytes>,
    seqb: &Bound<'py, PyBytes>,
    score_matrix: PyReadonlyArray2<i32>,
    k: usize,
    kmer_size: usize,
    max_hits_per_kmer: usize,
    max_hit_gap: usize,
    min_kmer_hits_per_span: usize,
    filter_overlap_a: bool,
    filter_overlap_b: bool,
) -> PyResult<Vec<Alignment>> {
    let seqa = seqa.as_bytes().to_vec();
    let seqb = seqb.as_bytes().to_vec();
    let score_matrix = score_matrix.as_array().into_owned();

    py.detach(move || {
        _top_k_ungapped_local_align_kmer_core(
            UngappedAlignmentParams::new(&seqa, &seqb, &score_matrix)?,
            k,
            kmer_size,
            max_hits_per_kmer,
            max_hit_gap,
            min_kmer_hits_per_span,
            filter_overlap_a,
            filter_overlap_b,
        )
    })
}

#[pymodule]
fn _seq_smith(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_wrapped(wrap_pyfunction!(local_align))?;
    m.add_wrapped(wrap_pyfunction!(global_align))?;
    m.add_wrapped(wrap_pyfunction!(local_global_align))?;
    m.add_wrapped(wrap_pyfunction!(overlap_align))?;
    m.add_wrapped(wrap_pyfunction!(local_align_many))?;
    m.add_wrapped(wrap_pyfunction!(global_align_many))?;
    m.add_wrapped(wrap_pyfunction!(local_global_align_many))?;
    m.add_wrapped(wrap_pyfunction!(overlap_align_many))?;
    m.add_wrapped(wrap_pyfunction!(top_k_ungapped_local_align))?;
    m.add_wrapped(wrap_pyfunction!(top_k_ungapped_local_align_many))?;
    m.add_wrapped(wrap_pyfunction!(top_k_ungapped_local_align_kmer))?;
    m.add_class::<Alignment>()?;
    m.add_class::<AlignmentFragment>()?;
    m.add_class::<AlignmentStats>()?;
    m.add_class::<FragmentType>()?;
    Ok(())
}

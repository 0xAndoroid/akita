//! Partitioned decompose-fold accumulation (element- and position-partitioned).

#[cfg(target_arch = "aarch64")]
use super::narrow_accum::neon::{
    flush_narrow_accumulator as flush_narrow_accumulator_neon, sparse_mul_acc_i16_prepared,
    sparse_mul_acc_i16_to_i32_prepared, sparse_mul_acc_i8_prepared,
    sparse_mul_acc_i8_to_i32_prepared,
};
#[cfg(target_arch = "aarch64")]
use super::narrow_accum::PreparedNarrowTerms;
use super::narrow_accum::{
    sparse_mul_acc as sparse_mul_acc_narrow, sparse_mul_acc_i16 as sparse_mul_acc_i16_narrow,
    sparse_mul_acc_i16_terms as sparse_mul_acc_i16_narrow_terms,
    sparse_mul_acc_terms as sparse_mul_acc_narrow_terms,
};
use super::rotated_accum::{accumulate_rotated_digit_plane, should_use_rotated_challenge};
#[cfg(target_arch = "aarch64")]
use super::use_simd_decompose_fold;
use super::windowed_accum::{gathers_windows, windowed_mul_acc, I8DigitSpan, WindowedChallenge};
use super::{
    fill_rotated_challenge, sparse_mul_acc, sparse_mul_acc_i16, sparse_mul_acc_i16_pm1,
    sparse_mul_acc_pm1, SignedDigitBasis, ValidatedSparseChallenge, ValidatedSparseChallenges,
};
use crate::opaque::decompose_fold::CenteredStorage;
use crate::opaque::DecomposeFoldWitness;
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::CyclotomicRing;
use akita_challenges::SparseChallenge;
use akita_error::{checked, AkitaError};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use std::ops::Range;

use crate::sources::block_digits::{
    BlockDigits, DigitPlaneSet, DigitPlanes, DigitShape, LiveRings,
};

pub(crate) struct PreparedPm1Challenge {
    positive: Vec<u32>,
    negative: Vec<u32>,
}

pub(crate) enum WidePlan<const D: usize> {
    Rotated(Box<[[i16; D]; D]>),
    Pm1(PreparedPm1Challenge),
    Generic,
}

enum ChallengePlan<const D: usize> {
    Wide(WidePlan<D>),
    /// One unchunked pass; the gather lists are present when the window
    /// kernel serves the challenge, otherwise `prepared` carries pre-split
    /// negacyclic offsets for the register-tiled NEON kernel.
    NarrowFull {
        contribution: u64,
        windowed: Option<WindowedChallenge>,
        #[cfg(target_arch = "aarch64")]
        prepared: Option<PreparedNarrowTerms<D>>,
    },
    NarrowChunked {
        ranges: Vec<Range<usize>>,
        #[cfg(target_arch = "aarch64")]
        prepared: Option<PreparedNarrowTerms<D>>,
    },
}

struct PreparedChallenge<'a, const D: usize> {
    challenge: ValidatedSparseChallenge<'a, D>,
    plan: ChallengePlan<D>,
    block_start: usize,
}

fn prepare_wide_plan<const D: usize>(challenge: &SparseChallenge) -> ChallengePlan<D> {
    let mut positive = Vec::with_capacity(challenge.positions.len());
    let mut negative = Vec::with_capacity(challenge.positions.len());
    for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
        match coefficient {
            1 => positive.push(position),
            -1 => negative.push(position),
            _ => return ChallengePlan::Wide(WidePlan::Generic),
        }
    }
    ChallengePlan::Wide(WidePlan::Pm1(PreparedPm1Challenge { positive, negative }))
}

fn prepare_challenge<const D: usize>(
    digit_abs_bound: u64,
    window_span: Option<I8DigitSpan>,
    challenge: &SparseChallenge,
    #[cfg(target_arch = "aarch64")] use_simd: bool,
) -> ChallengePlan<D> {
    if should_use_rotated_challenge::<D>(challenge) {
        let mut rotated = Box::new([[0i16; D]; D]);
        fill_rotated_challenge::<D>(rotated.as_mut(), challenge);
        return ChallengePlan::Wide(WidePlan::Rotated(rotated));
    }
    if digit_abs_bound == 0 {
        return ChallengePlan::NarrowFull {
            contribution: 0,
            windowed: None,
            #[cfg(target_arch = "aarch64")]
            prepared: None,
        };
    }

    let max_chunk_mass = i16::MAX as u64 / digit_abs_bound;
    let mut total_mass = 0u64;
    for coefficient in &challenge.coeffs {
        let term_mass = u64::from(coefficient.unsigned_abs());
        if term_mass > max_chunk_mass {
            return prepare_wide_plan(challenge);
        }
        let Some(next_total_mass) = total_mass.checked_add(term_mass) else {
            return prepare_wide_plan(challenge);
        };
        total_mass = next_total_mass;
    }

    let Some(contribution_bound) = digit_abs_bound.checked_mul(total_mass) else {
        return prepare_wide_plan(challenge);
    };
    if contribution_bound <= i16::MAX as u64 {
        let windowed = window_span.and_then(|span| WindowedChallenge::new::<D>(challenge, span));
        #[cfg(target_arch = "aarch64")]
        let prepared = if use_simd && windowed.is_none() && D >= 64 && D.is_multiple_of(64) {
            PreparedNarrowTerms::<D>::new(challenge)
        } else {
            None
        };
        return ChallengePlan::NarrowFull {
            contribution: contribution_bound,
            windowed,
            #[cfg(target_arch = "aarch64")]
            prepared,
        };
    }

    let mut chunk_mass = 0u64;
    let mut chunk_start = 0usize;
    let mut term_ranges = Vec::new();
    for (term_idx, coefficient) in challenge.coeffs.iter().enumerate() {
        let term_mass = u64::from(coefficient.unsigned_abs());
        if chunk_mass + term_mass > max_chunk_mass {
            term_ranges.push(chunk_start..term_idx);
            chunk_start = term_idx;
            chunk_mass = 0;
        }
        chunk_mass += term_mass;
    }
    if chunk_start < challenge.coeffs.len() {
        term_ranges.push(chunk_start..challenge.coeffs.len());
    }
    #[cfg(target_arch = "aarch64")]
    let prepared =
        if use_simd && contribution_bound <= i32::MAX as u64 && D >= 64 && D.is_multiple_of(64) {
            PreparedNarrowTerms::<D>::new(challenge)
        } else {
            None
        };
    ChallengePlan::NarrowChunked {
        ranges: term_ranges,
        #[cfg(target_arch = "aarch64")]
        prepared,
    }
}

fn partition_thread_count(num_positions_per_block: usize) -> usize {
    #[cfg(feature = "parallel")]
    let num_threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let num_threads = 1;
    num_threads.min(num_positions_per_block.max(1)).max(1)
}

fn position_tile_len(num_positions_per_block: usize) -> usize {
    let actual_threads = partition_thread_count(num_positions_per_block);
    if actual_threads <= 8 {
        return num_positions_per_block.div_ceil(actual_threads).max(1);
    }

    let tiles_per_thread = actual_threads.div_ceil(4).clamp(1, 4);
    num_positions_per_block
        .div_ceil(actual_threads.saturating_mul(tiles_per_thread))
        .max(1)
}

impl<const D: usize> DigitPlaneSet<D> for &[i8; D] {
    #[inline]
    fn accumulate_wide(
        self,
        acc: &mut [[i32; D]],
        challenge: ValidatedSparseChallenge<'_, D>,
        plan: &WidePlan<D>,
    ) {
        match plan {
            WidePlan::Rotated(rotated) => {
                accumulate_rotated_digit_plane(self, rotated.as_ref(), &mut acc[0])
            }
            WidePlan::Pm1(pm1) => {
                sparse_mul_acc_pm1(self, &pm1.positive, &pm1.negative, &mut acc[0])
            }
            WidePlan::Generic => sparse_mul_acc(self, challenge, &mut acc[0]),
        }
    }

    #[inline]
    fn accumulate_narrow(
        self,
        acc: &mut [[i16; D]],
        challenge: &SparseChallenge,
        windowed: Option<&WindowedChallenge>,
        #[cfg(target_arch = "aarch64")] prepared: Option<&PreparedNarrowTerms<D>>,
    ) {
        if let Some(windowed) = windowed {
            windowed_mul_acc(self, windowed, &mut acc[0]);
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if D >= 64 && D.is_multiple_of(64) {
            if let Some(terms) = prepared {
                // SAFETY: the guard enforces the tile size; NEON is baseline on aarch64.
                unsafe { sparse_mul_acc_i8_prepared(self, terms, &mut acc[0]) };
                return;
            }
        }
        sparse_mul_acc_narrow(self, challenge, &mut acc[0]);
    }

    #[inline]
    fn accumulate_chunked_narrow(
        self,
        narrow: &mut [[i16; D]],
        wide: &mut [[i32; D]],
        challenge: &SparseChallenge,
        term_ranges: &[Range<usize>],
        #[cfg(target_arch = "aarch64")] prepared: Option<&PreparedNarrowTerms<D>>,
    ) {
        #[cfg(target_arch = "aarch64")]
        if D >= 64 && D.is_multiple_of(64) {
            if let Some(terms) = prepared {
                // SAFETY: the guard enforces the tile size; NEON is baseline on aarch64.
                unsafe { sparse_mul_acc_i8_to_i32_prepared(self, terms, &mut wide[0]) };
                return;
            }
        }
        for term_range in term_ranges {
            sparse_mul_acc_narrow_terms(
                self,
                &challenge.positions[term_range.clone()],
                &challenge.coeffs[term_range.clone()],
                &mut narrow[0],
            );
            flush_narrow_accumulator(narrow, wide);
        }
    }
}

impl<const D: usize> DigitPlaneSet<D> for DigitPlanes<'_, D> {
    fn accumulate_wide(
        self,
        acc: &mut [[i32; D]],
        challenge: ValidatedSparseChallenge<'_, D>,
        plan: &WidePlan<D>,
    ) {
        match self {
            Self::I8(planes) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    match plan {
                        WidePlan::Rotated(rotated) => {
                            accumulate_rotated_digit_plane(plane, rotated.as_ref(), dst)
                        }
                        WidePlan::Pm1(pm1) => {
                            sparse_mul_acc_pm1(plane, &pm1.positive, &pm1.negative, dst)
                        }
                        WidePlan::Generic => sparse_mul_acc(plane, challenge, dst),
                    }
                }
            }
            Self::I16(planes) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    match plan {
                        WidePlan::Rotated(rotated) => {
                            accumulate_rotated_digit_plane(plane, rotated.as_ref(), dst)
                        }
                        WidePlan::Pm1(pm1) => {
                            sparse_mul_acc_i16_pm1(plane, &pm1.positive, &pm1.negative, dst)
                        }
                        WidePlan::Generic => sparse_mul_acc_i16(plane, challenge, dst),
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn accumulate_narrow(
        self,
        acc: &mut [[i16; D]],
        challenge: &SparseChallenge,
        windowed: Option<&WindowedChallenge>,
        #[cfg(target_arch = "aarch64")] prepared: Option<&PreparedNarrowTerms<D>>,
    ) {
        match self {
            Self::I8(planes) => {
                if let Some(windowed) = windowed {
                    for (plane, dst) in planes.iter().zip(acc) {
                        windowed_mul_acc(plane, windowed, dst);
                    }
                    return;
                }
                #[cfg(target_arch = "aarch64")]
                if D >= 64 && D.is_multiple_of(64) {
                    if let Some(terms) = prepared {
                        for (plane, dst) in planes.iter().zip(acc) {
                            // SAFETY: the guard enforces the tile size; NEON is baseline on aarch64.
                            unsafe { sparse_mul_acc_i8_prepared(plane, terms, dst) };
                        }
                        return;
                    }
                }
                for (plane, dst) in planes.iter().zip(acc) {
                    sparse_mul_acc_narrow(plane, challenge, dst);
                }
            }
            Self::I16(planes) => {
                #[cfg(target_arch = "aarch64")]
                if D >= 64 && D.is_multiple_of(64) {
                    if let Some(terms) = prepared {
                        for (plane, dst) in planes.iter().zip(acc) {
                            // SAFETY: the guard enforces the tile size; NEON is baseline on aarch64.
                            if !unsafe { sparse_mul_acc_i16_prepared(plane, terms, dst) } {
                                sparse_mul_acc_i16_narrow(plane, challenge, dst);
                            }
                        }
                        return;
                    }
                }
                for (plane, dst) in planes.iter().zip(acc) {
                    sparse_mul_acc_i16_narrow(plane, challenge, dst);
                }
            }
        }
    }

    fn accumulate_chunked_narrow(
        self,
        narrow: &mut [[i16; D]],
        wide: &mut [[i32; D]],
        challenge: &SparseChallenge,
        term_ranges: &[Range<usize>],
        #[cfg(target_arch = "aarch64")] prepared: Option<&PreparedNarrowTerms<D>>,
    ) {
        #[cfg(target_arch = "aarch64")]
        if D >= 64 && D.is_multiple_of(64) {
            if let Some(terms) = prepared {
                match self {
                    Self::I8(planes) => {
                        for (plane, wide_dst) in planes.iter().zip(wide.iter_mut()) {
                            // SAFETY: the guard enforces the tile size; NEON is baseline on aarch64.
                            unsafe { sparse_mul_acc_i8_to_i32_prepared(plane, terms, wide_dst) };
                        }
                    }
                    Self::I16(planes) => {
                        for (plane, wide_dst) in planes.iter().zip(wide.iter_mut()) {
                            // SAFETY: the guard enforces the tile size; NEON is baseline on aarch64.
                            if !unsafe {
                                sparse_mul_acc_i16_to_i32_prepared(plane, terms, wide_dst)
                            } {
                                let mut scratch = [0i16; D];
                                for term_range in term_ranges {
                                    sparse_mul_acc_i16_narrow_terms(
                                        plane,
                                        &challenge.positions[term_range.clone()],
                                        &challenge.coeffs[term_range.clone()],
                                        &mut scratch,
                                    );
                                    flush_narrow_accumulator(
                                        std::slice::from_mut(&mut scratch),
                                        std::slice::from_mut(wide_dst),
                                    );
                                }
                            }
                        }
                    }
                }
                return;
            }
        }
        for term_range in term_ranges {
            let positions = &challenge.positions[term_range.clone()];
            let coefficients = &challenge.coeffs[term_range.clone()];
            match self {
                Self::I8(planes) => {
                    for (plane, dst) in planes.iter().zip(narrow.iter_mut()) {
                        sparse_mul_acc_narrow_terms(plane, positions, coefficients, dst);
                    }
                }
                Self::I16(planes) => {
                    for (plane, dst) in planes.iter().zip(narrow.iter_mut()) {
                        sparse_mul_acc_i16_narrow_terms(plane, positions, coefficients, dst);
                    }
                }
            }
            flush_narrow_accumulator(narrow, wide);
        }
    }
}

#[inline]
fn flush_narrow_accumulator<const D: usize>(narrow: &mut [[i16; D]], wide: &mut [[i32; D]]) {
    debug_assert_eq!(narrow.len(), wide.len());
    #[cfg(target_arch = "aarch64")]
    if D.is_multiple_of(16) && use_simd_decompose_fold() {
        // SAFETY: `D` is a multiple of 16 and NEON is baseline on aarch64.
        unsafe { flush_narrow_accumulator_neon(narrow, wide) };
        return;
    }
    for (narrow_ring, wide_ring) in narrow.iter_mut().zip(wide) {
        for (narrow_coeff, wide_coeff) in narrow_ring.iter_mut().zip(wide_ring) {
            *wide_coeff += i32::from(*narrow_coeff);
            *narrow_coeff = 0;
        }
    }
}

/// Wide accumulation is total for every challenge; narrow accumulation owns
/// its scratch and flush bound together. Narrow plans are optimization hints,
/// so a wide accumulator can also execute them through the generic wide kernel.
enum FoldAccumulator<'a, const D: usize> {
    Wide(&'a mut [[i32; D]]),
    Narrow {
        wide: &'a mut [[i32; D]],
        narrow: Vec<[i16; D]>,
        bound: u64,
    },
}

impl<const D: usize> FoldAccumulator<'_, D> {
    fn accumulate<S: BlockDigits<D>>(
        &mut self,
        source: &S,
        scratch: &mut S::Scratch,
        ring_range: Range<usize>,
        shape: DigitShape,
        prepared: &PreparedChallenge<'_, D>,
    ) -> Result<(), AkitaError> {
        let num_digits = shape.num_digits;
        let challenge = prepared.challenge.challenge();
        match (&mut *self, &prepared.plan) {
            (
                Self::Narrow {
                    wide,
                    narrow,
                    bound,
                },
                ChallengePlan::NarrowFull {
                    contribution,
                    windowed,
                    #[cfg(target_arch = "aarch64")]
                        prepared: prepared_terms,
                },
            ) => {
                if *bound + contribution > i16::MAX as u64 {
                    flush_narrow_accumulator(narrow, wide);
                    *bound = 0;
                }
                for (local, ring) in ring_range.enumerate() {
                    let planes = source.digit_planes(ring, shape, scratch)?;
                    let base = local * num_digits;
                    planes.accumulate_narrow(
                        &mut narrow[base..base + num_digits],
                        challenge,
                        windowed.as_ref(),
                        #[cfg(target_arch = "aarch64")]
                        prepared_terms.as_ref(),
                    );
                }
                *bound += contribution;
            }
            (
                Self::Narrow {
                    wide,
                    narrow,
                    bound,
                },
                ChallengePlan::NarrowChunked {
                    ranges,
                    #[cfg(target_arch = "aarch64")]
                        prepared: prepared_terms,
                },
            ) => {
                if *bound != 0 {
                    flush_narrow_accumulator(narrow, wide);
                    *bound = 0;
                }
                for (local, ring) in ring_range.enumerate() {
                    let planes = source.digit_planes(ring, shape, scratch)?;
                    let base = local * num_digits;
                    planes.accumulate_chunked_narrow(
                        &mut narrow[base..base + num_digits],
                        &mut wide[base..base + num_digits],
                        challenge,
                        ranges,
                        #[cfg(target_arch = "aarch64")]
                        prepared_terms.as_ref(),
                    );
                }
            }
            #[cfg(target_arch = "aarch64")]
            (
                Self::Wide(wide),
                ChallengePlan::NarrowChunked {
                    ranges,
                    prepared: Some(prepared_terms),
                },
            ) if D >= 64 && D.is_multiple_of(64) => {
                for (local, ring) in ring_range.enumerate() {
                    let planes = source.digit_planes(ring, shape, scratch)?;
                    let base = local * num_digits;
                    planes.accumulate_chunked_narrow(
                        &mut [],
                        &mut wide[base..base + num_digits],
                        challenge,
                        ranges,
                        Some(prepared_terms),
                    );
                }
            }
            (accumulator, plan) => {
                let wide = match accumulator {
                    Self::Wide(wide) => wide,
                    Self::Narrow {
                        wide,
                        narrow,
                        bound,
                    } => {
                        if *bound != 0 {
                            flush_narrow_accumulator(narrow, wide);
                            *bound = 0;
                        }
                        wide
                    }
                };
                let plan = match plan {
                    ChallengePlan::Wide(plan) => plan,
                    ChallengePlan::NarrowFull { .. } | ChallengePlan::NarrowChunked { .. } => {
                        &WidePlan::Generic
                    }
                };
                for (local, ring) in ring_range.enumerate() {
                    let planes = source.digit_planes(ring, shape, scratch)?;
                    let base = local * num_digits;
                    planes.accumulate_wide(
                        &mut wide[base..base + num_digits],
                        prepared.challenge,
                        plan,
                    );
                }
            }
        }
        Ok(())
    }

    fn finish(self) {
        if let Self::Narrow {
            wide,
            mut narrow,
            bound,
        } = self
        {
            if bound != 0 {
                flush_narrow_accumulator(&mut narrow, wide);
            }
        }
    }
}

pub(crate) fn element_partitioned_decompose_fold<S: BlockDigits<D>, const D: usize>(
    source: &S,
    challenges: &[SparseChallenge],
    chunk_ranges: &[Range<usize>],
    num_positions_per_block: usize,
    shape: DigitShape,
) -> Result<Vec<Vec<[i32; D]>>, AkitaError> {
    element_partitioned_decompose_fold_map(
        source,
        challenges,
        chunk_ranges,
        num_positions_per_block,
        shape,
        |inner_width, fill| {
            let mut out = vec![[0i32; D]; inner_width];
            if inner_width != 0 {
                fill(&mut out)?;
            }
            Ok(out)
        },
    )
}

#[derive(Clone, Copy)]
struct PartitionedFoldPlan {
    num_positions_per_block: usize,
    shape: DigitShape,
    digit_abs_bound: u64,
    window_span: Option<I8DigitSpan>,
    #[cfg(target_arch = "aarch64")]
    use_simd: bool,
    position_tile: usize,
}

fn element_partitioned_decompose_fold_chunk_into<S: BlockDigits<D>, const D: usize>(
    source: &S,
    challenges: &[SparseChallenge],
    range: &Range<usize>,
    plan: PartitionedFoldPlan,
    out: &mut [[i32; D]],
) -> Result<(), AkitaError> {
    let PartitionedFoldPlan {
        num_positions_per_block,
        shape,
        digit_abs_bound,
        window_span,
        #[cfg(target_arch = "aarch64")]
        use_simd,
        position_tile,
    } = plan;
    let num_digits = shape.num_digits;
    let ring_start = (range.start * num_positions_per_block).min(source.num_rings());
    let ring_end = (range.end * num_positions_per_block).min(source.num_rings());
    let challenges = ValidatedSparseChallenges::<D>::new(
        &challenges[range.clone()],
        ring_end - ring_start,
        num_positions_per_block,
    )?;
    let plans = challenges
        .iter()
        .enumerate()
        .map(|(block_idx, challenge)| PreparedChallenge {
            challenge,
            plan: prepare_challenge::<D>(
                digit_abs_bound,
                window_span,
                challenge.challenge(),
                #[cfg(target_arch = "aarch64")]
                use_simd,
            ),
            block_start: ring_start + block_idx * num_positions_per_block,
        })
        .collect::<Vec<_>>();
    let uses_narrow_accumulation = plans.iter().any(|prepared| match &prepared.plan {
        ChallengePlan::NarrowFull { .. } => true,
        #[cfg(target_arch = "aarch64")]
        ChallengePlan::NarrowChunked { prepared, .. } => prepared.is_none(),
        #[cfg(not(target_arch = "aarch64"))]
        ChallengePlan::NarrowChunked { .. } => true,
        ChallengePlan::Wide(_) => false,
    });
    cfg_chunks_mut!(out, position_tile * num_digits)
        .enumerate()
        .try_for_each(|(tile_idx, acc)| {
            let elem_start = tile_idx * position_tile;
            if elem_start >= num_positions_per_block {
                return Ok(());
            }
            let elem_end = elem_start + acc.len() / num_digits;
            let mut digit_scratch = source.scratch(shape, 1);
            let mut accumulator = if uses_narrow_accumulation {
                let narrow = vec![[0i16; D]; acc.len()];
                FoldAccumulator::Narrow {
                    wide: acc,
                    narrow,
                    bound: 0,
                }
            } else {
                FoldAccumulator::Wide(acc)
            };
            for prepared in &plans {
                let start = prepared.block_start + elem_start;
                if start >= ring_end {
                    continue;
                }
                let end = (prepared.block_start + elem_end).min(ring_end);
                accumulator.accumulate::<S>(
                    source,
                    &mut digit_scratch,
                    start..end,
                    shape,
                    prepared,
                )?;
            }
            accumulator.finish();
            Ok::<(), AkitaError>(())
        })
}

fn element_partitioned_decompose_fold_map<S: BlockDigits<D>, R, const D: usize>(
    source: &S,
    challenges: &[SparseChallenge],
    chunk_ranges: &[Range<usize>],
    num_positions_per_block: usize,
    shape: DigitShape,
    mut run: impl FnMut(
        usize,
        &mut dyn FnMut(&mut [[i32; D]]) -> Result<(), AkitaError>,
    ) -> Result<R, AkitaError>,
) -> Result<Vec<R>, AkitaError> {
    let inner_width = checked::product([num_positions_per_block, shape.num_digits])
        .ok_or_else(|| AkitaError::InvalidInput("partitioned fold inner width overflow".into()))?;
    let use_simd = gathers_windows();
    let plan = PartitionedFoldPlan {
        num_positions_per_block,
        shape,
        digit_abs_bound: source.digit_abs_bound(shape),
        window_span: source.i8_digit_span(shape).filter(|_| use_simd),
        #[cfg(target_arch = "aarch64")]
        use_simd,
        position_tile: position_tile_len(num_positions_per_block),
    };
    chunk_ranges
        .iter()
        .map(|range| {
            let mut fill = |out: &mut [[i32; D]]| {
                element_partitioned_decompose_fold_chunk_into(source, challenges, range, plan, out)
            };
            run(
                if shape.num_digits == 0 {
                    0
                } else {
                    inner_width
                },
                &mut fill,
            )
        })
        .collect()
}

pub(crate) fn element_partitioned_decompose_fold_witnesses<S: BlockDigits<D>, const D: usize>(
    source: &S,
    challenges: &[SparseChallenge],
    chunk_ranges: &[Range<usize>],
    num_positions_per_block: usize,
    shape: DigitShape,
) -> Result<Vec<DecomposeFoldWitness>, AkitaError> {
    element_partitioned_decompose_fold_map(
        source,
        challenges,
        chunk_ranges,
        num_positions_per_block,
        shape,
        |inner_width, fill| {
            if inner_width == 0 {
                return Ok(DecomposeFoldWitness::from_centered_rows::<D>(Vec::new()));
            }
            let mut out = CenteredStorage::zeroed_rows::<D>(inner_width);
            fill(out.as_rows_mut::<D>())?;
            DecomposeFoldWitness::from_centered_storage::<D>(out)
        },
    )
}

/// Element-partitioned accumulation for multi-digit dense witnesses.
pub fn balanced_ring_decompose_fold_partitioned<F: Field + CanonicalEncoding, const D: usize>(
    coeffs: &[CyclotomicRing<F, D>],
    challenges: &[SparseChallenge],
    num_positions_per_block: usize,
    params: &BalancedDecomposePow2Params<F>,
) -> Result<Vec<[i32; D]>, AkitaError> {
    let basis = SignedDigitBasis::new(params.log_basis())?;
    element_partitioned_decompose_fold::<_, D>(
        &LiveRings {
            coeffs,
            params,
            basis,
        },
        challenges,
        std::slice::from_ref(&(0..challenges.len())),
        num_positions_per_block,
        DigitShape {
            num_digits: params.levels(),
            log_basis: params.log_basis(),
        },
    )
    .map(|mut chunks| chunks.pop().unwrap_or_default())
}

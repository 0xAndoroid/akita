//! CPU fold output retained for standalone kernels and backend implementations.

use crate::page_aligned::{PageAlignedBuffer, PAGE_ALIGN_BYTES};
use akita_error::AkitaError;
use jolt_field::solinas::parallel::*;

/// Owned flat centered `i32` coefficient storage, page-aligned when large
/// enough to benefit from zero-copy device mapping.
#[derive(Debug)]
pub(crate) enum CenteredStorage {
    Vec(Vec<i32>),
    PageAligned(PageAlignedBuffer<i32>),
}

impl Clone for CenteredStorage {
    fn clone(&self) -> Self {
        match self {
            Self::Vec(v) => Self::Vec(v.clone()),
            Self::PageAligned(buf) => match buf.try_clone() {
                Some(cloned) => Self::PageAligned(cloned),
                None => Self::Vec(buf.as_slice().to_vec()),
            },
        }
    }
}

impl PartialEq for CenteredStorage {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for CenteredStorage {}

impl CenteredStorage {
    pub(crate) fn zeroed_rows<const D: usize>(rows: usize) -> Self {
        let len = rows
            .checked_mul(D)
            .expect("centered fold storage length overflow");
        if len.saturating_mul(std::mem::size_of::<i32>()) >= PAGE_ALIGN_BYTES {
            if let Some(buf) = PageAlignedBuffer::zeroed_i32(len) {
                return Self::PageAligned(buf);
            }
        }
        Self::Vec(vec![0i32; len])
    }

    pub(crate) fn from_slice_aligned(src: &[i32]) -> Self {
        if src.len().saturating_mul(std::mem::size_of::<i32>()) >= PAGE_ALIGN_BYTES {
            if let Some(buf) = PageAlignedBuffer::from_slice(src) {
                return Self::PageAligned(buf);
            }
        }
        Self::Vec(src.to_vec())
    }

    pub(crate) fn as_slice(&self) -> &[i32] {
        match self {
            Self::Vec(v) => v.as_slice(),
            Self::PageAligned(buf) => buf.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [i32] {
        match self {
            Self::Vec(v) => v.as_mut_slice(),
            Self::PageAligned(buf) => buf.as_mut_slice(),
        }
    }

    pub(crate) fn as_rows_mut<const D: usize>(&mut self) -> &mut [[i32; D]] {
        let (rows, remainder) = self.as_mut_slice().as_chunks_mut::<D>();
        debug_assert!(remainder.is_empty());
        rows
    }

    pub(crate) fn into_vec(self) -> Vec<i32> {
        match self {
            Self::Vec(v) => v,
            Self::PageAligned(buf) => buf.as_slice().to_vec(),
        }
    }

    pub(crate) const fn page_aligned_backing_bytes(&self) -> Option<usize> {
        match self {
            Self::Vec(_) => None,
            Self::PageAligned(buf) => Some(buf.backing_bytes()),
        }
    }
}

/// Prover-side output of the decompose + challenge-fold step.
///
/// This is a CPU kernel value, not a protocol-facing witness. Protocol code
/// transports the corresponding opaque accepted-fold handle instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecomposeFoldWitness {
    centered_coeffs_flat: CenteredStorage,
    centered_min: i32,
    centered_max: i32,
    ring_dim: usize,
}

impl DecomposeFoldWitness {
    pub fn from_centered_rows<const D: usize>(centered_coeffs: Vec<[i32; D]>) -> Self {
        let (centered_min, centered_max) = centered_coefficient_bounds(&centered_coeffs);
        Self {
            centered_coeffs_flat: CenteredStorage::Vec(centered_coeffs.into_flattened()),
            centered_min,
            centered_max,
            ring_dim: D,
        }
    }

    pub(crate) fn from_centered_storage<const D: usize>(
        centered_coeffs_flat: CenteredStorage,
    ) -> Result<Self, AkitaError> {
        if D == 0 {
            return Err(AkitaError::InvalidInput(
                "decompose fold witness ring dimension must be non-zero".into(),
            ));
        }
        let (centered_rows, remainder) = centered_coeffs_flat.as_slice().as_chunks::<D>();
        if remainder.is_empty() {
            let (centered_min, centered_max) = centered_coefficient_bounds(centered_rows);
            return Ok(Self {
                centered_coeffs_flat,
                centered_min,
                centered_max,
                ring_dim: D,
            });
        }
        Err(AkitaError::InvalidSize {
            expected: D,
            actual: centered_coeffs_flat.as_slice().len(),
        })
    }

    pub fn from_centered_flat<const D: usize>(
        centered_coeffs_flat: Vec<i32>,
    ) -> Result<Self, AkitaError> {
        Self::from_centered_storage::<D>(CenteredStorage::Vec(centered_coeffs_flat))
    }

    /// Construct from a page-aligned flat centered coefficient buffer so large
    /// folded witnesses can be mapped zero-copy onto a device.
    pub fn from_page_aligned_flat<const D: usize>(
        centered_coeffs_flat: PageAlignedBuffer<i32>,
    ) -> Result<Self, AkitaError> {
        Self::from_centered_storage::<D>(CenteredStorage::PageAligned(centered_coeffs_flat))
    }

    pub fn into_centered_coeffs_flat(self) -> Vec<i32> {
        self.centered_coeffs_flat.into_vec()
    }

    pub(crate) fn into_centered_storage(self) -> CenteredStorage {
        self.centered_coeffs_flat
    }

    /// Page-aligned backing byte length for [`Self::centered_coeffs_flat`],
    /// if allocated page-aligned for zero-copy device mapping.
    #[must_use]
    pub const fn centered_coeffs_page_aligned_bytes(&self) -> Option<usize> {
        self.centered_coeffs_flat.page_aligned_backing_bytes()
    }

    /// Number of folded witness rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.centered_coeffs_flat
            .as_slice()
            .len()
            .checked_div(self.ring_dim)
            .unwrap_or(0)
    }

    /// Check that the stored runtime ring dimension matches `D`.
    ///
    /// # Errors
    ///
    /// Returns an error when the ring dimensions or row counts disagree.
    pub fn ensure_ring_dim<const D: usize>(&self) -> Result<(), AkitaError> {
        if self.ring_dim != D {
            return Err(AkitaError::InvalidInput(format!(
                "decompose fold witness ring_d={} does not match requested D={D}",
                self.ring_dim
            )));
        }
        if D == 0 || !self.centered_coeffs_flat.as_slice().len().is_multiple_of(D) {
            return Err(AkitaError::InvalidSize {
                expected: D,
                actual: self.centered_coeffs_flat.as_slice().len(),
            });
        }
        Ok(())
    }

    pub fn centered_coeffs_flat(&self) -> &[i32] {
        self.centered_coeffs_flat.as_slice()
    }

    #[cfg(test)]
    pub(crate) fn centered_coeffs_trusted<const D: usize>(&self) -> &[[i32; D]] {
        debug_assert_eq!(self.ring_dim, D);
        let (chunks, remainder) = self.centered_coeffs_flat.as_slice().as_chunks::<D>();
        debug_assert!(remainder.is_empty());
        chunks
    }

    #[cfg(test)]
    pub(crate) fn centered_coeffs_owned<const D: usize>(&self) -> Vec<[i32; D]> {
        self.centered_coeffs_trusted::<D>().to_vec()
    }

    /// Infinity norm derived from the centered coefficient buffer.
    #[must_use]
    pub fn centered_inf_norm(&self) -> u32 {
        self.centered_min
            .unsigned_abs()
            .max(self.centered_max.unsigned_abs())
    }

    /// Signed extrema derived from the centered coefficient buffer.
    #[must_use]
    pub fn centered_signed_extrema(&self) -> (i32, i32) {
        (self.centered_min, self.centered_max)
    }
}

fn centered_coefficient_bounds<const D: usize>(rows: &[[i32; D]]) -> (i32, i32) {
    if rows.is_empty() || D == 0 {
        return (0, 0);
    }
    cfg_fold_reduce!(
        rows,
        || (i32::MAX, i32::MIN),
        |(mut min, mut max), row| {
            for &coefficient in row {
                min = min.min(coefficient);
                max = max.max(coefficient);
            }
            (min, max)
        },
        |(left_min, left_max), (right_min, right_max)| {
            (left_min.min(right_min), left_max.max(right_max))
        }
    )
}

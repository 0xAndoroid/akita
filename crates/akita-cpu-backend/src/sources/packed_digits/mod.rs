//! Exact packed storage for bounded signed prover digits.

mod scalar;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

use std::any::Any;
use std::iter::FusedIterator;
use std::ops::{Deref, Range};
use std::sync::{Arc, OnceLock};

use crate::page_aligned::{PageAlignedBuffer, PAGE_ALIGN_BYTES};
use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const DIGITS_PER_BLOCK: usize = 64;
const VECTOR_LOAD_PADDING: usize = 16;
/// Avoid Rayon scheduling for the small recursive tails where serial packing
/// is cheaper. Large ring-switch outputs cross this threshold by orders of
/// magnitude and encode independent 64-digit blocks in parallel.
#[cfg(feature = "parallel")]
const PARALLEL_ENCODE_THRESHOLD: usize = 1 << 16;

/// Exact signed extrema observed while packing a digit buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SignedDigitBounds {
    negative_abs_max: u8,
    positive_max: u8,
}

impl SignedDigitBounds {
    const ZERO: Self = Self {
        negative_abs_max: 0,
        positive_max: 0,
    };

    pub(crate) fn negative_abs_max(self) -> u8 {
        self.negative_abs_max
    }

    pub(crate) fn positive_max(self) -> u8 {
        self.positive_max
    }

    /// Whether every observed digit lies in the balanced base-`2^log_basis`
    /// interval `[-2^(log_basis - 1), 2^(log_basis - 1) - 1]`.
    pub(crate) fn fits_balanced_log_basis(self, log_basis: u32) -> bool {
        let Some(abs_bound) = akita_params::balanced_signed_digit_abs_bound(log_basis) else {
            return false;
        };
        u64::from(self.negative_abs_max) <= abs_bound && u64::from(self.positive_max) < abs_bound
    }

    fn include_bounds(&mut self, bounds: Self) {
        self.negative_abs_max = self.negative_abs_max.max(bounds.negative_abs_max);
        self.positive_max = self.positive_max.max(bounds.positive_max);
    }
}

#[derive(Clone, Debug)]
enum PackedStorage {
    Vec(Arc<Vec<u8>>),
    PageAligned(Arc<PageAlignedBuffer<u8>>),
}

impl Deref for PackedStorage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Vec(buf) => buf.as_slice(),
            Self::PageAligned(buf) => buf.as_slice(),
        }
    }
}

impl PartialEq for PackedStorage {
    fn eq(&self, other: &Self) -> bool {
        self.deref() == other.deref()
    }
}

impl Eq for PackedStorage {}

impl PackedStorage {
    fn get_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Vec(buf) => Arc::get_mut(buf).map(Vec::as_mut_slice),
            Self::PageAligned(buf) => Arc::get_mut(buf).map(PageAlignedBuffer::as_mut_slice),
        }
    }

    fn page_aligned_ref(&self) -> Option<&PageAlignedBuffer<u8>> {
        match self {
            Self::Vec(_) => None,
            Self::PageAligned(buf) => Some(buf),
        }
    }
}

/// Read-only view of packed digits with optional shared page-aligned backing
/// for zero-copy device reuse through `PageAlignedBuffer::device_cache`.
#[derive(Clone)]
pub struct PackedDigitsBacking<'a> {
    pub encoded: &'a [u8],
    pub page_aligned: Option<Arc<PageAlignedBuffer<u8>>>,
}

impl<'a> PackedDigitsBacking<'a> {
    pub fn borrowed(encoded: &'a [u8]) -> Self {
        Self {
            encoded,
            page_aligned: None,
        }
    }
}

/// Immutable exact-width two's-complement packed signed digits.
///
/// Every group of 64 digits starts on a byte boundary because a block occupies
/// exactly `8 * bit_width` bytes. The zero suffix belongs to storage safety,
/// not to the encoded payload: architecture decoders may issue bounded word
/// vector loads that extend past the final payload byte.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PackedSignedDigits {
    storage: PackedStorage,
    encoded_len: usize,
    len: usize,
    bit_width: u8,
    bounds: SignedDigitBounds,
}

impl Default for PackedSignedDigits {
    fn default() -> Self {
        Self {
            storage: PackedStorage::Vec(Arc::new(vec![0; VECTOR_LOAD_PADDING])),
            encoded_len: 0,
            len: 0,
            bit_width: 1,
            bounds: SignedDigitBounds::ZERO,
        }
    }
}

#[cfg(test)]
impl From<Arc<[i8]>> for PackedSignedDigits {
    fn from(digits: Arc<[i8]>) -> Self {
        Self::from_i8_digits_auto(digits.as_ref().to_vec())
    }
}

impl PackedSignedDigits {
    pub(crate) fn from_i8_digits_auto(digits: Vec<i8>) -> Self {
        let bounds = signed_digit_bounds(digits.iter().copied());
        let bit_width = minimum_signed_bit_width(bounds);
        let len = digits.len();
        let encoded_len = encoded_byte_len(len, bit_width);
        // A Vec<i8> has at most isize::MAX elements. Payload bytes are at
        // most len, so adding the fixed padding cannot overflow usize.
        let mut storage =
            PackedSignedDigitWriter::allocate_zeroed_storage(encoded_len + VECTOR_LOAD_PADDING);
        if let Some(buf) = storage.get_mut() {
            encode_digits(&digits, bit_width, &mut buf[..encoded_len]);
        }
        Self {
            storage,
            encoded_len,
            len,
            bit_width,
            bounds,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_i8_digits(digits: Vec<i8>, bit_width: u8) -> Result<Self, AkitaError> {
        let mut writer = PackedSignedDigitWriter::new(digits.len(), bit_width)?;
        writer.write_at(0, &digits)?;
        writer.finish()
    }

    /// Adopt an owned encoded payload and append local vector-load padding.
    pub(crate) fn import_encoded(
        len: usize,
        bit_width: u8,
        mut bytes: Vec<u8>,
    ) -> Result<Self, AkitaError> {
        validate_bit_width(bit_width)?;
        let encoded_len = encoded_byte_len(len, bit_width);
        if bytes.len() != encoded_len {
            return Err(AkitaError::InvalidInput(
                "imported packed digit length mismatch".into(),
            ));
        }
        let tail_bits = checked::product([len, bit_width as usize]).ok_or_else(|| {
            AkitaError::InvalidInput("imported packed digit length overflow".into())
        })? % 8;
        if tail_bits != 0
            && bytes
                .last()
                .is_some_and(|last| last & !((1 << tail_bits) - 1) != 0)
        {
            return Err(AkitaError::InvalidInput(
                "imported packed digits have nonzero tail bits".into(),
            ));
        }
        bytes.try_reserve_exact(VECTOR_LOAD_PADDING).map_err(|_| {
            AkitaError::InvalidInput("packed signed-digit allocation failed".into())
        })?;
        bytes.resize(
            checked::sum([encoded_len, VECTOR_LOAD_PADDING]).ok_or_else(|| {
                AkitaError::InvalidInput("packed signed-digit storage length overflow".into())
            })?,
            0,
        );
        let mut packed = Self {
            storage: PackedStorage::Vec(Arc::new(bytes)),
            encoded_len,
            len,
            bit_width,
            bounds: SignedDigitBounds::ZERO,
        };
        packed.bounds = packed.view().scan_bounds();
        Ok(packed)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn bit_width(&self) -> u8 {
        self.bit_width
    }

    pub(crate) fn bounds(&self) -> SignedDigitBounds {
        self.bounds
    }

    pub(crate) fn encoded_bytes(&self) -> &[u8] {
        &self.storage[..self.encoded_len]
    }

    pub(crate) fn device_backing(&self) -> PackedDigitsBacking<'_> {
        PackedDigitsBacking {
            encoded: self.encoded_bytes(),
            page_aligned: match &self.storage {
                PackedStorage::Vec(_) => None,
                PackedStorage::PageAligned(buf) => Some(Arc::clone(buf)),
            },
        }
    }

    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = i8> + '_ {
        self.view().iter()
    }

    pub(crate) fn view(&self) -> PackedSignedDigitView<'_> {
        let aligned = self.storage.page_aligned_ref();
        PackedSignedDigitView {
            storage: &self.storage,
            backing_bytes: aligned.map(PageAlignedBuffer::backing_bytes),
            device_cache: aligned.map(PageAlignedBuffer::device_cache),
            stored_len: self.len,
            bit_width: self.bit_width,
            bounds: self.bounds,
            vector_safe: true,
            start: 0,
            len: self.len,
        }
    }

    pub(crate) fn zero_padded(&self, len: usize) -> Result<PackedSignedDigitView<'_>, AkitaError> {
        if len < self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: len,
            });
        }
        let mut view = self.view();
        view.len = len;
        Ok(view)
    }

    #[cfg(test)]
    pub(crate) fn decode(&self) -> Vec<i8> {
        let mut decoded = vec![0i8; self.len];
        self.decode_into(&mut decoded)
            .expect("fresh output has the exact packed digit length");
        decoded
    }

    #[cfg(test)]
    pub(crate) fn decode_into(&self, output: &mut [i8]) -> Result<(), AkitaError> {
        if output.len() != self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: output.len(),
            });
        }
        decode_prefix(self, output);
        Ok(())
    }
}

/// Builder for a packed digit stream emitted in physical order.
///
/// Writes must be monotonic. Gaps are zeroes, which the zeroed storage already
/// holds, so alignment padding costs nothing. Whole 64-digit blocks encode
/// directly into storage; only the block split by the current position waits
/// in `pending` until a later write or [`Self::finish`] completes it.
pub(crate) struct PackedSignedDigitWriter {
    storage: PackedStorage,
    encoded_len: usize,
    len: usize,
    bit_width: u8,
    position: usize,
    /// Digits of the block containing `position`; those at or past `position`
    /// are zero.
    pending: [i8; DIGITS_PER_BLOCK],
    bounds: SignedDigitBounds,
}

/// Conservative byte-allocation cap, leaving room for local SIMD padding.
const MAX_STORAGE_LEN: usize = isize::MAX as usize - VECTOR_LOAD_PADDING;

impl PackedSignedDigitWriter {
    fn allocate_zeroed_storage(storage_len: usize) -> PackedStorage {
        if storage_len >= PAGE_ALIGN_BYTES {
            if let Some(aligned) = PageAlignedBuffer::zeroed_u8(storage_len) {
                return PackedStorage::PageAligned(Arc::new(aligned));
            }
        }
        PackedStorage::Vec(Arc::new(vec![0; storage_len]))
    }

    pub(crate) fn new(len: usize, bit_width: u8) -> Result<Self, AkitaError> {
        validate_bit_width(bit_width)?;
        let encoded_len = encoded_byte_len(len, bit_width);
        // Byte allocations are capped at isize::MAX; reject larger layouts
        // before the allocator can panic.
        let storage_len = checked::sum([encoded_len, VECTOR_LOAD_PADDING])
            .filter(|&storage_len| storage_len <= MAX_STORAGE_LEN)
            .ok_or_else(|| {
                AkitaError::InvalidInput("packed signed-digit storage length overflow".into())
            })?;
        Ok(Self {
            storage: Self::allocate_zeroed_storage(storage_len),
            encoded_len,
            len,
            bit_width,
            position: 0,
            pending: [0; DIGITS_PER_BLOCK],
            bounds: SignedDigitBounds::ZERO,
        })
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn write_at(&mut self, start: usize, mut digits: &[i8]) -> Result<(), AkitaError> {
        if start < self.position {
            return Err(AkitaError::InvalidInput(
                "packed signed-digit writes must be in physical order".into(),
            ));
        }
        let end = start.checked_add(digits.len()).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit write length overflow".into())
        })?;
        if end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: end,
            });
        }
        // Skip the gap, completing the split block first if the write starts
        // past it. Compare block indices: the end of the final partial block
        // need not be representable.
        let split = self.position % DIGITS_PER_BLOCK;
        if split != 0 && start / DIGITS_PER_BLOCK > self.position / DIGITS_PER_BLOCK {
            self.flush_pending(self.position - split)?;
        }
        self.position = start;

        let offset = self.position % DIGITS_PER_BLOCK;
        if offset != 0 {
            let take = (DIGITS_PER_BLOCK - offset).min(digits.len());
            self.pending[offset..offset + take].copy_from_slice(&digits[..take]);
            self.position += take;
            digits = &digits[take..];
            if self.position.is_multiple_of(DIGITS_PER_BLOCK) {
                self.flush_pending(self.position - DIGITS_PER_BLOCK)?;
            }
        }
        let whole = digits.len() - digits.len() % DIGITS_PER_BLOCK;
        if whole != 0 {
            let encoded_start = encoded_byte_len(self.position, self.bit_width);
            let encoded_end = encoded_start + encoded_byte_len(whole, self.bit_width);
            let storage = self.storage.get_mut().ok_or_else(|| {
                AkitaError::Internal("packed write storage is not uniquely owned".into())
            })?;
            let bounds = encode_digits(
                &digits[..whole],
                self.bit_width,
                storage.get_mut(encoded_start..encoded_end).ok_or_else(|| {
                    AkitaError::Internal(
                        "streaming digit encoder whole-block range is outside its storage".into(),
                    )
                })?,
            );
            self.bounds.include_bounds(bounds);
            self.position += whole;
            digits = &digits[whole..];
        }
        self.pending[..digits.len()].copy_from_slice(digits);
        self.position += digits.len();
        Ok(())
    }

    /// Writes `num_rows` fixed-size rows of `digits_per_row` digits starting at
    /// `start`, fusing per-row digit production with bit-packing directly into
    /// the packed storage buffer with no full-region intermediate allocation.
    ///
    /// Returns `Ok(true)` when `start` and `digits_per_row` are multiples of
    /// `DIGITS_PER_BLOCK`, or `Ok(false)` (without advancing the writer) when
    /// the caller should fall back to [`Self::write_at`].
    pub(crate) fn write_aligned_rows_parallel<F>(
        &mut self,
        start: usize,
        num_rows: usize,
        digits_per_row: usize,
        fill_row: F,
    ) -> Result<bool, AkitaError>
    where
        F: Fn(usize, &mut [i8]) + Sync,
    {
        if !start.is_multiple_of(DIGITS_PER_BLOCK)
            || !digits_per_row.is_multiple_of(DIGITS_PER_BLOCK)
        {
            return Ok(false);
        }
        if start < self.position {
            return Err(AkitaError::InvalidInput(
                "packed signed-digit writes must be in physical order".into(),
            ));
        }
        let total_digits = num_rows.checked_mul(digits_per_row).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit write length overflow".into())
        })?;
        let end = start.checked_add(total_digits).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit write length overflow".into())
        })?;
        if end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: end,
            });
        }
        let split = self.position % DIGITS_PER_BLOCK;
        if split != 0 && start / DIGITS_PER_BLOCK > self.position / DIGITS_PER_BLOCK {
            self.flush_pending(self.position - split)?;
        }
        self.position = start;
        if total_digits == 0 {
            return Ok(true);
        }

        let bit_width = self.bit_width;
        let row_bytes = encoded_byte_len(digits_per_row, bit_width);
        let encoded_start = encoded_byte_len(start, bit_width);
        let encoded_end = encoded_start + num_rows * row_bytes;
        let storage = self.storage.get_mut().ok_or_else(|| {
            AkitaError::Internal("packed write storage is not uniquely owned".into())
        })?;
        let target = storage.get_mut(encoded_start..encoded_end).ok_or_else(|| {
            AkitaError::Internal(
                "streaming digit encoder aligned-row range is outside its storage".into(),
            )
        })?;

        let run_chunk = |row_base: usize, out_chunk: &mut [u8], scratch: &mut [i8]| {
            let mut bounds = SignedDigitBounds::ZERO;
            for (local_idx, row_out) in out_chunk.chunks_exact_mut(row_bytes).enumerate() {
                fill_row(row_base + local_idx, scratch);
                bounds.include_bounds(encode_digits_serial(scratch, bit_width, row_out));
            }
            bounds
        };

        let bounds = {
            #[cfg(feature = "parallel")]
            if total_digits >= PARALLEL_ENCODE_THRESHOLD {
                const TARGET_CHUNK_DIGITS: usize = 65_536;
                let rows_per_chunk = (TARGET_CHUNK_DIGITS / digits_per_row.max(1)).max(1);
                target
                    .par_chunks_mut(rows_per_chunk * row_bytes)
                    .enumerate()
                    .map_init(
                        || vec![0i8; digits_per_row],
                        |scratch, (chunk_idx, out_chunk)| {
                            run_chunk(chunk_idx * rows_per_chunk, out_chunk, scratch)
                        },
                    )
                    .reduce(
                        || SignedDigitBounds::ZERO,
                        |mut left, right| {
                            left.include_bounds(right);
                            left
                        },
                    )
            } else {
                let mut scratch = vec![0i8; digits_per_row];
                run_chunk(0, target, &mut scratch)
            }
            #[cfg(not(feature = "parallel"))]
            {
                let mut scratch = vec![0i8; digits_per_row];
                run_chunk(0, target, &mut scratch)
            }
        };

        self.bounds.include_bounds(bounds);
        self.position = end;
        Ok(true)
    }

    pub(crate) fn finish(mut self) -> Result<PackedSignedDigits, AkitaError> {
        let split = self.position % DIGITS_PER_BLOCK;
        if split != 0 {
            self.flush_pending(self.position - split)?;
        }
        validate_bounds(self.bounds, self.bit_width)?;
        Ok(PackedSignedDigits {
            storage: self.storage,
            encoded_len: self.encoded_len,
            len: self.len,
            bit_width: self.bit_width,
            bounds: self.bounds,
        })
    }

    /// Encode the pending block starting at digit `block_start` and clear it.
    fn flush_pending(&mut self, block_start: usize) -> Result<(), AkitaError> {
        let block_len = (self.len - block_start).min(DIGITS_PER_BLOCK);
        let encoded_start = encoded_byte_len(block_start, self.bit_width);
        let encoded_end = encoded_start + encoded_byte_len(block_len, self.bit_width);
        let storage = self.storage.get_mut().ok_or_else(|| {
            AkitaError::Internal("packed flush storage is not uniquely owned".into())
        })?;
        let bounds = encode_digits(
            &self.pending[..block_len],
            self.bit_width,
            storage.get_mut(encoded_start..encoded_end).ok_or_else(|| {
                AkitaError::Internal(
                    "streaming digit encoder pending-block range is outside its storage".into(),
                )
            })?,
        );
        self.bounds.include_bounds(bounds);
        self.pending = [0; DIGITS_PER_BLOCK];
        Ok(())
    }
}

impl akita_types::WitnessCoefficientSink for PackedSignedDigitWriter {
    fn write_coefficients(&mut self, start: usize, coefficients: &[i8]) -> Result<(), AkitaError> {
        self.write_at(start, coefficients)
    }
}

/// A logical zero-padded view without a second allocation of the witness.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackedSignedDigitView<'a> {
    storage: &'a [u8],
    backing_bytes: Option<usize>,
    device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    stored_len: usize,
    bit_width: u8,
    bounds: SignedDigitBounds,
    vector_safe: bool,
    start: usize,
    len: usize,
}

pub(crate) type RawPageAlignedStorage<'a> = (
    &'a [u8],
    usize,
    Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    usize,
    usize,
);

impl<'a> PackedSignedDigitView<'a> {
    /// Scan a validated view in independent blocks, without per-digit iterator overhead.
    pub(crate) fn scan_bounds(self) -> SignedDigitBounds {
        const CHUNK: usize = 1 << 16;
        let scan = |chunk: usize| {
            let start = chunk * CHUNK;
            let end = start + (self.len - start).min(CHUNK);
            if self.bit_width == 8 && self.start + end <= self.stored_len {
                return signed_digit_bounds(
                    self.storage[self.start + start..self.start + end]
                        .iter()
                        .map(|&byte| byte as i8),
                );
            }
            let mut bounds = SignedDigitBounds::ZERO;
            let mut decoded = [0i8; 4096];
            for offset in (start..end).step_by(decoded.len()) {
                let count = (end - offset).min(decoded.len());
                self.decode_validated_range(offset, &mut decoded[..count]);
                bounds.include_bounds(signed_digit_bounds(decoded[..count].iter().copied()));
            }
            bounds
        };
        let chunks = self.len.div_ceil(CHUNK);
        let combine = |mut bounds: SignedDigitBounds, chunk| {
            bounds.include_bounds(chunk);
            bounds
        };
        #[cfg(feature = "parallel")]
        if self.len >= CHUNK {
            return (0..chunks)
                .into_par_iter()
                .map(scan)
                .reduce(|| SignedDigitBounds::ZERO, combine);
        }
        (0..chunks).map(scan).fold(SignedDigitBounds::ZERO, combine)
    }

    #[inline]
    fn decode_stored(self, index: usize) -> i8 {
        if self.vector_safe {
            scalar::decode_at(self.storage, index, self.bit_width)
        } else {
            scalar::decode_at_zero_padded(self.storage, index, self.bit_width)
        }
    }

    #[cfg(test)]
    pub(crate) fn from_encoded(
        storage: &'a [u8],
        live_len: usize,
        stored_len: usize,
        physical_len: usize,
        bit_width: u8,
        negative_abs_max: u8,
        positive_max: u8,
    ) -> Result<Self, AkitaError> {
        validate_bit_width(bit_width)?;
        if live_len == 0 || live_len > stored_len || stored_len > physical_len {
            return Err(AkitaError::InvalidInput(
                "packed signed-digit view has inconsistent extents".into(),
            ));
        }
        let stored_bits =
            checked::product([stored_len, usize::from(bit_width)]).ok_or_else(|| {
                AkitaError::InvalidInput("packed signed-digit stored length overflow".into())
            })?;
        let expected_bytes = checked::div_ceil(stored_bits, 8).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit byte length overflow".into())
        })?;
        if storage.len() != expected_bytes {
            return Err(AkitaError::InvalidSize {
                expected: expected_bytes,
                actual: storage.len(),
            });
        }
        let used_final_bits = stored_bits % 8;
        if used_final_bits != 0 {
            let unused_mask = !((1u8 << used_final_bits) - 1);
            if storage.last().is_some_and(|byte| byte & unused_mask != 0) {
                return Err(AkitaError::InvalidInput(
                    "packed signed-digit payload has non-canonical trailing bits".into(),
                ));
            }
        }
        let bounds = SignedDigitBounds {
            negative_abs_max,
            positive_max,
        };
        validate_bounds(bounds, bit_width)?;
        let mut decoded_bounds = SignedDigitBounds {
            negative_abs_max: 0,
            positive_max: 0,
        };
        for index in 0..stored_len {
            let digit = scalar::decode_at_zero_padded(storage, index, bit_width);
            if digit < 0 {
                decoded_bounds.negative_abs_max =
                    decoded_bounds.negative_abs_max.max(digit.unsigned_abs());
            } else {
                decoded_bounds.positive_max = decoded_bounds.positive_max.max(digit as u8);
            }
        }
        if decoded_bounds != bounds {
            return Err(AkitaError::InvalidInput(format!(
                "packed signed-digit bounds [-{}, {}] disagree with decoded stored bounds [-{}, {}]",
                bounds.negative_abs_max,
                bounds.positive_max,
                decoded_bounds.negative_abs_max,
                decoded_bounds.positive_max,
            )));
        }
        Ok(Self {
            storage,
            backing_bytes: None,
            device_cache: None,
            stored_len,
            bit_width,
            bounds,
            vector_safe: false,
            start: 0,
            len: physical_len,
        })
    }

    pub(crate) fn len(self) -> usize {
        self.len
    }

    pub(crate) fn bit_width(self) -> u8 {
        self.bit_width
    }

    /// Copies the packed fields of digits `start..start + count` into `output`,
    /// zero-filling past the stored digits. Returns `Ok(false)` when the range
    /// is not whole bytes of storage or `output.len()` differs.
    pub(crate) fn copy_packed_range(
        self,
        start: usize,
        count: usize,
        output: &mut [u8],
    ) -> Result<bool, AkitaError> {
        let end = start.checked_add(count).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit copy range overflow".into())
        })?;
        if end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: end,
            });
        }
        let source_start = self.start + start;
        let (first_byte, shift) = scalar::bit_position(source_start, self.bit_width);
        let (num_bytes, end_shift) = scalar::bit_position(count, self.bit_width);
        if shift != 0 || end_shift != 0 || output.len() != num_bytes {
            return Ok(false);
        }
        output.fill(0);
        let live = self.stored_len.saturating_sub(source_start).min(count);
        if live == 0 {
            return Ok(true);
        }
        let (live_bytes, live_bits) = scalar::bit_position(live, self.bit_width);
        output[..live_bytes].copy_from_slice(&self.storage[first_byte..first_byte + live_bytes]);
        if live_bits != 0 {
            output[live_bytes] = self.storage[first_byte + live_bytes] & ((1u8 << live_bits) - 1);
        }
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn block_count(self) -> usize {
        self.len.div_ceil(DIGITS_PER_BLOCK)
    }

    #[cfg(test)]
    pub(crate) fn uses_vector_safe_storage(self) -> bool {
        self.vector_safe
    }

    pub(crate) fn bounds(self) -> SignedDigitBounds {
        self.bounds
    }

    pub(crate) fn get(self, index: usize) -> Option<i8> {
        if index >= self.len {
            return None;
        }
        let source_index = self.start + index;
        Some(if source_index < self.stored_len {
            self.decode_stored(source_index)
        } else {
            0
        })
    }

    #[inline(always)]
    pub(crate) fn at(self, index: usize) -> i8 {
        self.get(index).expect("packed digit index is in bounds")
    }

    pub(crate) fn slice(self, range: Range<usize>) -> Result<Self, AkitaError> {
        if range.start > range.end || range.end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: range.end,
            });
        }
        Ok(Self {
            storage: self.storage,
            backing_bytes: self.backing_bytes,
            device_cache: self.device_cache,
            stored_len: self.stored_len,
            bit_width: self.bit_width,
            bounds: self.bounds,
            vector_safe: self.vector_safe,
            start: self.start + range.start,
            len: range.len(),
        })
    }

    pub(crate) fn raw_page_aligned_storage(self) -> Option<RawPageAlignedStorage<'a>> {
        let backing_bytes = self.backing_bytes?;
        Some((
            self.storage,
            backing_bytes,
            self.device_cache,
            self.start,
            self.stored_len,
        ))
    }

    pub(crate) fn iter(self) -> PackedSignedDigitIter<'a> {
        PackedSignedDigitIter {
            view: self,
            position: 0,
            decoded_start: 0,
            decoded_len: 0,
            decoded: [0; DIGITS_PER_BLOCK],
        }
    }

    pub(crate) fn decode_array<const N: usize>(self, start: usize) -> Result<[i8; N], AkitaError> {
        let mut output = [0i8; N];
        self.decode_range(start, &mut output)?;
        Ok(output)
    }

    pub(crate) fn decode_range(self, start: usize, output: &mut [i8]) -> Result<usize, AkitaError> {
        let end = start.checked_add(output.len()).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit decode range overflow".into())
        })?;
        if end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: end,
            });
        }

        Ok(self.decode_validated_range(start, output))
    }

    // Callers own a range within the validated view; no fallible work remains.
    fn decode_validated_range(self, start: usize, output: &mut [i8]) -> usize {
        output.fill(0);
        let source_start = self.start + start;
        let source_end = source_start + output.len();
        let live_end = self.stored_len.min(source_end);
        if source_start >= live_end {
            return 0;
        }
        let live = live_end - source_start;
        let scalar_prefix =
            (DIGITS_PER_BLOCK - source_start % DIGITS_PER_BLOCK).min(live) % DIGITS_PER_BLOCK;
        for (offset, slot) in output.iter_mut().take(scalar_prefix).enumerate() {
            *slot = self.decode_stored(source_start + offset);
        }
        let block_start = source_start + scalar_prefix;
        let full_blocks = (live - scalar_prefix) / DIGITS_PER_BLOCK;
        for (offset, block) in output[scalar_prefix..]
            .as_chunks_mut::<DIGITS_PER_BLOCK>()
            .0
            .iter_mut()
            .take(full_blocks)
            .enumerate()
        {
            decode_full_block_view(
                self.storage,
                self.bit_width,
                self.vector_safe,
                block_start / DIGITS_PER_BLOCK + offset,
                block,
            );
        }
        let decoded = scalar_prefix + full_blocks * DIGITS_PER_BLOCK;
        for (offset, slot) in output
            .iter_mut()
            .skip(decoded)
            .take(live - decoded)
            .enumerate()
        {
            *slot = self.decode_stored(source_start + decoded + offset);
        }
        live
    }

    #[cfg(test)]
    pub(crate) fn decode_block(
        self,
        block_index: usize,
        output: &mut [i8; DIGITS_PER_BLOCK],
    ) -> Result<usize, AkitaError> {
        let start = checked::product([block_index, DIGITS_PER_BLOCK]).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit block offset overflow".into())
        })?;
        if start >= self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.block_count(),
                actual: block_index,
            });
        }

        self.decode_range(start, output)
    }
}

pub(crate) struct PackedSignedDigitIter<'a> {
    view: PackedSignedDigitView<'a>,
    position: usize,
    decoded_start: usize,
    decoded_len: usize,
    decoded: [i8; DIGITS_PER_BLOCK],
}

impl Iterator for PackedSignedDigitIter<'_> {
    type Item = i8;

    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.view.len() {
            return None;
        }
        if self.position < self.decoded_start
            || self.position >= self.decoded_start + self.decoded_len
        {
            self.refill();
        }
        let value = self.decoded[self.position - self.decoded_start];
        self.position += 1;
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.view.len() - self.position;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for PackedSignedDigitIter<'_> {}
impl FusedIterator for PackedSignedDigitIter<'_> {}

impl PackedSignedDigitIter<'_> {
    #[inline(always)]
    fn refill(&mut self) {
        self.decoded_start = self.position;
        let source_position = self.view.start + self.position;
        let until_aligned =
            (DIGITS_PER_BLOCK - source_position % DIGITS_PER_BLOCK) % DIGITS_PER_BLOCK;
        let batch_len = if until_aligned == 0 {
            DIGITS_PER_BLOCK
        } else {
            until_aligned
        };
        self.decoded_len = (self.view.len() - self.position).min(batch_len);
        // position < view.len() comes from next(), and decoded_len is bounded
        // by the remaining view length, so this range is valid by construction.
        self.view
            .decode_validated_range(self.decoded_start, &mut self.decoded[..self.decoded_len]);
    }
}

#[cfg(test)]
fn decode_prefix(digits: &PackedSignedDigits, output: &mut [i8]) {
    let full_blocks = output.len() / DIGITS_PER_BLOCK;
    for (block_index, block) in output
        .chunks_exact_mut(DIGITS_PER_BLOCK)
        .take(full_blocks)
        .enumerate()
    {
        let block: &mut [i8; DIGITS_PER_BLOCK] = block.try_into().expect("exact chunk length");
        decode_full_block(digits, block_index, block);
    }
    for (index, slot) in output
        .iter_mut()
        .enumerate()
        .skip(full_blocks * DIGITS_PER_BLOCK)
    {
        *slot = scalar::decode_at(&digits.storage, index, digits.bit_width);
    }
}

#[inline]
#[cfg(test)]
fn decode_full_block(
    digits: &PackedSignedDigits,
    block_index: usize,
    output: &mut [i8; DIGITS_PER_BLOCK],
) {
    decode_full_block_view(&digits.storage, digits.bit_width, true, block_index, output);
}

#[inline]
fn decode_full_block_view(
    storage: &[u8],
    bit_width: u8,
    vector_safe: bool,
    block_index: usize,
    output: &mut [i8; DIGITS_PER_BLOCK],
) {
    let byte_offset = block_index * usize::from(bit_width) * 8;
    let encoded = &storage[byte_offset..];
    if !vector_safe {
        scalar::decode_full_block_zero_padded(encoded, bit_width, output);
        return;
    }
    debug_assert!(encoded.len() >= usize::from(bit_width) * 8 + VECTOR_LOAD_PADDING);

    #[cfg(target_arch = "x86_64")]
    if x86_64::try_decode_full_block(encoded, bit_width, output) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // NEON is part of the baseline AArch64 architecture.
        unsafe { aarch64::decode_full_block(encoded, bit_width, output) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    scalar::decode_full_block(encoded, bit_width, output);

    #[cfg(target_arch = "x86_64")]
    scalar::decode_full_block(encoded, bit_width, output);
}

fn encoded_byte_len(len: usize, bit_width: u8) -> usize {
    // Precondition: bit_width is already validated to 1..=8. Divide first
    // to avoid overflowing the bit count. Each full eight-digit group uses
    // at most eight bytes, and the tail uses at most one byte per digit,
    // so the result is at most len and neither product nor sum can overflow.
    len / 8 * usize::from(bit_width) + (len % 8 * usize::from(bit_width)).div_ceil(8)
}

fn validate_bit_width(bit_width: u8) -> Result<(), AkitaError> {
    if !(1..=8).contains(&bit_width) {
        return Err(AkitaError::InvalidInput(format!(
            "packed signed-digit width must be in 1..=8, got {bit_width}"
        )));
    }
    Ok(())
}

fn validate_bounds(bounds: SignedDigitBounds, bit_width: u8) -> Result<(), AkitaError> {
    let half = 1i16 << (bit_width - 1);
    if i16::from(bounds.negative_abs_max) <= half && i16::from(bounds.positive_max) < half {
        return Ok(());
    }
    Err(AkitaError::InvalidInput(format!(
        "digit bounds [-{}, {}] do not fit signed {bit_width}-bit storage",
        bounds.negative_abs_max, bounds.positive_max,
    )))
}

fn signed_digit_bounds(digits: impl Iterator<Item = i8>) -> SignedDigitBounds {
    // Folding from zero makes the minimum's magnitude the largest negative
    // magnitude and the maximum the largest nonnegative digit.
    let (min, max) = digits.fold((0i8, 0i8), |(min, max), digit| {
        (min.min(digit), max.max(digit))
    });
    SignedDigitBounds {
        negative_abs_max: min.unsigned_abs(),
        positive_max: max as u8,
    }
}

fn minimum_signed_bit_width(bounds: SignedDigitBounds) -> u8 {
    // SignedDigitBounds is built only from i8 extrema. Eight bits therefore
    // cover the remaining case after testing the seven narrower widths.
    for bit_width in 1..8 {
        let half = 1u16 << (bit_width - 1);
        if u16::from(bounds.negative_abs_max) <= half && u16::from(bounds.positive_max) < half {
            return bit_width;
        }
    }
    8
}

/// Encode `digits` from a block boundary and return their bounds.
fn encode_digits_serial(digits: &[i8], bit_width: u8, output: &mut [u8]) -> SignedDigitBounds {
    debug_assert_eq!(output.len(), encoded_byte_len(digits.len(), bit_width));
    #[cfg(target_arch = "aarch64")]
    if matches!(bit_width, 2..=4) {
        // SAFETY: `bit_width` is in `2..=4` and
        // `output.len() == encoded_byte_len(digits.len(), bit_width)`.
        return unsafe { aarch64::encode_blocks_with_bounds(digits, bit_width, output) };
    }
    encode_digits_portable(digits, bit_width, output)
}

fn encode_digits(digits: &[i8], bit_width: u8, output: &mut [u8]) -> SignedDigitBounds {
    debug_assert_eq!(output.len(), encoded_byte_len(digits.len(), bit_width));
    let encode = |output: &mut [u8], digits: &[i8]| encode_digits_serial(digits, bit_width, output);

    #[cfg(feature = "parallel")]
    if digits.len() >= PARALLEL_ENCODE_THRESHOLD {
        const TASK_BLOCKS: usize = 64;
        let block_bytes = usize::from(bit_width) * 8;
        return output
            .par_chunks_mut(block_bytes * TASK_BLOCKS)
            .zip(digits.par_chunks(DIGITS_PER_BLOCK * TASK_BLOCKS))
            .map(|(output, digits)| encode(output, digits))
            .reduce(
                || SignedDigitBounds::ZERO,
                |mut bounds, task| {
                    bounds.include_bounds(task);
                    bounds
                },
            );
    }

    encode(output, digits)
}

fn encode_digits_portable(digits: &[i8], bit_width: u8, output: &mut [u8]) -> SignedDigitBounds {
    let block_bytes = usize::from(bit_width) * 8;
    output
        .chunks_mut(block_bytes)
        .zip(digits.chunks(DIGITS_PER_BLOCK))
        .for_each(|(encoded, source)| scalar::encode_block(source, bit_width, encoded));
    signed_digit_bounds(digits.iter().copied())
}

#[cfg(test)]
mod tests;

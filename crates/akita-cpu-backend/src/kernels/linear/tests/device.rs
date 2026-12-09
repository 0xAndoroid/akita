use super::*;
use crate::kernels::linear::{
    mat_vec_mul_ntt_blocks_i8, mat_vec_mul_packed_digits_shared, DigitMatVecDevice,
    DigitMatVecFieldMatrix, DigitShape, I8CommitPolicy, PackedDigitsMatVec, PackedZeroCopyInput,
    SharedSplit,
};
use crate::sources::block_digits::PackedDigits;
use crate::sources::packed_digits::PackedSignedDigits;
use akita_algebra::ntt::tables::Q128_NUM_PRIMES;
use akita_error::AkitaError;
use akita_types::{select_crt_ntt_params, ProtocolCrtNttParams};
use jolt_field::Prime128Offset6A23801F;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Debug)]
struct SchoolbookZeroCopyDevice {
    ring_d: usize,
    primes: Vec<u32>,
    residues: Vec<u32>,
    fail: bool,
    refuse_zero_copy: bool,
    packed_calls: Arc<AtomicUsize>,
}

fn unpack_signed(bytes: &[u8], digit_start: usize, count: usize, bit_width: u8) -> Vec<i8> {
    let bits = usize::from(bit_width);
    let mut digits = Vec::with_capacity(count);
    for offset in 0..count {
        let bit = (digit_start + offset) * bits;
        let lo = u16::from(bytes[bit / 8]);
        let hi = bytes.get(bit / 8 + 1).copied().map_or(0, u16::from);
        let field = (((lo | (hi << 8)) >> (bit % 8)) as u8) << (8 - bits);
        digits.push((field as i8) >> (8 - bits));
    }
    digits
}

impl SchoolbookZeroCopyDevice {
    fn from_flat<const D: usize>(
        flat_rows: &[CyclotomicRing<Prime128Offset6A23801F, D>],
        fail: bool,
        refuse_zero_copy: bool,
        packed_calls: Arc<AtomicUsize>,
    ) -> Arc<dyn DigitMatVecDevice> {
        let ProtocolCrtNttParams::Q128(params) =
            select_crt_ntt_params::<Prime128Offset6A23801F, D>().unwrap()
        else {
            unreachable!()
        };
        let primes = params.primes.map(|p| p.p as u32).to_vec();
        let mut residues = Vec::with_capacity(flat_rows.len() * primes.len() * D);
        for ring in flat_rows {
            let mut crt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::from_ring(ring, &params);
            for (k, limb) in crt.limbs.iter_mut().enumerate() {
                akita_algebra::ntt::butterfly::inverse_ntt(
                    limb,
                    params.primes[k],
                    &params.twiddles[k],
                    params.kernel_plan(),
                );
                for &v in limb.iter() {
                    residues.push(params.primes[k].to_canonical(v) as u32);
                }
            }
        }
        Arc::new(Self {
            ring_d: D,
            primes,
            residues,
            fail,
            refuse_zero_copy,
            packed_calls,
        })
    }

    fn run_digits(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        digits: &[i8],
    ) -> Vec<u32> {
        let (d, k) = (self.ring_d, self.primes.len());
        let mut out = Vec::with_capacity(tasks.len() * num_rows * k * d);
        let mut task_digits = digits.chunks_exact(d);
        for task in tasks {
            let rows = task_digits.by_ref().take(task.len()).collect::<Vec<_>>();
            for row in 0..num_rows {
                for (prime_index, &prime) in self.primes.iter().enumerate() {
                    let prime = i128::from(prime);
                    let mut product = vec![0i128; d];
                    for (column, digit) in task.clone().zip(&rows) {
                        let element = row * num_cols + column;
                        let entry = &self.residues[(element * k + prime_index) * d..][..d];
                        for (i, &a) in entry.iter().enumerate() {
                            for (j, &b) in digit.iter().enumerate() {
                                let term = i128::from(a) * i128::from(b);
                                if i + j < d {
                                    product[i + j] += term;
                                } else {
                                    product[i + j - d] -= term;
                                }
                            }
                        }
                    }
                    out.extend(product.iter().map(|v| v.rem_euclid(prime) as u32));
                }
            }
        }
        out
    }
}

impl DigitMatVecDevice for SchoolbookZeroCopyDevice {
    fn mat_vec(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        fill: &mut dyn FnMut(&mut [i8]),
    ) -> Result<Vec<u32>, AkitaError> {
        let mut digits = vec![0x5Ai8; tasks.iter().map(Range::len).sum::<usize>() * self.ring_d];
        fill(&mut digits);
        Ok(self.run_digits(num_rows, num_cols, tasks, &digits))
    }

    fn mat_vec_packed(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        bit_width: u8,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> Option<Result<Vec<u32>, AkitaError>> {
        self.packed_calls.fetch_add(1, Ordering::Relaxed);
        let total_digits = tasks.iter().map(Range::len).sum::<usize>() * self.ring_d;
        let mut packed = vec![0u8; (total_digits * usize::from(bit_width)).div_ceil(8)];
        fill(&mut packed);
        let digits = unpack_signed(&packed, 0, total_digits, bit_width);
        Some(Ok(self.run_digits(num_rows, num_cols, tasks, &digits)))
    }

    /// # Safety
    /// Caller upholds `DigitMatVecDevice::mat_vec_packed_zero_copy` preconditions.
    unsafe fn mat_vec_packed_zero_copy(
        &self,
        input: &PackedZeroCopyInput<'_>,
    ) -> Option<Result<Vec<u32>, AkitaError>> {
        if self.refuse_zero_copy {
            return None;
        }
        if self.fail {
            return Some(Err(AkitaError::Internal("injected device failure".into())));
        }
        let mut ranges = Vec::with_capacity(input.tasks.len());
        let mut digits = Vec::new();
        for (cols, digit_start) in input.tasks {
            ranges.push(cols.clone());
            digits.extend(unpack_signed(
                input.storage,
                *digit_start,
                cols.len() * self.ring_d,
                input.bit_width,
            ));
        }
        Some(Ok(self.run_digits(
            input.num_rows,
            input.num_cols,
            &ranges,
            &digits,
        )))
    }
}

pub(crate) fn mock_schoolbook_field_device_factory(
    matrix: DigitMatVecFieldMatrix<'_>,
) -> Option<Arc<dyn DigitMatVecDevice>> {
    let (d, k_len) = (matrix.ring_d, matrix.primes.len());
    let num_elems = matrix.coeffs_words.len() / (4 * d);
    let half = matrix.field_modulus / 2;
    let mut residues = vec![0u32; num_elems * k_len * d];
    for e in 0..num_elems {
        for i in 0..d {
            let w = &matrix.coeffs_words[(e * d + i) * 4..][..4];
            let val = u128::from(w[0])
                | (u128::from(w[1]) << 32)
                | (u128::from(w[2]) << 64)
                | (u128::from(w[3]) << 96);
            for (k, &prime) in matrix.primes.iter().enumerate() {
                let p = u128::from(prime);
                let res = if val > half {
                    let mag = (matrix.field_modulus - val) % p;
                    if mag == 0 {
                        0
                    } else {
                        (p - mag) as u32
                    }
                } else {
                    (val % p) as u32
                };
                residues[(e * k_len + k) * d + i] = res;
            }
        }
    }
    Some(Arc::new(SchoolbookZeroCopyDevice {
        ring_d: d,
        primes: matrix.primes.to_vec(),
        residues,
        fail: false,
        refuse_zero_copy: false,
        packed_calls: Arc::new(AtomicUsize::new(0)),
    }))
}

#[test]
fn zero_copy_packed_digit_mat_vec_matches_cpu_and_recovers_on_error() {
    type F = Prime128Offset6A23801F;
    const D: usize = 64;
    let (num_rows, num_cols, num_blocks) = (2, 6, 120);
    let log_basis = 3;

    let flat_rows = (0..num_rows * num_cols)
        .map(|element| {
            CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|i| {
                let small = F::from_u64((element * 131 + i * 17 + 1) as u64);
                if (element + i) % 2 == 0 {
                    -small * small * small
                } else {
                    small * small * small * small
                }
            }))
        })
        .collect::<Vec<_>>();
    let flat = FlatMatrix::from_ring_slice(&flat_rows);
    let slot = prepare_both_transforms(flat.ring_view::<D>(num_rows, num_cols).unwrap()).unwrap();

    // Large enough to trigger 16 KiB PageAlignedBuffer backing (>= 16384 bytes packed).
    let num_rings = (num_blocks - 1) * num_cols + 2;
    let digits = (0..num_rings * D)
        .map(|index| ((index * 7 + index / D) % 8) as i8 - 4)
        .collect::<Vec<_>>();
    let packed = PackedSignedDigits::from_i8_digits_auto(digits);
    assert!(packed.view().raw_page_aligned_storage().is_some());
    let source = PackedDigits {
        digits: packed.view(),
        num_rings,
    };
    let blocks = (0..num_blocks)
        .map(|b| b * num_cols..((b + 1) * num_cols).min(num_rings))
        .collect::<Vec<_>>();
    let shape = DigitShape {
        num_digits: 1,
        log_basis,
    };
    let split = SharedSplit {
        min_columns: 2 * num_cols,
    };
    let run_cpu = |src: &PackedDigits<'_>, blks: &[Range<usize>]| {
        mat_vec_mul_ntt_blocks_i8::<F, _, D>(
            &slot,
            num_rows,
            num_cols,
            src,
            blks,
            shape,
            true,
            I8CommitPolicy::Recursive { raw: false },
        )
        .unwrap()
    };
    let run_dev = |src: &PackedDigits<'_>,
                   blks: &[Range<usize>],
                   dev: &Arc<dyn DigitMatVecDevice>| {
        let req = PackedDigitsMatVec {
            num_rows,
            num_cols,
            source: src,
            blocks: blks,
            shape,
            split,
        };
        mat_vec_mul_packed_digits_shared::<F, D>(&slot, &req, || Ok(Some(Arc::clone(dev)))).unwrap()
    };

    let expected = run_cpu(&source, &blocks);
    let ok_dev = SchoolbookZeroCopyDevice::from_flat(
        &flat_rows,
        false,
        false,
        Arc::new(AtomicUsize::new(0)),
    );
    assert_eq!(run_dev(&source, &blocks, &ok_dev).unwrap(), expected);

    let padded_rings = num_rings + num_cols + 17;
    let padded_source = PackedDigits {
        digits: packed.zero_padded(padded_rings * D).unwrap(),
        num_rings: padded_rings,
    };
    let padded_blocks: Vec<_> = (0..padded_rings.div_ceil(num_cols))
        .map(|b| b * num_cols..((b + 1) * num_cols).min(padded_rings))
        .collect();
    let expected_padded = run_cpu(&padded_source, &padded_blocks);
    assert_eq!(
        run_dev(&padded_source, &padded_blocks, &ok_dev).unwrap(),
        expected_padded
    );

    let packed_calls = Arc::new(AtomicUsize::new(0));
    let packed_dev =
        SchoolbookZeroCopyDevice::from_flat(&flat_rows, false, true, Arc::clone(&packed_calls));
    assert_eq!(
        run_dev(&padded_source, &padded_blocks, &packed_dev).unwrap(),
        expected_padded
    );
    assert_eq!(packed_calls.load(Ordering::Relaxed), 1);

    let fail_dev =
        SchoolbookZeroCopyDevice::from_flat(&flat_rows, true, false, Arc::new(AtomicUsize::new(0)));
    assert!(run_dev(&source, &blocks, &fail_dev).is_none());
}

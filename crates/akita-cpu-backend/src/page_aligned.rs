//! Prover-local page-aligned buffers for zero-copy device mapping.

use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use jolt_field::solinas::parallel::*;
use jolt_field::{cfg_iter, cfg_iter_mut};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::any::Any;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::{align_of, needs_drop, size_of, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr::{copy_nonoverlapping, drop_in_place, slice_from_raw_parts_mut, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const PAGE_ALIGN_BYTES: usize = 16_384;

pub struct PageAlignedBuffer<T> {
    // Dropped strictly before `ptr` is freed.
    device_cache: OnceLock<Box<dyn Any + Send + Sync>>,
    ptr: NonNull<T>,
    len: usize,
    backing_bytes: usize,
    layout: Layout,
}

// SAFETY: `PageAlignedBuffer<T>` uniquely owns its heap allocation, matching `Vec<T>`.
unsafe impl<T: Send> Send for PageAlignedBuffer<T> {}
// SAFETY: shared access only yields `&[T]`, matching `Vec<T>`.
unsafe impl<T: Sync> Sync for PageAlignedBuffer<T> {}

impl<T: Debug> Debug for PageAlignedBuffer<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        <[T] as Debug>::fmt(self, f)
    }
}

impl<T: PartialEq> PartialEq for PageAlignedBuffer<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for PageAlignedBuffer<T> {}

impl<T> PageAlignedBuffer<T> {
    fn allocate_zeroed_raw(len: usize) -> Option<(NonNull<T>, usize, Layout)> {
        let elem_size = size_of::<T>();
        if len == 0 || elem_size == 0 {
            return None;
        }
        let used_bytes = len.checked_mul(elem_size)?;
        let backing_bytes = used_bytes.checked_next_multiple_of(PAGE_ALIGN_BYTES)?;
        let align = PAGE_ALIGN_BYTES.max(align_of::<T>());
        let layout = Layout::from_size_align(backing_bytes, align).ok()?;
        // SAFETY: `backing_bytes > 0` and `align` is a power of two. Zeroing
        // ensures trailing page-padding bytes are initialized and readable.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw.cast::<T>())?;
        Some((ptr, backing_bytes, layout))
    }

    pub(crate) fn from_par_map<S: Sync>(
        src: &[S],
        f: impl Fn(&S) -> T + Send + Sync,
    ) -> Option<Self>
    where
        T: Send,
    {
        struct Guard<T> {
            ptr: NonNull<T>,
            layout: Layout,
            initialized: Option<Vec<AtomicBool>>,
        }
        impl<T> Drop for Guard<T> {
            fn drop(&mut self) {
                if let Some(flags) = &mut self.initialized {
                    for (idx, flag) in flags.iter_mut().enumerate() {
                        if *flag.get_mut() {
                            // SAFETY: slot `idx` was initialized before unwinding.
                            unsafe { drop_in_place(self.ptr.as_ptr().add(idx)) };
                        }
                    }
                }
                // SAFETY: `self.ptr` was allocated with `self.layout`.
                unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout) };
            }
        }

        let (ptr, backing_bytes, layout) = Self::allocate_zeroed_raw(src.len())?;
        let guard = Guard {
            ptr,
            layout,
            initialized: needs_drop::<T>().then(|| {
                (0..src.len())
                    .map(|_| AtomicBool::new(false))
                    .collect::<Vec<_>>()
            }),
        };
        // SAFETY: `ptr` has space for `src.len()` uninitialized `T` elements.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<MaybeUninit<T>>(), src.len())
        };
        let flags = guard.initialized.as_deref();
        cfg_iter_mut!(dst)
            .zip(cfg_iter!(src))
            .enumerate()
            .for_each(|(idx, (slot, item))| {
                slot.write(f(item));
                if let Some(flags) = flags {
                    flags[idx].store(true, Ordering::Relaxed);
                }
            });
        std::mem::forget(guard);
        Some(Self {
            device_cache: OnceLock::new(),
            ptr,
            len: src.len(),
            backing_bytes,
            layout,
        })
    }

    pub fn from_slice(src: &[T]) -> Option<Self>
    where
        T: Copy,
    {
        let (ptr, backing_bytes, layout) = Self::allocate_zeroed_raw(src.len())?;
        // SAFETY: `ptr` is disjoint from `src` and holds at least `src.len()` elements.
        unsafe {
            copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len());
        }
        Some(Self {
            device_cache: OnceLock::new(),
            ptr,
            len: src.len(),
            backing_bytes,
            layout,
        })
    }

    pub fn try_clone(&self) -> Option<Self>
    where
        T: Copy,
    {
        Self::from_slice(self.as_slice())
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: all `self.len` elements are initialized and valid for `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // Drop any cached read-only device view before mutating the backing memory.
        let _ = self.device_cache.take();
        // SAFETY: all `self.len` elements are initialized and uniquely owned by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[must_use]
    pub const fn backing_bytes(&self) -> usize {
        self.backing_bytes
    }

    #[must_use]
    pub fn device_cache(&self) -> &OnceLock<Box<dyn Any + Send + Sync>> {
        &self.device_cache
    }
    /// Allocates `len` zero-initialized elements on 16 KiB-aligned pages.
    ///
    /// # Safety
    /// The all-zero bit pattern must be a valid value of `T`.
    unsafe fn zeroed_pod(len: usize) -> Option<Self> {
        let (ptr, backing_bytes, layout) = Self::allocate_zeroed_raw(len)?;
        Some(Self {
            device_cache: OnceLock::new(),
            ptr,
            len,
            backing_bytes,
            layout,
        })
    }
}

impl PageAlignedBuffer<u8> {
    #[must_use]
    pub fn zeroed_u8(len: usize) -> Option<Self> {
        // SAFETY: all-zero bit pattern is valid for `u8`.
        unsafe { Self::zeroed_pod(len) }
    }
}

impl PageAlignedBuffer<i8> {
    #[must_use]
    pub fn zeroed_i8(len: usize) -> Option<Self> {
        // SAFETY: all-zero bit pattern is valid for `i8`.
        unsafe { Self::zeroed_pod(len) }
    }
}

impl PageAlignedBuffer<i32> {
    #[must_use]
    pub fn zeroed_i32(len: usize) -> Option<Self> {
        // SAFETY: all-zero bit pattern is valid for `i32`.
        unsafe { Self::zeroed_pod(len) }
    }
}

impl<T> Deref for PageAlignedBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> DerefMut for PageAlignedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> Drop for PageAlignedBuffer<T> {
    fn drop(&mut self) {
        // Release any cached zero-copy device handle strictly before freeing the pages.
        let _ = self.device_cache.take();
        // SAFETY: all `self.len` elements were initialized and are dropped once
        // before freeing `self.ptr` with the matching `self.layout`.
        unsafe {
            drop_in_place(slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len));
            dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout);
        }
    }
}

#[derive(Debug)]
enum ProverDigitStorage {
    Vec(Vec<i8>),
    PageAligned(PageAlignedBuffer<i8>),
}

impl ProverDigitStorage {
    fn as_slice(&self) -> &[i8] {
        match self {
            Self::Vec(v) => v,
            Self::PageAligned(buf) => buf,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [i8] {
        match self {
            Self::Vec(v) => v,
            Self::PageAligned(buf) => buf,
        }
    }

    const fn page_aligned_backing_bytes(&self) -> Option<usize> {
        match self {
            Self::Vec(_) => None,
            Self::PageAligned(buf) => Some(buf.backing_bytes()),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ProverDigitBlocks {
    digits: ProverDigitStorage,
    block_sizes: Vec<usize>,
    digit_stride: usize,
}

impl ProverDigitBlocks {
    pub(crate) fn zeroed(block_sizes: Vec<usize>, digit_stride: usize) -> Result<Self, AkitaError> {
        let total_planes = checked::sum(block_sizes.iter().copied())
            .ok_or_else(|| AkitaError::InvalidInput("digit block size overflow".to_string()))?;
        let total_digits = total_planes
            .checked_mul(digit_stride)
            .ok_or_else(|| AkitaError::InvalidInput("digit block length overflow".to_string()))?;
        let digits = (total_digits >= PAGE_ALIGN_BYTES)
            .then(|| PageAlignedBuffer::zeroed_i8(total_digits))
            .flatten()
            .map_or_else(
                || ProverDigitStorage::Vec(vec![0i8; total_digits]),
                ProverDigitStorage::PageAligned,
            );
        Ok(Self {
            digits,
            block_sizes,
            digit_stride,
        })
    }

    pub(crate) fn digit_stride(&self) -> usize {
        self.digit_stride
    }

    pub(crate) fn block_count(&self) -> usize {
        self.block_sizes.len()
    }

    pub(crate) fn total_planes(&self) -> usize {
        self.block_sizes.iter().sum()
    }

    pub(crate) fn block_sizes(&self) -> &[usize] {
        &self.block_sizes
    }

    pub(crate) const fn digits_page_aligned_bytes(&self) -> Option<usize> {
        self.digits.page_aligned_backing_bytes()
    }

    pub(crate) fn ensure_stride<const D: usize>(&self) -> Result<(), AkitaError> {
        if self.digit_stride != D {
            return Err(AkitaError::InvalidInput(format!(
                "digit blocks stride {} does not match requested D={D}",
                self.digit_stride
            )));
        }
        Ok(())
    }

    pub(crate) fn typed_planes<const D: usize>(&self) -> Result<&[[i8; D]], AkitaError> {
        self.ensure_stride::<D>()?;
        let digits = self.digits.as_slice();
        let (planes, remainder) = digits.as_chunks::<D>();
        if !remainder.is_empty() {
            return Err(AkitaError::InvalidSize {
                expected: digits.len() - remainder.len() + D,
                actual: digits.len(),
            });
        }
        Ok(planes)
    }

    pub(crate) fn split_typed_blocks_mut<const D: usize>(
        &mut self,
    ) -> Result<Vec<&mut [[i8; D]]>, AkitaError> {
        self.ensure_stride::<D>()?;
        let digits = self.digits.as_mut_slice();
        let digits_len = digits.len();
        let (mut tail, remainder) = digits.as_chunks_mut::<D>();
        if !remainder.is_empty() {
            return Err(AkitaError::InvalidSize {
                expected: digits_len - remainder.len() + D,
                actual: digits_len,
            });
        }
        let mut blocks = Vec::with_capacity(self.block_sizes.len());
        for &block_size in &self.block_sizes {
            let (head, rest) = tail
                .split_at_mut_checked(block_size)
                .ok_or_else(|| AkitaError::InvalidInput("digit block boundary overflow".into()))?;
            blocks.push(head);
            tail = rest;
        }
        if !tail.is_empty() {
            return Err(AkitaError::InvalidInput(
                "digit block sizes do not cover all planes".into(),
            ));
        }
        Ok(blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    struct DropFlag(Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn device_cache_is_dropped_on_as_mut_slice_and_drop() {
        let mut buf = PageAlignedBuffer::zeroed_u8(64).expect("page-aligned allocation");
        let mutated_flag = Arc::new(AtomicBool::new(false));
        buf.device_cache()
            .set(Box::new(DropFlag(Arc::clone(&mutated_flag))))
            .expect("empty cache");
        assert!(!mutated_flag.load(Ordering::SeqCst));

        buf.as_mut_slice()[0] = 7;
        assert!(mutated_flag.load(Ordering::SeqCst));
        assert!(buf.device_cache().get().is_none());

        let dropped_flag = Arc::new(AtomicBool::new(false));
        buf.device_cache()
            .set(Box::new(DropFlag(Arc::clone(&dropped_flag))))
            .expect("cache cleared by as_mut_slice");
        drop(buf);
        assert!(dropped_flag.load(Ordering::SeqCst));
    }
}

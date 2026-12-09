//! Prover-local page-aligned buffers for zero-copy device mapping.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::any::Any;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::{align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::ptr::{copy_nonoverlapping, drop_in_place, slice_from_raw_parts_mut, NonNull};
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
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

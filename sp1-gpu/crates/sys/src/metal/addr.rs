//! The address map (`docs/metal-port/PLAN.md` sections 3.0 and 3.4; item H1a).
//!
//! On Metal a **device pointer is a buffer's `gpuAddress`** plus an offset: it is valid inside
//! device structs and pointer tables, and pointer arithmetic on it works as on CUDA. Every buffer
//! the allocator hands out is a [`Region`] in two interval maps:
//! - by GPU address, which resolves any device pointer `[addr, addr + len)` to its buffer and
//!   offset (for copies, argument binding and the debug pointer checks of H1c/H1e);
//! - by CPU address (`contents()` of the shared buffer, or the caller's memory for registered
//!   host memory), which resolves host pointers of pinned and registered memory the same way.
//!
//! A lookup is one `range(..=addr).next_back()` under a read lock. The maps change only on
//! allocation, free and registration, never per element. A block in the allocator's cache is not
//! in the maps, so a pointer into freed memory does not resolve.

use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
};

use metal::Buffer;

/// What a region's memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionKind {
    /// Device memory (`cuda_malloc`, `cuda_malloc_async`): a shared `MTLBuffer` of the allocator.
    Device,
    /// Pinned host memory (`cuda_malloc_host`, `_huge`): a shared `MTLBuffer` whose `contents()`
    /// the caller got.
    Host,
    /// The caller's own host memory wrapped by `cuda_host_register` in a no-copy `MTLBuffer` over
    /// its pages.
    Registered,
}

/// One mapped allocation.
#[derive(Debug)]
pub struct Region {
    /// The buffer that holds it.
    pub buffer: Buffer,
    /// What it is.
    pub kind: RegionKind,
    /// The region's offset in `buffer`: non-zero for registered memory that does not start on a
    /// page, and for a device block carved out of an allocator arena chunk (R1, `alloc.rs`), at
    /// its offset in the chunk; zero otherwise.
    pub buffer_offset: u64,
    /// The GPU address of the region's first byte (`buffer.gpu_address() + buffer_offset`).
    pub gpu: u64,
    /// The CPU address of the region's first byte.
    pub cpu: usize,
    /// The bytes the caller asked for.
    pub len: u64,
    /// The bytes that are addressable from `gpu`: `len` rounded up to the allocator's size class
    /// (device memory), or `len` itself.
    pub capacity: u64,
}

/// A pointer resolved to the region that holds it.
#[derive(Clone, Debug)]
pub struct Resolved {
    /// The region.
    pub region: Arc<Region>,
    /// The pointer's offset in the region.
    pub offset: u64,
}

impl Resolved {
    /// The buffer to bind or copy with.
    pub fn buffer(&self) -> &Buffer {
        &self.region.buffer
    }

    /// The pointer's offset in [`Self::buffer`].
    pub fn buffer_offset(&self) -> u64 {
        self.region.buffer_offset + self.offset
    }

    /// The pointer as a GPU address.
    pub fn gpu(&self) -> u64 {
        self.region.gpu + self.offset
    }

    /// The pointer as a CPU address (every region is host-visible: all buffers are shared).
    pub fn cpu(&self) -> *mut u8 {
        (self.region.cpu + self.offset as usize) as *mut u8
    }

    /// The bytes from the pointer to the end of what the caller allocated (0 past it, inside the
    /// size-class rounding).
    pub fn remaining_len(&self) -> u64 {
        self.region.len.saturating_sub(self.offset)
    }

    /// The bytes from the pointer to the end of the addressable region.
    pub fn remaining_capacity(&self) -> u64 {
        self.region.capacity - self.offset
    }
}

#[derive(Default)]
struct Maps {
    by_gpu: BTreeMap<u64, Arc<Region>>,
    by_cpu: BTreeMap<usize, Arc<Region>>,
}

fn maps() -> &'static RwLock<Maps> {
    static MAPS: RwLock<Maps> =
        RwLock::new(Maps { by_gpu: BTreeMap::new(), by_cpu: BTreeMap::new() });
    &MAPS
}

fn find<K: Ord + Copy>(
    map: &BTreeMap<K, Arc<Region>>,
    key: K,
    offset: impl Fn(&Region) -> u64,
) -> Option<Resolved> {
    let (_, region) = map.range(..=key).next_back()?;
    let off = offset(region);
    (off < region.capacity).then(|| Resolved { region: region.clone(), offset: off })
}

/// The region holding the device pointer `addr`, if any.
pub fn resolve_device(addr: u64) -> Option<Resolved> {
    let maps = maps().read().unwrap_or_else(|e| e.into_inner());
    find(&maps.by_gpu, addr, |r| addr.wrapping_sub(r.gpu))
}

/// The region holding the host pointer `ptr` (pinned or registered memory, or the `contents()`
/// of a device buffer), if any.
pub fn resolve_host(ptr: usize) -> Option<Resolved> {
    let maps = maps().read().unwrap_or_else(|e| e.into_inner());
    find(&maps.by_cpu, ptr, |r| (ptr.wrapping_sub(r.cpu)) as u64)
}

/// The region holding `[addr, addr + len)` as device memory, if one holds all of it (within its
/// capacity).
pub fn resolve_device_range(addr: u64, len: u64) -> Option<Resolved> {
    resolve_device(addr).filter(|r| len <= r.remaining_capacity())
}

/// The number of mapped regions (by GPU address).
pub fn region_count() -> usize {
    maps().read().unwrap_or_else(|e| e.into_inner()).by_gpu.len()
}

/// Whether `[start, start + len)` overlaps a region of `map`, whose key is the region's start
/// (`start_of`).
fn overlaps<K: Ord + Copy>(
    map: &BTreeMap<K, Arc<Region>>,
    end_key: K,
    start: u64,
    start_of: impl Fn(&Region) -> u64,
) -> bool {
    // The last region that starts before the end of the new one must end at or before its start.
    map.range(..end_key).next_back().is_some_and(|(_, r)| start_of(r) + r.capacity > start)
}

/// Maps a region. It must overlap no mapped region, by GPU or by CPU address.
pub(crate) fn insert(region: Arc<Region>) {
    let mut maps = maps().write().unwrap_or_else(|e| e.into_inner());
    debug_assert!(
        !overlaps(&maps.by_gpu, region.gpu + region.capacity, region.gpu, |r| r.gpu)
            && !overlaps(
                &maps.by_cpu,
                region.cpu + region.capacity as usize,
                region.cpu as u64,
                |r| r.cpu as u64
            ),
        "Metal address map: {region:?} overlaps a mapped region"
    );
    maps.by_gpu.insert(region.gpu, region.clone());
    maps.by_cpu.insert(region.cpu, region);
}

/// Unmaps the region that starts at the GPU address `gpu`, and returns it.
pub(crate) fn remove(gpu: u64) -> Option<Arc<Region>> {
    let mut maps = maps().write().unwrap_or_else(|e| e.into_inner());
    let region = maps.by_gpu.remove(&gpu)?;
    maps.by_cpu.remove(&region.cpu);
    Some(region)
}

/// The region that starts exactly at the CPU address `cpu`, if any.
pub(crate) fn starting_at_host(cpu: usize) -> Option<Arc<Region>> {
    let maps = maps().read().unwrap_or_else(|e| e.into_inner());
    maps.by_cpu.get(&cpu).cloned()
}

/// Whether host memory `[cpu, cpu + len)` overlaps a mapped region's CPU range.
pub(crate) fn host_overlaps(cpu: usize, len: u64) -> bool {
    let maps = maps().read().unwrap_or_else(|e| e.into_inner());
    overlaps(&maps.by_cpu, cpu + len as usize, cpu as u64, |r| r.cpu as u64)
}

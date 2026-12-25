//! Selected-expert read-ahead. Keys identify immutable projections for this cache's lifetime.
//! Payload reservations include queued, loading and completed entries. Caller-held `Rc`s,
//! allocator overhead and metadata are outside that budget. No routing or prediction occurs.

use crate::linear::{ExpertBuffer, FreeSlabSlices, Linear, Packed, Slab};
use std::collections::HashMap;
use std::ffi::c_void;
use std::rc::Rc;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Copy, Clone, Default)]
pub struct ExpertStats {
    /// Successful gets after an entry's first delivery (not duplicate prefetches).
    pub hits: usize,
    /// Absent-key prefetches, including budget/empty bypasses; gets do not double count.
    pub misses: usize,
    /// Bytes in successfully completed range reads, including subsequently evicted data.
    pub bytes_read: usize,
    pub evictions: usize,
    /// Completed payloads owned by the cache, including unread worker results.
    pub resident_bytes: usize,
}

#[derive(Default)]
struct Shared {
    stopping: AtomicBool,
    bytes_read: AtomicUsize,
    resident: AtomicUsize,
}

#[derive(Debug)]
pub(crate) enum Payload {
    Host(Vec<u8>),
    Metal(ExpertBuffer),
}

impl Payload {
    pub(crate) fn packed(&self) -> Option<&Packed> {
        match self { Self::Host(_) => None, Self::Metal(buffer) => Some(buffer.packed()) }
    }
}

impl std::ops::Deref for Payload {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self { Self::Host(v) => v, Self::Metal(buffer) => buffer.bytes() }
    }
}

type Loaded = Result<Payload, String>;

struct Job {
    ranges: Vec<(usize, Range<usize>)>,
    bytes: usize,
    storage: Option<ExpertBuffer>,
    lane_bytes: usize,
    result: mpsc::Sender<Loaded>,
}

enum State {
    Pending(mpsc::Receiver<Loaded>),
    Ready(Rc<Payload>),
    Failed(String),
}

const LRU_NONE: u32 = u32::MAX;

/// Compact hot intrusive LRU metadata kept separate from cold `Entry` payloads
/// so per-token `touch` bursts stay L1/L2-resident without changing eviction order.
#[derive(Clone, Copy)]
struct LruNode {
    bytes: usize,
    prev: u32,
    next: u32,
    segment: u8,
    delivered: bool,
}

struct Entry {
    key: String,
    expert: usize,
    bytes: usize,
    slab_id: Option<usize>,
    state: State,
}

#[derive(Clone, Copy)]
struct Queue {
    head: u32,
    tail: u32,
    bytes: usize,
}

impl Default for Queue {
    fn default() -> Self {
        Self { head: LRU_NONE, tail: LRU_NONE, bytes: 0 }
    }
}

pub(crate) const MAX_RESIDENT_EXPERTS: usize = 512;

/// Byte-weighted segmented LRU: first-use entries are probationary; true reuse
/// protects entries from one-pass scans. Intrusive slot lists avoid hot-path scans.
pub(crate) struct ExpertCache {
    id: u64,
    key_generations: HashMap<String, u64>,
    index: HashMap<String, HashMap<usize, usize>>,
    ready_addrs: HashMap<String, Box<[(u64, u32); MAX_RESIDENT_EXPERTS]>>,
    ready_slots: HashMap<String, Box<[u32; MAX_RESIDENT_EXPERTS]>>,
    entries: Vec<Option<Entry>>,
    lru: Vec<LruNode>,
    free: Vec<usize>,
    queues: [Queue; 2],
    budget: usize,
    reserved: usize,
    file_count: usize,
    sender: Option<mpsc::SyncSender<Job>>,
    workers: Vec<JoinHandle<()>>,
    shared: Arc<Shared>,
    counters: ExpertStats,
    resume_at_hit: usize,
    slab_bytes: usize,
    slabs: Vec<Arc<Slab>>,
    slab_handles: Vec<*mut c_void>,
    slab_cursors: Vec<usize>,
    slab_live: Vec<usize>,
    free_slices: HashMap<usize, Vec<(usize, usize)>>,
    free_return: FreeSlabSlices,
    has_unslabbed: bool,
}

impl ExpertCache {
    pub(crate) fn new(files: Vec<File>, budget: usize) -> Result<Self, String> {
        let file_count = files.len();
        let chan_cap = if budget >= (256 << 20) { 1024 } else { 64 };
        let (sender, receiver) = mpsc::sync_channel::<Job>(chan_cap);
        let shared = Arc::new(Shared::default());
        let files = Arc::new(files);
        let receiver = Arc::new(Mutex::new(receiver));
        let n_workers = if budget >= (256 << 20) && file_count > 0 {
            thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(4, 10)
        } else if budget > 0 && file_count > 0 {
            4
        } else {
            1
        };
        let mut workers = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let worker_shared = shared.clone();
            let worker_files = files.clone();
            let worker_rx = receiver.clone();
            let handle = thread::Builder::new()
                .name(format!("expert-reader-{wi}"))
                .spawn(move || loop {
                    let mut job = {
                        let Ok(rx) = worker_rx.lock() else { break };
                        match rx.recv() {
                            Ok(job) => job,
                            Err(_) => break,
                        }
                    };
                    let result = read_job(&worker_files, &mut job, &worker_shared);
                    let resident = if result.is_ok() { job.bytes } else { 0 };
                    worker_shared.resident.fetch_add(resident, Ordering::Relaxed);
                    if job.result.send(result).is_err() {
                        worker_shared.resident.fetch_sub(resident, Ordering::Relaxed);
                    }
                })
                .map_err(|error| format!("spawn expert reader: {error}"))?;
            workers.push(handle);
        }
        let slab_bytes = if budget >= 16 << 30 { 256 << 20 }
            else if budget >= 256 << 20 { 128 << 20 }
            else if budget >= 64 << 20 { 64 << 20 }
            else { 0 };
        Ok(Self {
            id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            key_generations: HashMap::new(),
            index: HashMap::new(), ready_addrs: HashMap::new(), ready_slots: HashMap::new(),
            entries: Vec::new(), lru: Vec::new(), free: Vec::new(),
            queues: [Queue::default(), Queue::default()], budget, reserved: 0,
            file_count, sender: Some(sender), workers, shared,
            counters: ExpertStats::default(), resume_at_hit: 0,
            slab_bytes, slabs: Vec::new(), slab_handles: Vec::new(),
            slab_cursors: Vec::new(), slab_live: Vec::new(),
            free_slices: HashMap::new(), free_return: Arc::new(Mutex::new(Vec::new())),
            has_unslabbed: false,
        })
    }

    fn drain_returned(&mut self) {
        if let Ok(mut returned) = self.free_return.lock() {
            for (slab_id, off, len) in returned.drain(..) {
                self.free_slices.entry(len).or_default().push((slab_id, off));
                if let Some(live) = self.slab_live.get_mut(slab_id) {
                    *live = live.saturating_sub(1);
                }
            }
        }
    }

    fn reset_empty_slab(&mut self, sid: usize) {
        for slices in self.free_slices.values_mut() {
            slices.retain(|&(s, _)| s != sid);
        }
        self.slab_cursors[sid] = 0;
    }

    fn alloc_slab_slice(&mut self, gpu: &Linear, bytes: usize) -> (Option<ExpertBuffer>, bool) {
        if self.slab_bytes == 0 || bytes > self.slab_bytes || !bytes.is_multiple_of(256) {
            return (None, false);
        }
        self.drain_returned();
        if let Some((slab_id, offset)) = self.free_slices.get_mut(&bytes).and_then(Vec::pop) {
            self.slab_live[slab_id] += 1;
            return (
                Some(ExpertBuffer::from_slab(
                    self.slabs[slab_id].clone(), slab_id, offset, bytes, self.free_return.clone(),
                )),
                false,
            );
        }
        for sid in (0..self.slabs.len()).rev() {
            if self.slab_cursors[sid].checked_add(bytes).is_some_and(|end| end <= self.slabs[sid].bytes) {
                let offset = self.slab_cursors[sid];
                self.slab_cursors[sid] += bytes;
                self.slab_live[sid] += 1;
                return (
                    Some(ExpertBuffer::from_slab(
                        self.slabs[sid].clone(), sid, offset, bytes, self.free_return.clone(),
                    )),
                    false,
                );
            }
        }
        for sid in 0..self.slabs.len() {
            if self.slab_live[sid] == 0 && bytes <= self.slabs[sid].bytes {
                self.reset_empty_slab(sid);
                self.slab_cursors[sid] = bytes;
                self.slab_live[sid] = 1;
                return (
                    Some(ExpertBuffer::from_slab(
                        self.slabs[sid].clone(), sid, 0, bytes, self.free_return.clone(),
                    )),
                    false,
                );
            }
        }
        let per_slab = (self.slab_bytes / bytes).max(1);
        let usable_per_slab = per_slab.saturating_mul(bytes).max(1);
        let max_slabs = self.budget.div_ceil(usable_per_slab).saturating_add(2);
        if self.slabs.len() >= max_slabs {
            return (None, false);
        }
        let Some(slab) = gpu.alloc_slab(self.slab_bytes) else {
            return (None, true);
        };
        let slab_id = self.slabs.len();
        self.slab_handles.push(slab.handle_ptr());
        self.slabs.push(slab.clone());
        self.slab_cursors.push(bytes);
        self.slab_live.push(1);
        (
            Some(ExpertBuffer::from_slab(slab, slab_id, 0, bytes, self.free_return.clone())),
            false,
        )
    }

    /// Reclaim one full slab belonging to the coldest LRU entries so mixed plane
    /// sizes (e.g. 3-bit/2-bit routed experts alongside MXFP4 MTP experts) can
    /// always carve slab slices under a full cache budget without unslabbed fallback.
    fn reclaim_slab_for(&mut self, avoid_key: &str, bytes: usize) -> Result<Option<ExpertBuffer>, String> {
        let mut tried = Vec::new();
        for pass in 0..2 {
            let mut candidate: Option<usize> = None;
            'scan: for seg in 0..2 {
                let mut cur = self.queues[seg].head;
                while cur != LRU_NONE {
                    let slot = cur as usize;
                    cur = self.lru[slot].next;
                    let Some(entry) = self.entries[slot].as_ref() else { continue };
                    let Some(sid) = entry.slab_id else { continue };
                    if bytes > self.slabs[sid].bytes || tried.contains(&sid) {
                        continue;
                    }
                    if pass == 0 {
                        let has_avoid = self.entries.iter().any(|e| {
                            e.as_ref().is_some_and(|e| e.slab_id == Some(sid) && e.key == avoid_key)
                        });
                        if has_avoid {
                            continue;
                        }
                    }
                    candidate = Some(sid);
                    break 'scan;
                }
            }
            let Some(victim_sid) = candidate else { continue };
            tried.push(victim_sid);
            let slots: Vec<usize> = self.entries.iter().enumerate()
                .filter_map(|(s, e)| e.as_ref().is_some_and(|e| e.slab_id == Some(victim_sid)).then_some(s))
                .collect();
            for s in slots {
                let res = self.resolve(s);
                let _old = self.remove(s);
                self.counters.evictions += 1;
                res?;
            }
            self.drain_returned();
            if self.slab_live[victim_sid] == 0 {
                self.reset_empty_slab(victim_sid);
                self.slab_cursors[victim_sid] = bytes;
                self.slab_live[victim_sid] = 1;
                return Ok(Some(ExpertBuffer::from_slab(
                    self.slabs[victim_sid].clone(), victim_sid, 0, bytes, self.free_return.clone(),
                )));
            }
        }
        Ok(None)
    }

    pub(crate) fn preflight_slab(&mut self, gpu: &Linear) -> Result<(), String> {
        if self.slab_bytes == 0 {
            return Err("expert cache budget is below the 64 MiB minimum required for slabbed GPU execution".into());
        }
        if self.has_unslabbed {
            return Err("expert cache fell back to unslabbed storage".into());
        }
        if !self.slabs.is_empty() {
            return Ok(());
        }
        if let Some(slab) = gpu.alloc_slab(self.slab_bytes) {
            self.slab_handles.push(slab.handle_ptr());
            self.slabs.push(slab);
            self.slab_cursors.push(0);
            self.slab_live.push(0);
            return Ok(());
        }
        if self.slab_bytes > (64 << 20) {
            if let Some(slab) = gpu.alloc_slab(64 << 20) {
                self.slab_bytes = 64 << 20;
                self.slab_handles.push(slab.handle_ptr());
                self.slabs.push(slab);
                self.slab_cursors.push(0);
                self.slab_live.push(0);
                return Ok(());
            }
        }
        Err(format!(
            "failed to allocate initial {} MiB Metal expert cache slab — lower --expert-cache-mib or close other GPU-heavy apps",
            self.slab_bytes >> 20
        ))
    }

    pub(crate) fn uses_slabs(&self) -> bool {
        self.slab_bytes != 0 && !self.has_unslabbed && !self.slab_handles.is_empty()
    }

    pub(crate) fn slab_enabled(&self) -> bool {
        self.slab_bytes != 0 && !self.has_unslabbed
    }

    pub(crate) fn budget(&self) -> usize {
        self.budget
    }

    pub(crate) fn slab_handles(&self) -> &[*mut c_void] {
        if self.uses_slabs() { &self.slab_handles } else { &[] }
    }

    pub(crate) fn id(&self) -> u64 { self.id }
    pub(crate) fn key_generation(&self, key: &str) -> u64 {
        self.key_generations.get(key).copied().unwrap_or(0)
    }

    /// Promote an already-resident expert plane into the protected SLRU segment
    /// (respecting the protected budget cap) without inflating hit counters.
    pub(crate) fn promote_hot(&mut self, key: &str, expert: usize) {
        let Some(slot) = self.lookup(key, expert) else { return };
        if !matches!(self.entries[slot].as_ref().map(|e| &e.state), Some(State::Ready(_))) {
            return;
        }
        if self.lru[slot].segment == 1 {
            return;
        }
        self.unlink(slot);
        self.lru[slot].delivered = true;
        self.lru[slot].segment = 1;
        self.append(slot);
        let target = self.budget - self.budget / 4;
        while self.queues[1].bytes > target && self.queues[1].head != self.queues[1].tail {
            let demoted = self.queues[1].head as usize;
            self.unlink(demoted);
            self.lru[demoted].segment = 0;
            self.append(demoted);
        }
    }

    pub(crate) fn ready_addrs(&self, key: &str) -> Option<&[(u64, u32); MAX_RESIDENT_EXPERTS]> {
        self.ready_addrs.get(key).map(|b| &**b)
    }

    pub(crate) fn ready_slots(&self, key: &str) -> Option<&[u32; MAX_RESIDENT_EXPERTS]> {
        self.ready_slots.get(key).map(|b| &**b)
    }

    /// Schedule only this selected expert. May wait for queue space or a pending
    /// eviction; its reservation is never released while its worker still allocates.
    /// Existing keys are immutable: repeated prefetches retain their original ranges.
    pub(crate) fn schedule(
        &mut self, key: &str, expert: usize, ranges: Vec<(usize, Range<usize>)>, gpu: Option<(&Linear, bool)>,
    ) -> Result<(), String> {
        if self.lookup(key, expert).is_some() {
            return Ok(());
        }
        let mut bytes = 0usize;
        for (file, range) in &ranges {
            if *file >= self.file_count {
                return Err(format!("expert range references missing file {file}"));
            }
            let len = range.end.checked_sub(range.start)
                .ok_or_else(|| "reversed expert range".to_string())?;
            u64::try_from(range.start).map_err(|_| "expert offset exceeds u64".to_string())?;
            bytes = bytes.checked_add(len).ok_or_else(|| "expert byte count overflow".to_string())?;
        }
        self.counters.misses += 1;
        // Empty entries would allow unbounded metadata with no byte charge.
        if bytes == 0 || bytes > self.budget {
            return Ok(());
        }
        // Direct binding is possible only when the concatenated ranges need
        // no internal padding. Supports both 3-range affine (w, s, b) and
        // 2-range MXFP4 (w, s) planes. Tiny or irregular planes keep host staging.
        let direct = match ranges.as_slice() {
            [(_, w), (_, s), (_, b)] if bytes >= 16384 && s.len() == b.len()
                && w.len().is_multiple_of(256) && s.len().is_multiple_of(256) =>
                gpu.map(|(gpu, lanes)| (gpu, w.len(), s.len(), lanes, true)),
            [(_, w), (_, s)] if bytes >= 16384
                && w.len().is_multiple_of(256) && s.len().is_multiple_of(256) =>
                gpu.map(|(gpu, _)| (gpu, w.len(), s.len(), false, false)),
            _ => None,
        };
        let mut storage = None;
        while self.reserved > self.budget - bytes {
            let victim = if self.queues[0].head != LRU_NONE { self.queues[0].head } else { self.queues[1].head } as usize;
            let result = self.resolve(victim);
            let old = self.remove(victim);
            if direct.is_some() && storage.is_none() {
                if let Some(Payload::Metal(buffer)) = old.filter(|payload| payload.len() == bytes) {
                    storage = Some(buffer);
                }
            }
            self.counters.evictions += 1;
            // Don't build indirect tables while the cache is churning. Allow
            // them again after a run of reuse, not after a wall-clock delay.
            self.resume_at_hit = self.counters.hits.saturating_add(128);
            result?;
        }
        let mut os_alloc_failed = false;
        let mut storage = match storage {
            Some(buf) => Some(buf),
            None => match direct {
                Some((gpu, _, _, _, _)) => {
                    let (buf, failed) = self.alloc_slab_slice(gpu, bytes);
                    os_alloc_failed = failed;
                    buf
                }
                None => None,
            },
        };
        // If slab allocation failed because either (a) GPU wired memory hit an OS cap
        // or (b) all slabs within budget are already partitioned into different plane
        // sizes (e.g. 3-bit routed experts vs MXFP4 MTP experts), reclaim one coldest
        // slab cleanly instead of evicting the entire cache or falling back unslabbed.
        if storage.is_none()
            && direct.is_some()
            && self.slab_bytes > 0
            && bytes <= self.slab_bytes
            && bytes.is_multiple_of(256)
            && !self.slabs.is_empty()
        {
            if os_alloc_failed {
                let slab_cap = self.slabs.len().saturating_mul(self.slab_bytes);
                if self.budget > slab_cap {
                    self.budget = slab_cap;
                }
            }
            storage = self.reclaim_slab_for(key, bytes)?;
        }
        let storage = storage.or_else(|| direct.and_then(|(gpu, w, p, _, has_bias)| {
            if !has_bias { return None; }
            let buf = gpu.expert_storage(w, p)?;
            if !buf.is_slabbed() { self.has_unslabbed = true; }
            Some(buf)
        }));
        let slab_id = storage.as_ref().and_then(ExpertBuffer::slab_id);
        let lane_bytes = direct.map_or(0, |(_, w, _, lanes, _)| if lanes { w } else { 0 });
        let (result, receiver) = mpsc::channel();
        let slot = self.free.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.lru.push(LruNode { bytes: 0, prev: LRU_NONE, next: LRU_NONE, segment: 0, delivered: false });
            self.entries.len() - 1
        });
        self.entries[slot] = Some(Entry {
            key: key.to_owned(), expert, bytes, slab_id, state: State::Pending(receiver),
        });
        self.lru[slot] = LruNode { bytes, prev: LRU_NONE, next: LRU_NONE, segment: 0, delivered: false };
        self.index.entry(key.to_owned()).or_default().insert(expert, slot);
        self.reserved += bytes;
        self.append(slot);
        if self.sender.as_ref().unwrap().send(Job { ranges, bytes, storage, lane_bytes, result }).is_err() {
            self.remove(slot);
            return Err("expert reader stopped before scheduling".into());
        }
        Ok(())
    }

    pub(crate) fn get(&mut self, key: &str, expert: usize) -> Result<Option<Rc<Payload>>, String> {
        let Some(slot) = self.lookup(key, expert) else { return Ok(None) };
        if let Err(error) = self.resolve(slot) {
            self.remove(slot);
            return Err(error);
        }
        self.touch(slot);
        let State::Ready(data) = &self.entries[slot].as_ref().unwrap().state else { unreachable!() };
        Ok(Some(data.clone()))
    }

    /// Scan-resistant resolve/get for large prefill passes:
    /// - Fills the protected SLRU segment (`queues[1]`) up to `target = 3/4 * budget`
    ///   without overshooting, pinning the first `~75%` of layers so repeated large
    ///   prefills hit them at 100% instead of thrashing the whole cache in FIFO order.
    /// - Once `queues[1]` is full, cold scan entries stay in the `25%` probationary
    ///   ring (`queues[0]`) without demoting protected layers.
    pub(crate) fn get_scan(&mut self, key: &str, expert: usize) -> Result<Option<Rc<Payload>>, String> {
        let Some(slot) = self.lookup(key, expert) else { return Ok(None) };
        if let Err(error) = self.resolve(slot) {
            self.remove(slot);
            return Err(error);
        }
        self.touch_scan(slot);
        let State::Ready(data) = &self.entries[slot].as_ref().unwrap().state else { unreachable!() };
        Ok(Some(data.clone()))
    }

    /// Fast path when the caller holds a generation-matched `[gate, up, down]` slot table,
    /// avoiding repeated per-layer `HashMap<String, _>` lookups and stack copies while
    /// preserving exact LRU order.
    pub(crate) fn touch_selected_slots(&mut self, slot_map: &[[u32; 3]; 256], ids: &[u32]) -> Result<(), String> {
        let mut seen = [0u64; 4];
        let mut slots = [[0u32; 3]; 16];
        let mut count = 0usize;
        let mut overflow = false;
        for &id in ids {
            let id = id as usize;
            if id >= 256 { return Err("invalid resident expert ID".into()); }
            let word = &mut seen[id >> 6];
            let bit = 1u64 << (id & 63);
            if (*word & bit) != 0 { continue; }
            *word |= bit;
            let triple = slot_map[id];
            if triple[0] == u32::MAX || triple[1] == u32::MAX || triple[2] == u32::MAX {
                return Err("missing resident expert plane".into());
            }
            if count < slots.len() {
                slots[count] = triple;
                count += 1;
            } else {
                overflow = true;
            }
        }
        if !overflow {
            for &[s0, s1, s2] in &slots[..count] {
                self.touch(s0 as usize);
                self.touch(s1 as usize);
                self.touch(s2 as usize);
            }
            return Ok(());
        }
        seen = [0u64; 4];
        for &id in ids {
            let id = id as usize;
            let word = &mut seen[id >> 6];
            let bit = 1u64 << (id & 63);
            if (*word & bit) != 0 { continue; }
            *word |= bit;
            let [s0, s1, s2] = slot_map[id];
            self.touch(s0 as usize);
            self.touch(s1 as usize);
            self.touch(s2 as usize);
        }
        Ok(())
    }

    // A completed resident submission used only published triples. Resolve
    // the three layer names once and validate the batch before touching LRU
    // order. No read, wait or payload clone is needed for these hits.
    pub(crate) fn touch_selected(&mut self, names: &[String; 3], ids: &[u32]) -> Result<(), String> {
        let fast = names.each_ref().map(|name| self.ready_slots.get(name).map(|b| &**b));
        let mut seen = [false; 256];
        let mut slots = [[0; 3]; 256];
        let mut count = 0;
        if let [Some(p0), Some(p1), Some(p2)] = fast {
            for &id in ids {
                let id = id as usize;
                let used = seen.get_mut(id).ok_or("invalid resident expert ID")?;
                if std::mem::replace(used, true) { continue; }
                let (s0, s1, s2) = (p0[id], p1[id], p2[id]);
                if s0 == u32::MAX || s1 == u32::MAX || s2 == u32::MAX {
                    return Err("missing resident expert plane".into());
                }
                slots[count] = [s0 as usize, s1 as usize, s2 as usize];
                count += 1;
            }
        } else {
            let planes = names.each_ref().map(|name| self.index.get(name));
            for &id in ids {
                let id = id as usize;
                let used = seen.get_mut(id).ok_or("invalid resident expert ID")?;
                if std::mem::replace(used, true) { continue; }
                for (dest, plane) in slots[count].iter_mut().zip(planes) {
                    *dest = *plane.and_then(|index| index.get(&id)).ok_or("missing resident expert plane")?;
                    if !matches!(self.entries[*dest].as_ref().unwrap().state, State::Ready(_)) {
                        return Err("unpublished resident expert plane".into());
                    }
                }
                count += 1;
            }
        }
        for &slot in slots[..count].as_flattened() { self.touch(slot); }
        Ok(())
    }

    /// Touch LRU entries for a completed 2-plane (e.g. w1/w2) resident MoE layer
    /// supporting up to `MAX_RESIDENT_EXPERTS` (512) experts.
    pub(crate) fn touch_selected_2(&mut self, names: &[String; 2], ids: &[u32]) -> Result<(), String> {
        let fast = names.each_ref().map(|name| self.ready_slots.get(name).map(|b| &**b));
        let mut seen = [0u64; 8];
        let mut slots = Vec::with_capacity(ids.len().min(64));
        if let [Some(p0), Some(p1)] = fast {
            for &id in ids {
                let id = id as usize;
                if id >= MAX_RESIDENT_EXPERTS { return Err("invalid resident expert ID".into()); }
                let word = &mut seen[id >> 6];
                let bit = 1u64 << (id & 63);
                if (*word & bit) != 0 { continue; }
                *word |= bit;
                let (s0, s1) = (p0[id], p1[id]);
                if s0 == u32::MAX || s1 == u32::MAX {
                    return Err("missing resident expert plane".into());
                }
                slots.push([s0 as usize, s1 as usize]);
            }
        } else {
            let planes = names.each_ref().map(|name| self.index.get(name));
            for &id in ids {
                let id = id as usize;
                if id >= MAX_RESIDENT_EXPERTS { return Err("invalid resident expert ID".into()); }
                let word = &mut seen[id >> 6];
                let bit = 1u64 << (id & 63);
                if (*word & bit) != 0 { continue; }
                *word |= bit;
                let mut pair = [0usize; 2];
                for (dest, plane) in pair.iter_mut().zip(planes) {
                    *dest = *plane.and_then(|index| index.get(&id)).ok_or("missing resident expert plane")?;
                    if !matches!(self.entries[*dest].as_ref().unwrap().state, State::Ready(_)) {
                        return Err("unpublished resident expert plane".into());
                    }
                }
                slots.push(pair);
            }
        }
        for [s0, s1] in slots {
            self.touch(s0);
            self.touch(s1);
        }
        Ok(())
    }

    #[inline]
    fn touch(&mut self, slot: usize) {
        let node = self.lru[slot];
        if node.delivered && node.segment == 1 {
            self.counters.hits += 1;
            let slot_u32 = slot as u32;
            let tail = self.queues[1].tail;
            if tail == slot_u32 { return; }
            let (prev, next) = (node.prev, node.next);
            if prev != LRU_NONE { self.lru[prev as usize].next = next; }
            else { self.queues[1].head = next; }
            if next != LRU_NONE { self.lru[next as usize].prev = prev; }
            self.lru[tail as usize].next = slot_u32;
            self.lru[slot].prev = tail;
            self.lru[slot].next = LRU_NONE;
            self.queues[1].tail = slot_u32;
            return;
        }
        self.unlink(slot);
        let entry = &mut self.lru[slot];
        if entry.delivered {
            self.counters.hits += 1;
            entry.segment = 1;
        }
        entry.delivered = true;
        self.append(slot);
        // Leave roughly a quarter for probation, but do not penalize a single
        // large reused projection solely because it exceeds the protected target.
        let target = self.budget - self.budget / 4;
        while self.queues[1].bytes > target && self.queues[1].head != self.queues[1].tail {
            let demoted = self.queues[1].head as usize;
            self.unlink(demoted);
            self.lru[demoted].segment = 0;
            self.append(demoted);
        }
    }

    #[inline]
    fn touch_scan(&mut self, slot: usize) {
        let node = self.lru[slot];
        if node.delivered {
            self.counters.hits += 1;
        }
        if node.segment == 1 {
            self.lru[slot].delivered = true;
            let slot_u32 = slot as u32;
            let tail = self.queues[1].tail;
            if tail == slot_u32 { return; }
            let (prev, next) = (node.prev, node.next);
            if prev != LRU_NONE { self.lru[prev as usize].next = next; }
            else { self.queues[1].head = next; }
            if next != LRU_NONE { self.lru[next as usize].prev = prev; }
            self.lru[tail as usize].next = slot_u32;
            self.lru[slot].prev = tail;
            self.lru[slot].next = LRU_NONE;
            self.queues[1].tail = slot_u32;
            return;
        }
        let target = self.budget - self.budget / 4;
        self.unlink(slot);
        self.lru[slot].delivered = true;
        if self.queues[1].bytes.saturating_add(node.bytes) <= target {
            self.lru[slot].segment = 1;
        }
        self.append(slot);
    }

    pub(crate) fn stats(&self) -> ExpertStats {
        ExpertStats {
            bytes_read: self.shared.bytes_read.load(Ordering::Relaxed),
            resident_bytes: self.shared.resident.load(Ordering::Relaxed),
            ..self.counters
        }
    }

    pub(crate) fn stable(&self) -> bool {
        self.uses_slabs() || self.counters.hits >= self.resume_at_hit
    }

    /// Clear transient prefill eviction backoff once batched prefill finishes so
    /// immediate post-prefill decode can use indirect GPU routing without waiting
    /// for 128 fallback hits.
    pub(crate) fn clear_eviction_backoff(&mut self) {
        self.resume_at_hit = self.counters.hits;
    }

    pub(crate) fn contains(&self, key: &str, expert: usize) -> bool {
        self.lookup(key, expert).is_some()
    }

    // Enumerate only published Metal allocations. No scheduling, LRU touches
    // or waits for unfinished jobs. The borrow locks out eviction until the
    // synchronous command completes and the selected IDs are known.
    pub(crate) fn ready(&self, key: &str) -> impl Iterator<Item = (usize, &Packed)> {
        self.index.get(key).into_iter().flatten().filter_map(|(&id, &slot)| {
            let State::Ready(data) = &self.entries[slot].as_ref()?.state else { return None };
            Some((id, data.packed()?))
        })
    }

    fn lookup(&self, key: &str, expert: usize) -> Option<usize> {
        self.index.get(key)?.get(&expert).copied()
    }

    fn resolve(&mut self, slot: usize) -> Result<(), String> {
        let entry = self.entries[slot].as_mut().unwrap();
        if let State::Pending(receiver) = &entry.state {
            let result = receiver.recv().unwrap_or_else(|_| Err("expert reader disconnected".into()));
            entry.state = match result {
                Ok(data) => {
                    if entry.expert < MAX_RESIDENT_EXPERTS {
                        self.ready_slots
                            .entry(entry.key.clone())
                            .or_insert_with(|| Box::new([u32::MAX; MAX_RESIDENT_EXPERTS]))[entry.expert] = slot as u32;
                        if let Some(p) = data.packed() {
                            if p.gpu_addr != 0 {
                                self.ready_addrs
                                    .entry(entry.key.clone())
                                    .or_insert_with(|| Box::new([(0, 0); MAX_RESIDENT_EXPERTS]))[entry.expert] =
                                    (p.gpu_addr, p.bytes as u32);
                            }
                        }
                    }
                    let kg = self.key_generations.entry(entry.key.clone()).or_insert(0);
                    *kg = kg.wrapping_add(1);
                    State::Ready(Rc::new(data))
                }
                Err(error) => State::Failed(error),
            };
        }
        match &entry.state {
            State::Failed(error) => Err(format!("expert {}[{}]: {error}", entry.key, entry.expert)),
            _ => Ok(()),
        }
    }

    #[inline]
    fn unlink(&mut self, slot: usize) {
        let node = self.lru[slot];
        let (prev, next, segment, bytes) = (node.prev, node.next, node.segment as usize, node.bytes);
        let queue = &mut self.queues[segment];
        if prev != LRU_NONE { self.lru[prev as usize].next = next; }
        else { queue.head = next; }
        if next != LRU_NONE { self.lru[next as usize].prev = prev; }
        else { queue.tail = prev; }
        queue.bytes -= bytes;
    }

    #[inline]
    fn append(&mut self, slot: usize) {
        let slot_u32 = slot as u32;
        let segment = self.lru[slot].segment as usize;
        let bytes = self.lru[slot].bytes;
        let queue = &mut self.queues[segment];
        let tail = queue.tail;
        self.lru[slot].prev = tail;
        self.lru[slot].next = LRU_NONE;
        queue.bytes += bytes;
        if tail != LRU_NONE { self.lru[tail as usize].next = slot_u32; }
        else { queue.head = slot_u32; }
        queue.tail = slot_u32;
    }

    // Pending entries must be resolved first, except when sending the job failed.
    fn remove(&mut self, slot: usize) -> Option<Payload> {
        self.unlink(slot);
        let entry = self.entries[slot].take().unwrap();
        self.reserved -= entry.bytes;
        if matches!(entry.state, State::Ready(_)) {
            self.shared.resident.fetch_sub(entry.bytes, Ordering::Relaxed);
        }
        if entry.expert < MAX_RESIDENT_EXPERTS {
            if let Some(table) = self.ready_addrs.get_mut(&entry.key) {
                table[entry.expert] = (0, 0);
            }
            if let Some(table) = self.ready_slots.get_mut(&entry.key) {
                table[entry.expert] = u32::MAX;
            }
        }
        let kg = self.key_generations.entry(entry.key.clone()).or_insert(0);
        *kg = kg.wrapping_add(1);
        let experts = self.index.get_mut(&entry.key).unwrap();
        experts.remove(&entry.expert);
        if experts.is_empty() {
            self.index.remove(&entry.key);
            self.ready_addrs.remove(&entry.key);
            self.ready_slots.remove(&entry.key);
        }
        self.free.push(slot);
        // Never overwrite storage still in use by a prepared projection.
        if let State::Ready(data) = entry.state { Rc::into_inner(data) } else { None }
    }
}

fn read_job(files: &[File], job: &mut Job, shared: &Shared) -> Loaded {
    if shared.stopping.load(Ordering::Relaxed) {
        return Err("expert reader shutting down".into());
    }
    let mut payload = if let Some(buffer) = job.storage.take() {
        Payload::Metal(buffer)
    } else {
        let mut data = Vec::new();
        data.try_reserve_exact(job.bytes).map_err(|error| format!("allocate expert payload: {error}"))?;
        data.resize(job.bytes, 0);
        Payload::Host(data)
    };
    let data = match &mut payload {
        Payload::Host(v) => v.as_mut_slice(),
        Payload::Metal(buffer) => buffer.bytes_mut(),
    };
    let mut cursor = 0;
    for (file, range) in &job.ranges {
        if shared.stopping.load(Ordering::Relaxed) {
            return Err("expert reader shutting down".into());
        }
        let len = range.end - range.start;
        files[*file].read_exact_at(&mut data[cursor..cursor + len], range.start as u64)
            .map_err(|error| format!("read file {file} at {} ({len} bytes): {error}", range.start))?;
        shared.bytes_read.fetch_add(len, Ordering::Relaxed);
        cursor += len;
    }
    if job.lane_bytes != 0 {
        if let Payload::Metal(buffer) = &mut payload { buffer.pack_lanes(job.lane_bytes); }
    }
    Ok(payload)
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        self.shared.stopping.store(true, Ordering::Relaxed);
        self.sender.take();
        for worker in self.workers.drain(..) {
            // Pending demand observes disconnect on worker panic. Drop must not
            // panic during unwinding; joining still guarantees no detached worker.
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

    fn input(bytes: &[u8]) -> File {
        let path = std::env::temp_dir().join(format!(
            "emlx-expert-test-{}-{}",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .read(true).write(true).create_new(true).open(&path).unwrap();
        // Unix descriptors remain usable after unlink; never leave test data behind.
        std::fs::remove_file(path).unwrap();
        file.write_all(bytes).unwrap();
        file
    }

    impl ExpertCache {
        fn prefetch(&mut self, key: &str, expert: usize, ranges: Vec<(usize, Range<usize>)>) -> Result<(), String> {
            self.schedule(key, expert, ranges, None)
        }
    }

    fn fetch(cache: &mut ExpertCache, expert: usize) -> Rc<Payload> {
        cache.prefetch("p", expert, vec![(0, expert..expert + 1)]).unwrap();
        cache.get("p", expert).unwrap().unwrap()
    }

    #[test]
    fn concatenates_selected_ranges_and_counts_only_true_reuse() {
        let mut cache = ExpertCache::new(vec![input(b"weights"), input(b"SCALEbias")], 64).unwrap();
        cache.prefetch("layer", 7, vec![(0, 1..4), (1, 0..5), (1, 5..9)]).unwrap();
        cache.prefetch("layer", 7, vec![(0, 1..4), (1, 0..5), (1, 5..9)]).unwrap();
        let first = cache.get("layer", 7).unwrap().unwrap();
        assert_eq!(&**first, b"eigSCALEbias");
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 1);
        let second = cache.get("layer", 7).unwrap().unwrap();
        assert!(Rc::ptr_eq(&first, &second));
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().bytes_read, 12);
        assert_eq!(cache.stats().resident_bytes, 12);
        assert!(cache.get("layer", 8).unwrap().is_none());
        assert!(cache.get("other", 7).unwrap().is_none());
    }

    #[test]
    fn resident_hits_match_ordered_gets_through_demotion_and_eviction() {
        let names = ["gate", "up", "down"].map(str::to_owned);
        let make = || {
            let mut cache = ExpertCache::new(vec![input(b"abcdefghijklmnop")], 12).unwrap();
            for id in 0..4 {
                for name in &names {
                    cache.prefetch(name, id, vec![(0, id..id + 1)]).unwrap();
                    cache.get(name, id).unwrap().unwrap();
                }
            }
            cache
        };
        let (mut reference, mut resident) = (make(), make());
        for id in [2, 0, 3, 1] {
            for name in &names { reference.get(name, id).unwrap().unwrap(); }
        }
        resident.touch_selected(&names, &[2, 0, 2, 3, 1, 0]).unwrap();
        assert_eq!(resident.stats().hits, reference.stats().hits);
        assert_eq!(resident.stats().bytes_read, 12);
        for id in 4..16 {
            fetch(&mut resident, id);
            fetch(&mut reference, id);
            assert_eq!(resident.index, reference.index);
            assert_eq!(resident.stats().evictions, reference.stats().evictions);
        }
        assert!(resident.touch_selected(&names, &[256]).is_err());
        assert!(resident.touch_selected(&names, &[200]).is_err());
    }

    #[test]
    fn resident_routing_backs_off_until_cache_hits_recover_after_eviction() {
        let mut cache = ExpertCache::new(vec![input(b"abcd")], 2).unwrap();
        fetch(&mut cache, 0);
        fetch(&mut cache, 1);
        assert!(cache.stable());
        fetch(&mut cache, 2);
        assert!(!cache.stable());
        for _ in 0..256 { fetch(&mut cache, 2); }
        assert!(cache.stable());
    }

    #[test]
    fn evicts_lru_and_preserves_returned_references() {
        let mut cache = ExpertCache::new(vec![input(b"abcd")], 2).unwrap();
        let first = fetch(&mut cache, 0);
        fetch(&mut cache, 1);
        fetch(&mut cache, 2);
        assert!(cache.get("p", 0).unwrap().is_none());
        assert_eq!(&**first, b"a");
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().resident_bytes, 2);
    }

    #[test]
    fn selected_affine_planes_keep_sequential_uint4_without_touching_parameters() {
        let gpu = Linear::new().unwrap();
        let weights = 16384;
        let bytes: Vec<u8> = (0..weights + 2048).map(|i| (i * 43 + i / 7) as u8).collect();
        let mut cache = ExpertCache::new(vec![input(&bytes)], bytes.len()).unwrap();
        let ranges = vec![(0, 0..weights), (0, weights..weights + 1024), (0, weights + 1024..bytes.len())];
        cache.schedule("p", 0, ranges, Some((&gpu, true))).unwrap();
        let plane = cache.get("p", 0).unwrap().unwrap();
        assert!(plane.packed().is_some());
        // Native sequential uint4 layout preserves SafeTensors nibble order verbatim for
        // zero-repack expert loads and direct Metal 4.1 hardware uint4b NAX compatibility.
        assert_eq!(&plane[..weights], &bytes[..weights]);
        assert_eq!(&plane[weights..], &bytes[weights..]);
        assert_eq!(cache.stats().bytes_read, bytes.len());
    }

    #[test]
    fn recycles_metal_only_when_no_projection_holds_the_evicted_plane() {
        let gpu = Linear::new().unwrap();
        let plane = 18432;
        let file = input(&[vec![1; plane], vec![2; plane], vec![3; plane]].concat());
        let mut cache = ExpertCache::new(vec![file], plane).unwrap();
        let mut load = |i| {
            let start = i * plane;
            let cuts = [start, start + 16384, start + 17408, start + plane];
            let ranges = cuts.windows(2).map(|pair| (0, pair[0]..pair[1])).collect();
            cache.schedule("p", i, ranges, Some((&gpu, false))).unwrap();
            cache.get("p", i).unwrap().unwrap()
        };
        let held = load(0);
        let second = load(1);
        assert!(held.packed().is_some() && second.packed().is_some());
        let ptr = second.as_ptr();
        assert_ne!(ptr, held.as_ptr());
        assert!(second.iter().all(|&b| b == 2));
        drop(second);
        let third = load(2);
        assert_eq!(ptr, third.as_ptr());
        assert!(third.iter().all(|&b| b == 3));
        assert!(held.iter().all(|&b| b == 1));
        assert_eq!(cache.stats().resident_bytes, plane);
    }

    #[test]
    fn slab_pool_tracks_ready_addrs_and_recycles_evicted_slices() {
        let gpu = Linear::new().unwrap();
        let plane = 18432;
        let file = input(&[vec![1; plane], vec![2; plane], vec![3; plane]].concat());
        // Force slab mode by setting budget = 64 MiB (uses 64 MiB slabs).
        let mut cache = ExpertCache::new(vec![file], 64 << 20).unwrap();
        assert_eq!(cache.slab_bytes, 64 << 20);
        for i in 0..3 {
            let start = i * plane;
            let cuts = [start, start + 16384, start + 17408, start + plane];
            let ranges = cuts.windows(2).map(|pair| (0, pair[0]..pair[1])).collect();
            cache.schedule("p", i, ranges, Some((&gpu, false))).unwrap();
            let got = cache.get("p", i).unwrap().unwrap();
            assert!(got.packed().is_some());
            assert_eq!(got.packed().unwrap().offset, i * plane);
            assert!(got.iter().all(|&b| b == (i + 1) as u8));
        }
        assert!(cache.uses_slabs());
        assert_eq!(cache.slab_handles().len(), 1);
        let addrs = cache.ready_addrs("p").unwrap();
        assert_ne!(addrs[0].0, 0);
        assert_eq!(addrs[0].1 as usize, plane);
        assert_eq!(addrs[1].0, addrs[0].0 + plane as u64);
        assert_eq!(addrs[2].0, addrs[0].0 + 2 * plane as u64);
        assert_eq!(addrs[3].0, 0);
    }

    #[test]
    fn reuse_protection_resists_one_pass_scans() {
        let mut cache = ExpertCache::new(vec![input(b"abcdefgh")], 3).unwrap();
        fetch(&mut cache, 0);
        fetch(&mut cache, 0);
        for expert in 1..8 {
            fetch(&mut cache, expert);
        }
        assert_eq!(&**cache.get("p", 0).unwrap().unwrap(), b"a");
        assert_eq!(cache.stats().resident_bytes, 3);
    }

    #[test]
    fn oversize_and_zero_budget_bypass_without_eviction_or_io() {
        let mut cache = ExpertCache::new(vec![input(b"abcd")], 1).unwrap();
        fetch(&mut cache, 0);
        cache.prefetch("big", 0, vec![(0, 0..4)]).unwrap();
        assert!(cache.get("big", 0).unwrap().is_none());
        assert_eq!(cache.stats().bytes_read, 1);
        assert_eq!(cache.stats().evictions, 0);
        assert!(cache.get("p", 0).unwrap().is_some());
        let mut disabled = ExpertCache::new(vec![input(b"a")], 0).unwrap();
        disabled.prefetch("p", 0, vec![(0, 0..1)]).unwrap();
        assert!(disabled.get("p", 0).unwrap().is_none());
        assert_eq!(disabled.stats().bytes_read, 0);
    }

    #[test]
    fn io_errors_propagate_and_release_reservation() {
        let mut cache = ExpertCache::new(vec![input(b"ab")], 4).unwrap();
        cache.prefetch("bad", 0, vec![(0, 1..5)]).unwrap();
        assert!(cache.get("bad", 0).unwrap_err().contains("read"));
        assert_eq!(cache.stats().resident_bytes, 0);
        assert!(cache.get("bad", 0).unwrap().is_none());
        assert_eq!(&**fetch(&mut cache, 0), b"a");
    }

    #[test]
    fn rejects_invalid_ranges_before_scheduling() {
        let mut cache = ExpertCache::new(vec![input(b"ab")], 4).unwrap();
        assert!(cache.prefetch("bad", 0, vec![(1, 0..1)]).is_err());
        let reversed = std::ops::Range { start: 2, end: 1 };
        assert!(cache.prefetch("bad", 0, vec![(0, reversed)]).is_err());
        assert!(cache.prefetch("bad", 0, vec![(0, 0..usize::MAX), (0, 0..1)]).is_err());
        cache.prefetch("empty", 0, vec![]).unwrap();
        assert!(cache.get("empty", 0).unwrap().is_none());
        assert_eq!(cache.stats().bytes_read, 0);
    }

    #[test]
    fn pending_loads_obey_budget_and_queue_backpressure() {
        let mut cache = ExpertCache::new(vec![input(&[42; 64])], 16).unwrap();
        for expert in 0..64 {
            cache.prefetch("p", expert, vec![(0, expert..expert + 1)]).unwrap();
            assert!(cache.reserved <= 16);
            assert!(cache.stats().resident_bytes <= 16);
        }
        for expert in 48..64 {
            assert_eq!(&**cache.get("p", expert).unwrap().unwrap(), &[42]);
        }
        assert_eq!(cache.stats().evictions, 48);
        assert_eq!(cache.stats().resident_bytes, 16);
    }

    #[test]
    fn shutdown_joins_worker_with_queued_requests() {
        let mut cache = ExpertCache::new(vec![input(&[7; 64])], 64).unwrap();
        for expert in 0..16 {
            cache.prefetch("p", expert, vec![(0, expert..expert + 1)]).unwrap();
        }
        let shared = Arc::downgrade(&cache.shared);
        drop(cache);
        assert!(shared.upgrade().is_none(), "worker must be joined, not detached");
        drop(ExpertCache::new(vec![], 0).unwrap());
    }

    #[test]
    fn pending_eviction_reports_io_failure_instead_of_silently_discarding_it() {
        let mut cache = ExpertCache::new(vec![input(b"a")], 1).unwrap();
        cache.prefetch("bad", 0, vec![(0, 10..11)]).unwrap();
        assert!(cache.prefetch("p", 0, vec![(0, 0..1)]).unwrap_err().contains("read"));
        assert_eq!(cache.reserved, 0);
        assert!(cache.get("p", 0).unwrap().is_none());
        assert_eq!(&**fetch(&mut cache, 0), b"a");
    }

    #[test]
    fn disconnected_queue_releases_new_reservation() {
        let mut cache = ExpertCache::new(vec![input(b"a")], 1).unwrap();
        cache.sender.take();
        for worker in cache.workers.drain(..) {
            worker.join().unwrap();
        }
        let (sender, receiver) = mpsc::sync_channel(1);
        drop(receiver);
        cache.sender = Some(sender);
        assert!(cache.prefetch("p", 0, vec![(0, 0..1)]).unwrap_err().contains("stopped"));
        assert_eq!(cache.reserved, 0);
        assert_eq!(cache.stats().resident_bytes, 0);
        assert!(cache.get("p", 0).unwrap().is_none());
    }

    #[test]
    fn cancellation_is_reported_to_pending_demand() {
        let mut cache = ExpertCache::new(vec![input(b"a")], 1).unwrap();
        cache.shared.stopping.store(true, Ordering::Relaxed);
        cache.prefetch("p", 0, vec![(0, 0..1)]).unwrap();
        assert!(cache.get("p", 0).unwrap_err().contains("shutting down"));
        assert_eq!(cache.reserved, 0);
        assert_eq!(cache.stats().bytes_read, 0);
    }

    #[test]
    fn mixed_sizes_preserve_links_and_accounting_under_reuse_and_eviction() {
        let mut cache = ExpertCache::new(vec![input(&[9; 32])], 32).unwrap();
        let mut rng = 19u64;
        for _ in 0..2000 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let expert = (rng >> 32) as usize % 16;
            let bytes = expert + 1;
            cache.prefetch("p", expert, vec![(0, 0..bytes)]).unwrap();
            assert_eq!(cache.get("p", expert).unwrap().unwrap().len(), bytes);
            if rng & 1 == 0 { cache.get("p", expert).unwrap(); }
            let mut seen = std::collections::HashSet::new();
            let mut total = 0;
            for segment in 0..2 {
                let queue = &cache.queues[segment];
                let mut next = queue.head;
                let mut prev = LRU_NONE;
                let mut size = 0;
                while next != LRU_NONE {
                    let slot = next as usize;
                    assert!(seen.insert(slot));
                    let entry = cache.entries[slot].as_ref().unwrap();
                    let node = cache.lru[slot];
                    assert_eq!(node.prev, prev);
                    assert_eq!(node.segment as usize, segment);
                    assert_eq!(node.bytes, entry.bytes);
                    assert_eq!(cache.lookup(&entry.key, entry.expert), Some(slot));
                    size += entry.bytes;
                    prev = next;
                    next = node.next;
                }
                assert_eq!(prev, queue.tail);
                assert_eq!(size, queue.bytes);
                total += size;
            }
            assert_eq!(total, cache.reserved);
            assert!(total <= cache.budget);
            assert_eq!(cache.stats().resident_bytes, total);
            assert_eq!(seen.len(), cache.entries.iter().flatten().count());
            assert_eq!(seen.len() + cache.free.len(), cache.entries.len());
            assert_eq!(seen.len(), cache.index.values().map(HashMap::len).sum::<usize>());
        }
    }

    #[test]
    fn mixed_plane_size_slab_reclamation_avoids_unslabbed_fallback() {
        // Fill a 64 MiB slabbed cache with plane size A (2 MiB + 1 MiB) so all slabs
        // are partitioned into size A, then load plane size B (3 MiB + 512 KiB, like
        // MXFP4 MTP experts alongside 3-bit routed experts). Slab reclamation must
        // recycle a full slab cleanly without setting `has_unslabbed` or failing.
        let gpu = Linear::new().unwrap();
        let file = input(&vec![7u8; 4 << 20]);
        let mut cache = ExpertCache::new(vec![file], 64 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        assert!(cache.slab_enabled());
        // Plane A: 3-range affine (2 MiB + 512 KiB + 512 KiB = 3 MiB each) -> 80 entries > 64 MiB + 2 slabs
        let w_a = 0..(2 << 20);
        let s_a = (2 << 20)..((2 << 20) + (512 << 10));
        let b_a = ((2 << 20) + (512 << 10))..(3 << 20);
        for e in 0..80 {
            cache
                .schedule(
                    "routed",
                    e,
                    vec![(0, w_a.clone()), (0, s_a.clone()), (0, b_a.clone())],
                    Some((&gpu, false)),
                )
                .unwrap();
            assert!(cache.get("routed", e).unwrap().unwrap().packed().is_some());
        }
        assert!(cache.slab_enabled());
        // Plane B: 2-range MXFP4 (1536 KiB + 256 KiB = 1792 KiB != 3 MiB)
        let w_b = 0..(1536 << 10);
        let s_b = (1536 << 10)..(1792 << 10);
        for e in 0..10 {
            cache
                .schedule(
                    "mtp",
                    e,
                    vec![(0, w_b.clone()), (0, s_b.clone())],
                    Some((&gpu, false)),
                )
                .unwrap();
            let p = cache.get("mtp", e).unwrap().unwrap();
            assert!(p.packed().is_some(), "MTP expert {e} fell back off Metal slab");
        }
        assert!(cache.slab_enabled(), "mixed plane sizes must never poison slab_enabled()");
    }

    #[test]
    fn slab_tier_and_max_slabs_account_for_per_slab_rounding_slack() {
        let big = ExpertCache::new(vec![], 16 << 30).unwrap();
        assert_eq!(big.slab_bytes, 256 << 20);
        let med = ExpertCache::new(vec![], 256 << 20).unwrap();
        assert_eq!(med.slab_bytes, 128 << 20);

        // With 64 MiB slabs and 40 MiB planes, only 1 plane fits per slab (usable_per_slab = 40 MiB).
        // Under a 64 MiB budget, max_slabs = ceil(64 / 40) + 2 = 4 (vs 3 if ignoring rounding slack).
        let gpu = Linear::new().unwrap();
        let plane = 40 << 20;
        let mut cache = ExpertCache::new(vec![], 64 << 20).unwrap();
        assert_eq!(cache.slab_bytes, 64 << 20);
        let mut held = Vec::new();
        for _ in 0..4 {
            let (buf, oom) = cache.alloc_slab_slice(&gpu, plane);
            assert!(!oom);
            held.push(buf.expect("expected slab allocation within usable_per_slab budget"));
        }
        assert_eq!(cache.slabs.len(), 4);
        let (buf, oom) = cache.alloc_slab_slice(&gpu, plane);
        assert!(!oom);
        assert!(buf.is_none(), "allocation past max_slabs must stop");
        drop(held);
    }
}

//! Deterministic range-parallel execution.
//!
//! The reference used a hand-written pool and made a point of producing
//! identical results for any worker count. Rayon is used here for the pool,
//! but the same guarantee comes from the partition: the work is cut into at
//! most `workers` disjoint ranges and each callback writes only its own slice.

use rayon::prelude::*;

/// Splits `work_items` into at most `workers` contiguous ranges, matching the
/// reference block computation `ceil(items / workers)`.
pub fn range_partition(work_items: usize, workers: usize) -> Vec<(usize, usize)> {
    let workers = workers.min(work_items.max(1)).max(1);
    if work_items == 0 {
        return Vec::new();
    }
    let block = work_items.div_ceil(workers);
    let mut ranges = Vec::with_capacity(workers);
    let mut begin = 0;
    while begin < work_items && ranges.len() < workers {
        let end = work_items.min(begin + block);
        ranges.push((begin, end));
        begin = end;
    }
    ranges
}

/// Runs `f(begin, end)` over disjoint ranges. With one range it runs inline.
pub fn run_ranges<F>(work_items: usize, workers: usize, f: F)
where
    F: Fn(usize, usize) + Sync + Send,
{
    let ranges = range_partition(work_items, workers);
    match ranges.len() {
        0 => {}
        1 => f(ranges[0].0, ranges[0].1),
        _ => ranges.par_iter().for_each(|&(begin, end)| f(begin, end)),
    }
}

/// Worker count the reference's `effective_thread_count` would pick.
pub fn effective_workers(
    thread_count: usize,
    dim: usize,
    parallel_min_dimensions: usize,
    work_items: usize,
) -> usize {
    if thread_count <= 1 || dim < parallel_min_dimensions || work_items <= 1 {
        return 1;
    }
    thread_count.min(work_items)
}

/// Partitions a per-dimension loop; `f` must only write indices in its range.
pub fn parallel_dim<F>(dim: usize, thread_count: usize, parallel_min_dimensions: usize, f: F)
where
    F: Fn(usize, usize) + Sync + Send,
{
    let workers = effective_workers(thread_count, dim, parallel_min_dimensions, dim);
    run_ranges(dim, workers, f);
}

/// Default worker count: available hardware parallelism, honouring
/// `DZETA_THREADS` exactly like the reference.
pub fn default_thread_count() -> usize {
    env_size_or("DZETA_THREADS", std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Default minimum dimension that justifies parallel work.
pub fn default_parallel_min_dimensions() -> usize {
    env_size_or("DZETA_PARALLEL_MIN_DIM", 2048)
}

fn env_size_or(name: &str, fallback: usize) -> usize {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => match value.parse::<u64>() {
            Ok(0) | Err(_) => fallback,
            Ok(parsed) => (parsed.min(1024)) as usize,
        },
        _ => fallback.max(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_covers_without_overlap() {
        for items in [0usize, 1, 2, 7, 64, 1000] {
            for workers in [1usize, 2, 3, 8, 64] {
                let ranges = range_partition(items, workers);
                let mut next = 0;
                for (begin, end) in ranges {
                    assert_eq!(begin, next);
                    assert!(end > begin);
                    next = end;
                }
                assert_eq!(next, items);
            }
        }
    }

    #[test]
    fn parallel_write_is_deterministic() {
        use std::sync::atomic::{AtomicU64, Ordering};
        for workers in [1usize, 2, 4, 16] {
            let out: Vec<AtomicU64> = (0..512).map(|_| AtomicU64::new(0)).collect();
            run_ranges(512, workers, |begin, end| {
                for i in begin..end {
                    out[i].store((i * i) as u64, Ordering::Relaxed);
                }
            });
            assert!(
                out.iter()
                    .enumerate()
                    .all(|(i, v)| v.load(Ordering::Relaxed) == (i * i) as u64)
            );
        }
    }
}

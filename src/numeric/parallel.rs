//! Shared policies for deterministic data-parallel numerical kernels.
//!
//! Expensive reductions are divided into a fixed number of logical tasks. The
//! tasks may execute on arbitrary Rayon workers, but their partial results are
//! always collected and merged in task-index order. This makes repeated runs
//! reproducible for a fixed worker count without placing locks in hot loops.

use std::sync::OnceLock;

/// Default number of independently scheduled tasks assigned to each worker.
const DEFAULT_TASKS_PER_THREAD: usize = 4;

/// Reads the optional benchmark tuning value once per process.
fn tasks_per_thread() -> usize {
    static TASKS_PER_THREAD: OnceLock<usize> = OnceLock::new();
    *TASKS_PER_THREAD.get_or_init(|| {
        std::env::var("BEHEMOTH_RAYON_TASKS_PER_THREAD")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(DEFAULT_TASKS_PER_THREAD)
    })
}

/// Returns a bounded logical-task count for an ordered reduction.
///
/// The item count is an upper bound so empty tasks are never created. A zero
/// item count still returns one, allowing callers to allocate one empty partial
/// without adding a separate control-flow branch.
pub(crate) fn deterministic_reduction_task_count(item_count: usize) -> usize {
    item_count
        .min(rayon::current_num_threads().saturating_mul(tasks_per_thread()))
        .max(1)
}

/// Assigns weighted rows to deterministic, approximately equal-cost tasks.
///
/// Shell-pair rows differ strongly in cost because their primitive contraction
/// lengths and angular momenta differ. A cyclic assignment balances only the
/// number of rows. This routine instead applies deterministic longest-
/// processing-time scheduling: rows are considered from most to least
/// expensive and placed in the task with the smallest accumulated estimate.
///
/// Rows inside every task are restored to ascending order. Integral kernels
/// therefore retain canonical traversal locally, while task collection and
/// reduction remain reproducible because task indices never change.
pub(crate) fn deterministic_cost_balanced_rows(row_costs: &[u64]) -> Vec<Vec<usize>> {
    let task_count = deterministic_reduction_task_count(row_costs.len());
    let mut tasks = vec![Vec::new(); task_count];
    if row_costs.is_empty() {
        return tasks;
    }

    let mut descending_rows = (0..row_costs.len()).collect::<Vec<_>>();
    descending_rows.sort_unstable_by(|&left, &right| {
        row_costs[right]
            .cmp(&row_costs[left])
            .then_with(|| left.cmp(&right))
    });

    let mut task_costs = vec![0_u64; task_count];
    for row in descending_rows {
        let lightest_task = (0..task_count)
            .min_by_key(|&task| (task_costs[task], task))
            .expect("a cost-balanced schedule always contains one task");
        tasks[lightest_task].push(row);
        task_costs[lightest_task] = task_costs[lightest_task].saturating_add(row_costs[row]);
    }

    for rows in &mut tasks {
        rows.sort_unstable();
    }
    tasks
}

#[cfg(test)]
mod tests {
    use super::{deterministic_cost_balanced_rows, deterministic_reduction_task_count};

    #[test]
    fn task_count_never_exceeds_the_work() {
        assert_eq!(deterministic_reduction_task_count(0), 1);
        assert!(deterministic_reduction_task_count(3) <= 3);
        assert!(deterministic_reduction_task_count(100) >= 1);
    }

    #[test]
    fn balanced_rows_are_complete_unique_and_deterministic() {
        let costs = [90, 80, 70, 12, 11, 10, 9, 8, 7, 6, 5, 4];
        let first = deterministic_cost_balanced_rows(&costs);
        let second = deterministic_cost_balanced_rows(&costs);
        assert_eq!(first, second);

        let mut rows = first.into_iter().flatten().collect::<Vec<_>>();
        rows.sort_unstable();
        assert_eq!(rows, (0..costs.len()).collect::<Vec<_>>());
    }

    #[test]
    fn balanced_rows_keep_canonical_order_inside_tasks() {
        let costs = [1, 100, 2, 90, 3, 80, 4, 70];
        for rows in deterministic_cost_balanced_rows(&costs) {
            assert!(rows.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }
}

/// Partitions ordered work into a fixed number of approximately equal-cost
/// contiguous ranges. The task count is explicit, so reduction order need
/// not depend on the Rayon worker count. Zero-cost entries remain covered.
pub(crate) fn contiguous_cost_balanced_ranges(
    costs: &[u64], requested_tasks: usize,
) -> Vec<std::ops::Range<usize>> {
    if costs.is_empty() { return Vec::new(); }
    let tasks = requested_tasks.max(1).min(costs.len());
    let mut prefix = Vec::with_capacity(costs.len() + 1);
    prefix.push(0_u128);
    for &cost in costs { prefix.push(prefix.last().unwrap() + u128::from(cost.max(1))); }
    let total = *prefix.last().unwrap();
    let mut ranges = Vec::with_capacity(tasks);
    let mut start = 0;
    for task in 1..tasks {
        let target = total * task as u128 / tasks as u128;
        let mut end = prefix.partition_point(|&sum| sum < target)
            .clamp(start + 1, costs.len() - (tasks - task));
        if end > start + 1 && prefix[end-1].abs_diff(target) < prefix[end].abs_diff(target) {
            end -= 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges.push(start..costs.len());
    ranges
}

#[cfg(test)]
mod contiguous_tests {
    use super::contiguous_cost_balanced_ranges;

    #[test]
    fn contiguous_balancing_preserves_complete_order_and_bounds() {
        for costs in [vec![], vec![0], vec![0; 17], vec![1,1,90,1,1,1,1,1,1],
            vec![u64::MAX; 13]] {
            for tasks in [0,1,2,4,8,32] {
                let ranges = contiguous_cost_balanced_ranges(&costs, tasks);
                assert_eq!(ranges.len(), tasks.max(1).min(costs.len()));
                assert!(ranges.iter().all(|r| !r.is_empty()));
                assert_eq!(ranges.iter().cloned().flatten().collect::<Vec<_>>(),
                    (0..costs.len()).collect::<Vec<_>>());
                assert_eq!(ranges, contiguous_cost_balanced_ranges(&costs, tasks));
            }
        }
        assert_eq!(contiguous_cost_balanced_ranges(&[1,1,1,1,4,4,4],4),
            vec![0..4,4..5,5..6,6..7]);
    }
}

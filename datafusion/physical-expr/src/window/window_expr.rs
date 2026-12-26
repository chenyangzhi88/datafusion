// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::any::Any;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;

use crate::PhysicalExpr;

use arrow::array::{BooleanArray, FixedSizeBinaryBuilder, Float64Builder};
use arrow::array::{Array, ArrayRef, new_empty_array};
use arrow::compute::SortOptions;
use arrow::compute::filter as arrow_filter;
use arrow::compute::kernels::sort::SortColumn;
use arrow::datatypes::FieldRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::cast::as_boolean_array;
use datafusion_common::utils::compare_rows;
use datafusion_common::{
    Result, ScalarValue, arrow_datafusion_err, internal_err,
};
use datafusion_expr::window_state::{
    PartitionBatchState, WindowAggState, WindowFrameContext, WindowFrameStateGroups,
};
use datafusion_expr::{Accumulator, PartitionEvaluator, WindowFrame, WindowFrameBound};
use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;

use datafusion_physical_expr_common::utils::evaluate_expressions_to_arrays;
use indexmap::IndexMap;

/// Common trait for [window function] implementations
///
/// # Aggregate Window Expressions
///
/// These expressions take the form
///
/// ```text
/// OVER({ROWS | RANGE| GROUPS} BETWEEN UNBOUNDED PRECEDING AND ...)
/// ```
///
/// For example, cumulative window frames uses `PlainAggregateWindowExpr`.
///
/// # Non Aggregate Window Expressions
///
/// The expressions have the form
///
/// ```text
/// OVER({ROWS | RANGE| GROUPS} BETWEEN M {PRECEDING| FOLLOWING} AND ...)
/// ```
///
/// For example, sliding window frames use [`SlidingAggregateWindowExpr`].
///
/// [window function]: https://en.wikipedia.org/wiki/Window_function_(SQL)
/// [`PlainAggregateWindowExpr`]: crate::window::PlainAggregateWindowExpr
/// [`SlidingAggregateWindowExpr`]: crate::window::SlidingAggregateWindowExpr
pub trait WindowExpr: Send + Sync + Debug {
    /// Returns the window expression as [`Any`] so that it can be
    /// downcast to a specific implementation.
    fn as_any(&self) -> &dyn Any;

    /// The field of the final result of this window function.
    fn field(&self) -> Result<FieldRef>;

    /// Human readable name such as `"MIN(c2)"` or `"RANK()"`. The default
    /// implementation returns placeholder text.
    fn name(&self) -> &str {
        "WindowExpr: default name"
    }

    /// Expressions that are passed to the WindowAccumulator.
    /// Functions which take a single input argument, such as `sum`, return a single [`datafusion_expr::expr::Expr`],
    /// others (e.g. `cov`) return many.
    fn expressions(&self) -> Vec<Arc<dyn PhysicalExpr>>;

    /// Evaluate the window function arguments against the batch and return
    /// array ref, normally the resulting `Vec` is a single element one.
    fn evaluate_args(&self, batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
        evaluate_expressions_to_arrays(&self.expressions(), batch)
    }

    /// Evaluate the window function values against the batch
    fn evaluate(&self, batch: &RecordBatch) -> Result<ArrayRef>;

    /// Evaluate the window function against the batch. This function facilitates
    /// stateful, bounded-memory implementations.
    fn evaluate_stateful(
        &self,
        _partition_batches: &PartitionBatches,
        _window_agg_state: &mut PartitionWindowAggStates,
    ) -> Result<()> {
        internal_err!("evaluate_stateful is not implemented for {}", self.name())
    }

    /// Expressions that's from the window function's partition by clause, empty if absent
    fn partition_by(&self) -> &[Arc<dyn PhysicalExpr>];

    /// Expressions that's from the window function's order by clause, empty if absent
    fn order_by(&self) -> &[PhysicalSortExpr];

    /// Get order by columns, empty if absent
    fn order_by_columns(&self, batch: &RecordBatch) -> Result<Vec<SortColumn>> {
        self.order_by()
            .iter()
            .map(|e| e.evaluate_to_sort_column(batch))
            .collect()
    }

    /// Get the window frame of this [WindowExpr].
    fn get_window_frame(&self) -> &Arc<WindowFrame>;

    /// Return a flag indicating whether this [WindowExpr] can run with
    /// bounded memory.
    fn uses_bounded_memory(&self) -> bool;

    /// Get the reverse expression of this [WindowExpr].
    fn get_reverse_expr(&self) -> Option<Arc<dyn WindowExpr>>;

    /// Creates a new instance of the window function evaluator.
    ///
    /// Returns `WindowFn::Builtin` for built-in window functions (e.g., ROW_NUMBER, RANK)
    /// or `WindowFn::Aggregate` for aggregate window functions (e.g., SUM, AVG).
    fn create_window_fn(&self) -> Result<WindowFn>;

    /// Returns all expressions used in the [`WindowExpr`].
    /// These expressions are (1) function arguments, (2) partition by expressions, (3) order by expressions.
    fn all_expressions(&self) -> WindowPhysicalExpressions {
        let args = self.expressions();
        let partition_by_exprs = self.partition_by().to_vec();
        let order_by_exprs = self
            .order_by()
            .iter()
            .map(|sort_expr| Arc::clone(&sort_expr.expr))
            .collect();
        WindowPhysicalExpressions {
            args,
            partition_by_exprs,
            order_by_exprs,
        }
    }

    /// Rewrites [`WindowExpr`], with new expressions given. The argument should be consistent
    /// with the return value of the [`WindowExpr::all_expressions`] method.
    /// Returns `Some(Arc<dyn WindowExpr>)` if re-write is supported, otherwise returns `None`.
    fn with_new_expressions(
        &self,
        _args: Vec<Arc<dyn PhysicalExpr>>,
        _partition_bys: Vec<Arc<dyn PhysicalExpr>>,
        _order_by_exprs: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Option<Arc<dyn WindowExpr>> {
        None
    }
}

/// Stores the physical expressions used inside the `WindowExpr`.
pub struct WindowPhysicalExpressions {
    /// Window function arguments
    pub args: Vec<Arc<dyn PhysicalExpr>>,
    /// PARTITION BY expressions
    pub partition_by_exprs: Vec<Arc<dyn PhysicalExpr>>,
    /// ORDER BY expressions
    pub order_by_exprs: Vec<Arc<dyn PhysicalExpr>>,
}

/// Extension trait that adds common functionality to [`AggregateWindowExpr`]s
pub trait AggregateWindowExpr: WindowExpr {
    /// Get the accumulator for the window expression. Note that distinct
    /// window expressions may return distinct accumulators; e.g. sliding
    /// (non-sliding) expressions will return sliding (normal) accumulators.
    fn get_accumulator(&self) -> Result<Box<dyn Accumulator>>;

    /// Optional FILTER (WHERE ...) predicate for this window aggregate.
    fn filter_expr(&self) -> Option<&Arc<dyn PhysicalExpr>>;

    /// Given current range and the last range, calculates the accumulator
    /// result for the range of interest.
    fn get_aggregate_result_inside_range(
        &self,
        last_range: &Range<usize>,
        cur_range: &Range<usize>,
        value_slice: &[ArrayRef],
        accumulator: &mut Box<dyn Accumulator>,
        filter_mask: Option<&BooleanArray>,
    ) -> Result<ScalarValue>;

    /// Indicates whether this window function always produces the same result
    /// for all rows in the partition.
    fn is_constant_in_partition(&self) -> bool;

    /// Evaluates the window function against the batch.
    fn aggregate_evaluate(&self, batch: &RecordBatch) -> Result<ArrayRef> {
        let mut accumulator = self.get_accumulator()?;
        let mut last_range = Range { start: 0, end: 0 };
        let sort_options = self.order_by().iter().map(|o| o.options).collect();
        let mut window_frame_ctx =
            WindowFrameContext::new(Arc::clone(self.get_window_frame()), sort_options);
        self.get_result_column(
            &mut accumulator,
            batch,
            None,
            &mut last_range,
            &mut window_frame_ctx,
            0,
            false,
        )
    }

    /// Statefully evaluates the window function against the batch. Maintains
    /// state so that it can work incrementally over multiple chunks.
    fn aggregate_evaluate_stateful(
        &self,
        partition_batches: &PartitionBatches,
        window_agg_state: &mut PartitionWindowAggStates,
    ) -> Result<()> {
        let field = self.field()?;
        let out_type = field.data_type();
        for (partition_row, partition_batch_state) in partition_batches.iter() {
            let window_state = partition_window_state(window_agg_state, partition_row, || {
                let accumulator = self.get_accumulator()?;
                Ok(WindowState {
                    state: WindowAggState::new(out_type)?,
                    window_fn: WindowFn::Aggregate(accumulator),
                })
            })?;
            let accumulator = match &mut window_state.window_fn {
                WindowFn::Aggregate(accumulator) => accumulator,
                _ => unreachable!(),
            };
            let state = &mut window_state.state;
            let record_batch = &partition_batch_state.record_batch;
            let most_recent_row = partition_batch_state.most_recent_row.as_ref();

            // If there is no window state context, initialize it.
            let window_frame_ctx = state.window_frame_ctx.get_or_insert_with(|| {
                let sort_options = self.order_by().iter().map(|o| o.options).collect();
                WindowFrameContext::new(Arc::clone(self.get_window_frame()), sort_options)
            });
            let out_col = self.get_result_column(
                accumulator,
                record_batch,
                most_recent_row,
                // Start search from the last range
                &mut state.window_frame_range,
                window_frame_ctx,
                state.last_calculated_index,
                !partition_batch_state.is_end,
            )?;
            if let WindowFrameContext::Range { state: range, .. } = window_frame_ctx {
                // Before update, calculated + missing is the previous input
                // length after pruning. FOLLOWING may release many batches
                // at once, but only keep space for this batch's new rows.
                let previous = state.last_calculated_index + state.n_row_result_missing;
                let added = record_batch.num_rows().saturating_sub(previous);
                if partition_batch_state.is_end || range.ready.capacity() > added {
                    range.ready = Vec::new();
                }
            }
            state.update(&out_col, partition_batch_state)?;
        }
        Ok(())
    }

    /// Calculates the window expression result for the given record batch.
    /// Assumes that `record_batch` belongs to a single partition.
    ///
    /// # Arguments
    /// * `accumulator`: The accumulator to use for the calculation.
    /// * `record_batch`: batch belonging to the current partition (see [`PartitionBatchState`]).
    /// * `most_recent_row`: the batch that contains the most recent row, if available (see [`PartitionBatchState`]).
    /// * `last_range`: The last range of rows that were processed (see [`WindowAggState`]).
    /// * `window_frame_ctx`: Details about the window frame (see [`WindowFrameContext`]).
    /// * `idx`: The index of the current row in the record batch.
    /// * `not_end`: is the current row not the end of the partition (see [`PartitionBatchState`]).
    #[expect(clippy::too_many_arguments)]
    fn get_result_column(
        &self,
        accumulator: &mut Box<dyn Accumulator>,
        record_batch: &RecordBatch,
        most_recent_row: Option<&RecordBatch>,
        last_range: &mut Range<usize>,
        window_frame_ctx: &mut WindowFrameContext,
        mut idx: usize,
        not_end: bool,
    ) -> Result<ArrayRef> {
        let values = self.evaluate_args(record_batch)?;

        // Evaluate filter mask once per record batch if present
        let filter_mask_arr: Option<ArrayRef> = match self.filter_expr() {
            Some(expr) => {
                let value = expr.evaluate(record_batch)?;
                Some(value.into_array(record_batch.num_rows())?)
            }
            None => None,
        };

        // Borrow boolean view from the owned array
        let filter_mask: Option<&BooleanArray> = match filter_mask_arr.as_deref() {
            Some(arr) => Some(as_boolean_array(arr)?),
            None => None,
        };

        if self.is_constant_in_partition() {
            if not_end {
                let field = self.field()?;
                let out_type = field.data_type();
                return Ok(new_empty_array(out_type));
            }
            let values = if let Some(mask) = filter_mask {
                // Apply mask to all argument arrays before a single update
                filter_arrays(&values, mask)?
            } else {
                values
            };
            accumulator.update_batch(&values)?;
            let value = accumulator.evaluate()?;
            return value.to_array_of_size(record_batch.num_rows());
        }
        let order_bys = get_orderby_values(self.order_by_columns(record_batch)?);
        let most_recent_row_order_bys = most_recent_row
            .map(|batch| self.order_by_columns(batch))
            .transpose()?
            .map(get_orderby_values);

        let length = values[0].len();
        let frame = self.get_window_frame();
        // Plain ROWS prefixes can continue on an open partition. Pruning
        // drops old input, but the accumulator retains the entire prefix.
        if idx < length && last_range.end == idx && filter_mask.is_none()
            && frame.units == datafusion_expr::WindowFrameUnits::Rows
            && frame.exclusion.is_none()
            && matches!(&frame.start_bound, WindowFrameBound::Preceding(n) if n.is_null())
            && frame.end_bound == WindowFrameBound::CurrentRow
            && self.as_any().is::<super::PlainAggregateWindowExpr>()
            && let [input] = values.as_slice()
            && let Some(column) = accumulator.try_rolling_frames(
                input, idx..length, None, 0..idx,
            )?
        {
            if column.len() != length - idx || column.data_type() != self.field()?.data_type() {
                return internal_err!("Window result shape changed");
            }
            *last_range = 0..length;
            return Ok(column);
        }
        // A RANGE prefix made of singleton peers has the same transitions
        // as ROWS. The last peer of an open partition still has to pass the
        // usual lookahead check. A failed proof leaves the original frontier.
        if last_range.start == 0 && last_range.end == idx && filter_mask.is_none()
            && let [input] = values.as_slice()
            && let Some(plain) = self.as_any().downcast_ref::<super::PlainAggregateWindowExpr>()
            && matches!(plain.get_aggregate_expr().field().data_type(),
                arrow::datatypes::DataType::FixedSizeBinary(_)
                | arrow::datatypes::DataType::Int64 | arrow::datatypes::DataType::Float64)
            && prefix_ranges(frame, &order_bys, idx)
                .is_some_and(|ranges| ranges.enumerate().all(|(i, range)| range.end == idx + i + 1))
        {
            let ready = if not_end && !frame.is_causal() {
                is_end_bound_safe(
                    window_frame_ctx, &order_bys, most_recent_row_order_bys.as_deref(),
                    self.order_by(), length - 1,
                ).ok().map(|safe| if safe { length } else { length - 1 })
            } else {
                Some(length)
            };
            if let Some(end) = ready
                && let Some(column) = accumulator.try_rolling_frames(
                    input, idx..end, None, 0..idx,
                )?
            {
                if column.len() != end - idx || column.data_type() != self.field()?.data_type() {
                    return internal_err!("Window result shape changed");
                }
                *last_range = 0..end;
                return Ok(column);
            }
        }
        // Fixed-width opaque aggregate states (including exact SUM/AVG)
        // can go straight into one output buffer. Do not retain a Vec and
        // a separate owned byte allocation per frame until the end of the batch.
        let mut fixed = None;
        let mut real = None;
        let mut row_wise_results: Vec<ScalarValue> = vec![];
        let mut prefixes = prefix_ranges(self.get_window_frame(), &order_bys, idx);
        let is_causal = self.get_window_frame().is_causal();
        // Both execution paths must wait at the same open peer or
        // FOLLOWING bound. RANGE searches start at the two previous edges.
        let mut ready_frame = |window_frame_ctx: &mut WindowFrameContext, row, previous: &Range<usize>| -> Result<Option<Range<usize>>> {
            let range = match prefixes.as_mut().and_then(Iterator::next) {
                Some(prefix) => prefix,
                None => window_frame_ctx.calculate_range(&order_bys, previous, length, row)?,
            };
            if range.end == length && !is_causal && not_end && !is_end_bound_safe(
                window_frame_ctx, &order_bys, most_recent_row_order_bys.as_deref(),
                self.order_by(), row,
            )? {
                return Ok(None);
            }
            Ok(Some(range))
        };
        let mut ready_end = length;
        if let [value] = values.as_slice()
            && let Some(sliding) = self.as_any().downcast_ref::<super::SlidingAggregateWindowExpr>()
            && sliding.can_roll(&order_bys)
            && !matches!(&frame.start_bound, WindowFrameBound::Preceding(n) if n.is_null())
        {
            use datafusion_expr::RollingFrames;
            if let WindowFrameContext::Rows(_) = window_frame_ctx {
                // Compute the lookahead cut once. The last output touching
                // an open FOLLOWING edge still waits for the next batch.
                let shift = |bound: &WindowFrameBound| match bound {
                    WindowFrameBound::CurrentRow => Some(0),
                    WindowFrameBound::Preceding(ScalarValue::UInt64(Some(n))) =>
                        isize::try_from(*n).ok().map(|x| -x),
                    WindowFrameBound::Following(ScalarValue::UInt64(Some(n))) =>
                        isize::try_from(*n).ok(),
                    _ => None,
                };
                if let (Some(left), Some(right)) = (shift(&frame.start_bound), shift(&frame.end_bound))
                    && left <= right
                {
                    if not_end && !is_causal && right > 0 {
                        ready_end = length.saturating_sub(right as usize + 1);
                    }
                    if let Some(frames) = RollingFrames::fixed(idx..ready_end, length, left, right)
                        && let Some(out) = sliding.rolling_frames(
                            value, accumulator.as_mut(), last_range, idx..ready_end, frames,
                        )?
                    {
                        return Ok(out);
                    }
                }
            } else if let WindowFrameContext::Range { state, .. } = window_frame_ctx {
                let mut ranges = std::mem::take(&mut state.ready);
                let mut previous = last_range.clone();
                for row in idx..length {
                    if (row - idx) & 1023 == 0 {
                        accumulator.rolling_checkpoint()?;
                    }
                    match ready_frame(window_frame_ctx, row, &previous) {
                        Ok(Some(range)) => {
                            previous = range.clone();
                            if ranges.len() == ranges.capacity() {
                                // Never reserve more than this input can emit.
                                let step = ranges.len().max(64).min(length - row);
                                ranges.reserve_exact(step);
                            }
                            ranges.push(range);
                        }
                        Ok(None) => {
                            ready_end = row;
                            break;
                        }
                        // Re-evaluate from the original cursor: an earlier
                        // transition may itself fail before this offset.
                        Err(_) => break,
                    }
                }
                let out = if let Some(frames) = RollingFrames::ranges(idx..ready_end, length, &ranges) {
                    sliding.rolling_frames(value, accumulator.as_mut(), last_range, idx..ready_end, frames)?
                } else {
                    None
                };
                ranges.clear();
                if let WindowFrameContext::Range { state, .. } = window_frame_ctx {
                    state.ready = ranges;
                }
                if let Some(out) = out {
                    return Ok(out);
                }
            }
        }
        while idx < ready_end {
            let Some(cur_range) = ready_frame(window_frame_ctx, idx, last_range)? else { break };
            let value = self.get_aggregate_result_inside_range(
                last_range,
                &cur_range,
                &values,
                accumulator,
                filter_mask,
            )?;
            // Update last range
            *last_range = cur_range;
            let ready = || {
                if not_end && !is_causal {
                    last_range.end.saturating_sub(idx).min(length - idx)
                } else {
                    length - idx
                }
            };
            match value {
                ScalarValue::Float64(v) if row_wise_results.is_empty() && fixed.is_none() => {
                    // Preserve the accumulator's bits, including NaNs and signed zero.
                    real.get_or_insert_with(|| Float64Builder::with_capacity(ready()))
                        .append_option(v);
                }
                ScalarValue::FixedSizeBinary(width, bytes)
                    if row_wise_results.is_empty() && real.is_none() =>
                {
                    let builder = fixed.get_or_insert_with(|| {
                        FixedSizeBinaryBuilder::with_capacity(ready(), width)
                    });
                    if let Some(bytes) = bytes {
                        builder.append_value(bytes)?;
                    } else {
                        builder.append_null();
                    }
                }
                _ if fixed.is_some() => return internal_err!("Window output type changed"),
                value => {
                    // A UDAF can return an untyped NULL or a different
                    // scalar. Preserve iter_to_array's error and timing.
                    if let Some(mut builder) = real.take() {
                        row_wise_results.extend(builder.finish().iter().map(ScalarValue::Float64));
                    }
                    row_wise_results.push(value);
                }
            }
            idx += 1;
        }

        if let Some(mut builder) = fixed {
            Ok(Arc::new(builder.finish()))
        } else if let Some(mut builder) = real {
            Ok(Arc::new(builder.finish()))
        } else if row_wise_results.is_empty() {
            Ok(new_empty_array(self.field()?.data_type()))
        } else {
            ScalarValue::iter_to_array(row_wise_results)
        }
    }
}

/// For sorted, exact keys the end of a cumulative RANGE is the first
/// non-peer. Compare adjacent rows in the original arrays, once per edge.
/// The caller still decides whether the last peer group is complete.
pub(super) fn prefix_ranges(
    frame: &WindowFrame,
    keys: &[ArrayRef],
    start: usize,
) -> Option<impl Iterator<Item = Range<usize>> + use<>> {
    use arrow::datatypes::DataType;
    let len = keys.first()?.len();
    if frame.units != datafusion_expr::WindowFrameUnits::Range
        || !matches!(&frame.start_bound, WindowFrameBound::Preceding(n) if n.is_null())
        || frame.exclusion.is_some()
        || frame.end_bound != WindowFrameBound::CurrentRow
        || len.saturating_sub(start) < 2
    {
        return None;
    }
    let equal = keys.iter().map(|key| {
        if !key.data_type().is_integer()
            && !matches!(key.data_type(), DataType::Date32 | DataType::Date64
                | DataType::Decimal128(..) | DataType::Decimal256(..))
        {
            return None;
        }
        arrow::array::make_comparator(key.as_ref(), key.as_ref(), SortOptions::default()).ok()
    }).collect::<Option<Vec<_>>>()?;
    let mut end = start;
    Some((start..len).map(move |index| {
        if index == end {
            end += 1;
            while end < len && equal.iter().all(|cmp| cmp(end - 1, end).is_eq()) {
                end += 1;
            }
        }
        0..end
    }))
}

/// Filters a single array with the provided boolean mask.
pub(crate) fn filter_array(array: &ArrayRef, mask: &BooleanArray) -> Result<ArrayRef> {
    arrow_filter(array.as_ref(), mask)
        .map(|a| a as ArrayRef)
        .map_err(|e| arrow_datafusion_err!(e))
}

/// Filters a list of arrays with the provided boolean mask.
pub(crate) fn filter_arrays(
    arrays: &[ArrayRef],
    mask: &BooleanArray,
) -> Result<Vec<ArrayRef>> {
    arrays.iter().map(|arr| filter_array(arr, mask)).collect()
}

/// Determines whether the end bound calculation for a window frame context is
/// safe, meaning that the end bound stays the same, regardless of future data,
/// based on the current sort expressions and ORDER BY columns. This function
/// delegates work to specific functions for each frame type.
///
/// # Parameters
///
/// * `window_frame_ctx`: The context of the window frame being evaluated.
/// * `order_bys`: A slice of `ArrayRef` representing the ORDER BY columns.
/// * `most_recent_order_bys`: An optional reference to the most recent ORDER BY
///   columns.
/// * `sort_exprs`: Defines the lexicographical ordering in question.
/// * `idx`: The current index in the window frame.
///
/// # Returns
///
/// A `Result` which is `Ok(true)` if the end bound is safe, `Ok(false)` otherwise.
pub(crate) fn is_end_bound_safe(
    window_frame_ctx: &WindowFrameContext,
    order_bys: &[ArrayRef],
    most_recent_order_bys: Option<&[ArrayRef]>,
    sort_exprs: &[PhysicalSortExpr],
    idx: usize,
) -> Result<bool> {
    if sort_exprs.is_empty() {
        // Early return if no sort expressions are present:
        return Ok(false);
    };

    match window_frame_ctx {
        WindowFrameContext::Rows(window_frame) => {
            is_end_bound_safe_for_rows(&window_frame.end_bound)
        }
        WindowFrameContext::Range { window_frame, .. } => is_end_bound_safe_for_range(
            &window_frame.end_bound,
            &order_bys[0],
            most_recent_order_bys.map(|items| &items[0]),
            &sort_exprs[0].options,
            idx,
        ),
        WindowFrameContext::Groups {
            window_frame,
            state,
        } => is_end_bound_safe_for_groups(
            &window_frame.end_bound,
            state,
            &order_bys[0],
            most_recent_order_bys.map(|items| &items[0]),
            &sort_exprs[0].options,
        ),
    }
}

/// For row-based window frames, determines whether the end bound calculation
/// is safe, which is trivially the case for `Preceding` and `CurrentRow` bounds.
/// For 'Following' bounds, it compares the bound value to zero to ensure that
/// it doesn't extend beyond the current row.
///
/// # Parameters
///
/// * `end_bound`: Reference to the window frame bound in question.
///
/// # Returns
///
/// A `Result` indicating whether the end bound is safe for row-based window frames.
fn is_end_bound_safe_for_rows(end_bound: &WindowFrameBound) -> Result<bool> {
    if let WindowFrameBound::Following(value) = end_bound {
        let zero = ScalarValue::new_zero(&value.data_type());
        Ok(zero.map(|zero| value.eq(&zero)).unwrap_or(false))
    } else {
        Ok(true)
    }
}

/// For row-based window frames, determines whether the end bound calculation
/// is safe by comparing it against specific values (zero, current row). It uses
/// the `is_row_ahead` helper function to determine if the current row is ahead
/// of the most recent row based on the ORDER BY column and sorting options.
///
/// # Parameters
///
/// * `end_bound`: Reference to the window frame bound in question.
/// * `orderby_col`: Reference to the column used for ordering.
/// * `most_recent_ob_col`: Optional reference to the most recent order-by column.
/// * `sort_options`: The sorting options used in the window frame.
/// * `idx`: The current index in the window frame.
///
/// # Returns
///
/// A `Result` indicating whether the end bound is safe for range-based window frames.
fn is_end_bound_safe_for_range(
    end_bound: &WindowFrameBound,
    orderby_col: &ArrayRef,
    most_recent_ob_col: Option<&ArrayRef>,
    sort_options: &SortOptions,
    idx: usize,
) -> Result<bool> {
    match end_bound {
        WindowFrameBound::Preceding(value) => {
            let zero = ScalarValue::new_zero(&value.data_type())?;
            if value.eq(&zero) {
                is_row_ahead(orderby_col, most_recent_ob_col, sort_options)
            } else {
                Ok(true)
            }
        }
        WindowFrameBound::CurrentRow => {
            is_row_ahead(orderby_col, most_recent_ob_col, sort_options)
        }
        WindowFrameBound::Following(delta) => {
            let Some(most_recent_ob_col) = most_recent_ob_col else {
                return Ok(false);
            };
            let most_recent_row_value =
                ScalarValue::try_from_array(most_recent_ob_col, 0)?;
            let current_row_value = ScalarValue::try_from_array(orderby_col, idx)?;

            if sort_options.descending {
                let bound = if !current_row_value.is_null()
                    && current_row_value.is_unsigned()
                    && current_row_value < *delta
                {
                    current_row_value.sub(&current_row_value)?
                } else if !current_row_value.is_null()
                    && matches!(
                        current_row_value,
                        ScalarValue::Int64(_) | ScalarValue::UInt64(_)
                    )
                {
                    current_row_value.sub_checked(delta)?
                } else {
                    current_row_value.sub(delta)?
                };
                Ok(bound > most_recent_row_value)
            } else {
                let bound = if !current_row_value.is_null()
                    && matches!(
                        current_row_value,
                        ScalarValue::Int64(_) | ScalarValue::UInt64(_)
                    )
                {
                    current_row_value.add_checked(delta)?
                } else {
                    current_row_value.add(delta)?
                };
                Ok(most_recent_row_value > bound)
            }
        }
    }
}

/// For group-based window frames, determines whether the end bound calculation
/// is safe by considering the group offset and whether the current row is ahead
/// of the most recent row in terms of sorting. It checks if the end bound is
/// within the bounds of the current group based on group end indices.
///
/// # Parameters
///
/// * `end_bound`: Reference to the window frame bound in question.
/// * `state`: The state of the window frame for group calculations.
/// * `orderby_col`: Reference to the column used for ordering.
/// * `most_recent_ob_col`: Optional reference to the most recent order-by column.
/// * `sort_options`: The sorting options used in the window frame.
///
/// # Returns
///
/// A `Result` indicating whether the end bound is safe for group-based window frames.
fn is_end_bound_safe_for_groups(
    end_bound: &WindowFrameBound,
    state: &WindowFrameStateGroups,
    orderby_col: &ArrayRef,
    most_recent_ob_col: Option<&ArrayRef>,
    sort_options: &SortOptions,
) -> Result<bool> {
    match end_bound {
        WindowFrameBound::Preceding(value) => {
            let zero = ScalarValue::new_zero(&value.data_type())?;
            if value.eq(&zero) {
                is_row_ahead(orderby_col, most_recent_ob_col, sort_options)
            } else {
                Ok(true)
            }
        }
        WindowFrameBound::CurrentRow => {
            is_row_ahead(orderby_col, most_recent_ob_col, sort_options)
        }
        WindowFrameBound::Following(ScalarValue::UInt64(Some(offset))) => {
            let delta = state.group_end_indices.len() - state.current_group_idx;
            if delta == (*offset as usize) + 1 {
                is_row_ahead(orderby_col, most_recent_ob_col, sort_options)
            } else {
                Ok(false)
            }
        }
        _ => Ok(false),
    }
}

/// This utility function checks whether `current_cols` is ahead of the `old_cols`
/// in terms of `sort_options`.
fn is_row_ahead(
    old_col: &ArrayRef,
    current_col: Option<&ArrayRef>,
    sort_options: &SortOptions,
) -> Result<bool> {
    let Some(current_col) = current_col else {
        return Ok(false);
    };
    if old_col.is_empty() || current_col.is_empty() {
        return Ok(false);
    }
    let last_value = ScalarValue::try_from_array(old_col, old_col.len() - 1)?;
    let current_value = ScalarValue::try_from_array(current_col, 0)?;
    let cmp = compare_rows(&[current_value], &[last_value], &[*sort_options])?;
    Ok(cmp.is_gt())
}

/// Get order by expression results inside `order_by_columns`.
pub(crate) fn get_orderby_values(order_by_columns: Vec<SortColumn>) -> Vec<ArrayRef> {
    order_by_columns.into_iter().map(|s| s.values).collect()
}

#[derive(Debug)]
pub enum WindowFn {
    Builtin(Box<dyn PartitionEvaluator>),
    Aggregate(Box<dyn Accumulator>),
}

/// Key for IndexMap for each unique partition
///
/// For instance, if window frame is `OVER(PARTITION BY a,b)`,
/// PartitionKey would consist of unique `[a,b]` pairs
pub type PartitionKey = Vec<ScalarValue>;

#[derive(Debug)]
pub struct WindowState {
    pub state: WindowAggState,
    pub window_fn: WindowFn,
}
pub type PartitionWindowAggStates = IndexMap<PartitionKey, WindowState, ahash::RandomState>;

/// Probe with the borrowed key and reuse its hash on insertion. Continuing
/// partitions need neither a key clone nor a new accumulator/evaluator.
pub(super) fn partition_window_state<'a>(
    states: &'a mut PartitionWindowAggStates,
    key: &PartitionKey,
    create: impl FnOnce() -> Result<WindowState>,
) -> Result<&'a mut WindowState> {
    use indexmap::map::{RawEntryApiV1, raw_entry_v1::RawEntryMut};
    use std::hash::BuildHasher;

    let hash = states.hasher().hash_one(key);
    match states.raw_entry_mut_v1().from_key_hashed_nocheck(hash, key) {
        RawEntryMut::Occupied(entry) => Ok(entry.into_mut()),
        RawEntryMut::Vacant(entry) => {
            let state = create()?;
            Ok(entry.insert_hashed_nocheck(hash, key.clone(), state).1)
        }
    }
}

/// The IndexMap (i.e. an ordered HashMap) where record batches are separated for each partition.
pub type PartitionBatches = IndexMap<PartitionKey, PartitionBatchState, ahash::RandomState>;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::window::window_expr::is_row_ahead;

    use arrow::array::{ArrayRef, Float64Array};
    use arrow::compute::SortOptions;
    use datafusion_common::Result;

    #[test]
    fn test_is_row_ahead() -> Result<()> {
        let old_values: ArrayRef =
            Arc::new(Float64Array::from(vec![5.0, 7.0, 8.0, 9., 10.]));

        let new_values1: ArrayRef = Arc::new(Float64Array::from(vec![11.0]));
        let new_values2: ArrayRef = Arc::new(Float64Array::from(vec![10.0]));

        assert!(is_row_ahead(
            &old_values,
            Some(&new_values1),
            &SortOptions {
                descending: false,
                nulls_first: false
            }
        )?);
        assert!(!is_row_ahead(
            &old_values,
            Some(&new_values2),
            &SortOptions {
                descending: false,
                nulls_first: false
            }
        )?);

        Ok(())
    }
}

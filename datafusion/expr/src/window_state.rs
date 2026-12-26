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

//! Structures used to hold window function state (for implementing WindowUDFs)

use std::{collections::VecDeque, ops::Range, sync::Arc};

use crate::{WindowFrame, WindowFrameBound, WindowFrameUnits};

use arrow::{
    array::{Array, ArrayRef, ArrowNativeTypeOp, PrimitiveArray},
    compute::{SortOptions, concat, concat_batches},
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use datafusion_common::{
    Result, ScalarValue, internal_datafusion_err, internal_err,
    utils::{compare_rows, get_row_at_idx, search_in_slice},
};

/// Holds the state of evaluating a window function
#[derive(Debug, Clone)]
pub struct WindowAggState {
    /// The range that we calculate the window function
    pub window_frame_range: Range<usize>,
    pub window_frame_ctx: Option<WindowFrameContext>,
    /// The index of the last row that its result is calculated inside the partition record batch buffer.
    pub last_calculated_index: usize,
    /// The offset of the deleted row number
    pub offset_pruned_rows: usize,
    /// Stores the results calculated by window frame
    pub out_col: ArrayRef,
    /// Keeps track of how many rows should be generated to be in sync with input record_batch.
    // (For each row in the input record batch we need to generate a window result).
    pub n_row_result_missing: usize,
    /// Flag indicating whether we have received all data for this partition
    pub is_end: bool,
}

impl WindowAggState {
    pub fn prune_state(&mut self, n_prune: usize) {
        self.window_frame_range = Range {
            start: self.window_frame_range.start - n_prune,
            end: self.window_frame_range.end - n_prune,
        };
        self.last_calculated_index -= n_prune;
        self.offset_pruned_rows += n_prune;

        match self.window_frame_ctx.as_mut() {
            // Rows have no state do nothing
            Some(WindowFrameContext::Rows(_)) => {}
            Some(WindowFrameContext::Range { .. }) => {}
            Some(WindowFrameContext::Groups { state, .. }) => {
                let mut n_group_to_del = 0;
                for (_, end_idx) in &state.group_end_indices {
                    if n_prune < *end_idx {
                        break;
                    }
                    n_group_to_del += 1;
                }
                state.group_end_indices.drain(0..n_group_to_del);
                state
                    .group_end_indices
                    .iter_mut()
                    .for_each(|(_, start_idx)| *start_idx -= n_prune);
                state.current_group_idx -= n_group_to_del;
            }
            None => {}
        };
    }

    pub fn update(
        &mut self,
        out_col: &ArrayRef,
        partition_batch_state: &PartitionBatchState,
    ) -> Result<()> {
        self.last_calculated_index += out_col.len();
        // no need to use concat if the current `out_col` is empty
        if self.out_col.is_empty() {
            self.out_col = Arc::clone(out_col);
        } else {
            self.out_col = concat(&[&self.out_col, &out_col])?;
        }
        self.n_row_result_missing =
            partition_batch_state.record_batch.num_rows() - self.last_calculated_index;
        self.is_end = partition_batch_state.is_end;
        Ok(())
    }

    pub fn new(out_type: &DataType) -> Result<Self> {
        let empty_out_col = ScalarValue::try_from(out_type)?.to_array_of_size(0)?;
        Ok(Self {
            window_frame_range: Range { start: 0, end: 0 },
            window_frame_ctx: None,
            last_calculated_index: 0,
            offset_pruned_rows: 0,
            out_col: empty_out_col,
            n_row_result_missing: 0,
            is_end: false,
        })
    }
}

/// This object stores the window frame state for use in incremental calculations.
#[derive(Debug, Clone)]
pub enum WindowFrameContext {
    /// ROWS frames are inherently stateless.
    Rows(Arc<WindowFrame>),
    /// RANGE frames are stateful, they store indices specifying where the
    /// previous search left off. This amortizes the overall cost to O(n)
    /// where n denotes the row count.
    Range {
        window_frame: Arc<WindowFrame>,
        state: WindowFrameStateRange,
    },
    /// GROUPS frames are stateful, they store group boundaries and indices
    /// specifying where the previous search left off. This amortizes the
    /// overall cost to O(n) where n denotes the row count.
    Groups {
        window_frame: Arc<WindowFrame>,
        state: WindowFrameStateGroups,
    },
}

impl WindowFrameContext {
    /// Create a new state object for the given window frame.
    pub fn new(window_frame: Arc<WindowFrame>, sort_options: Vec<SortOptions>) -> Self {
        match window_frame.units {
            WindowFrameUnits::Rows => WindowFrameContext::Rows(window_frame),
            WindowFrameUnits::Range => WindowFrameContext::Range {
                window_frame,
                state: WindowFrameStateRange::new(sort_options),
            },
            WindowFrameUnits::Groups => WindowFrameContext::Groups {
                window_frame,
                state: WindowFrameStateGroups::default(),
            },
        }
    }

    /// This function calculates beginning/ending indices for the frame of the current row.
    pub fn calculate_range(
        &mut self,
        range_columns: &[ArrayRef],
        last_range: &Range<usize>,
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        match self {
            WindowFrameContext::Rows(window_frame) => {
                Self::calculate_range_rows(window_frame, length, idx)
            }
            // Sort options is used in RANGE mode calculations because the
            // ordering or position of NULLs impact range calculations and
            // comparison of rows.
            WindowFrameContext::Range {
                window_frame,
                state,
            } => state.calculate_range(
                window_frame,
                last_range,
                range_columns,
                length,
                idx,
            ),
            // Sort options is not used in GROUPS mode calculations as the
            // inequality of two rows indicates a group change, and ordering
            // or position of NULLs do not impact inequality.
            WindowFrameContext::Groups {
                window_frame,
                state,
            } => state.calculate_range(window_frame, range_columns, length, idx),
        }
    }

    /// This function calculates beginning/ending indices for the frame of the current row.
    fn calculate_range_rows(
        window_frame: &Arc<WindowFrame>,
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        let start = match window_frame.start_bound {
            // UNBOUNDED PRECEDING
            WindowFrameBound::Preceding(ScalarValue::UInt64(None)) => 0,
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(n))) => {
                idx.saturating_sub(n as usize)
            }
            WindowFrameBound::CurrentRow => idx,
            // UNBOUNDED FOLLOWING
            WindowFrameBound::Following(ScalarValue::UInt64(None)) => {
                return internal_err!(
                    "Frame start cannot be UNBOUNDED FOLLOWING '{window_frame:?}'"
                );
            }
            WindowFrameBound::Following(ScalarValue::UInt64(Some(n))) => {
                idx.saturating_add(n as usize).min(length)
            }
            // ERRONEOUS FRAMES
            WindowFrameBound::Preceding(_) | WindowFrameBound::Following(_) => {
                return internal_err!("Rows should be UInt64");
            }
        };
        let end = match window_frame.end_bound {
            // UNBOUNDED PRECEDING
            WindowFrameBound::Preceding(ScalarValue::UInt64(None)) => {
                return internal_err!(
                    "Frame end cannot be UNBOUNDED PRECEDING '{window_frame:?}'"
                );
            }
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(n))) => {
                if idx >= n as usize {
                    idx - n as usize + 1
                } else {
                    0
                }
            }
            WindowFrameBound::CurrentRow => idx + 1,
            // UNBOUNDED FOLLOWING
            WindowFrameBound::Following(ScalarValue::UInt64(None)) => length,
            WindowFrameBound::Following(ScalarValue::UInt64(Some(n))) => {
                (idx + 1).saturating_add(n as usize).min(length)
            }
            // ERRONEOUS FRAMES
            WindowFrameBound::Preceding(_) | WindowFrameBound::Following(_) => {
                return internal_err!("Rows should be UInt64");
            }
        };
        Ok(Range { start, end })
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static COPIED_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn append_primitive<T: arrow::datatypes::ArrowPrimitiveType>(
    head: ArrayRef,
    tail: &PrimitiveArray<T>,
    admit: &mut impl FnMut(usize) -> Result<()>,
) -> Result<ArrayRef> {
    use arrow::array::{PrimitiveArray, PrimitiveBuilder};
    let Some(array) = head.as_any().downcast_ref::<PrimitiveArray<T>>() else {
        return Ok(concat(&[head.as_ref(), tail])?);
    };
    let old = array.clone();
    drop(head);
    let size = old.len() + tail.len();
    let copy = |out: &mut PrimitiveBuilder<T>, values: &PrimitiveArray<T>| {
        if values.null_count() == 0 {
            out.append_slice(values.values());
        } else {
            out.extend(values.iter());
        }
    };
    // Never let append trigger an implicit reallocation. When either
    // allocation cannot grow in place, admit both old and new storage.
    let width = size_of::<T::Native>();
    let values = old.values().inner();
    let reuse = values.ptr_offset() == 0 && values.capacity() / width >= size
        && match old.nulls() {
            Some(bits) => bits.offset() == 0 && bits.inner().inner().ptr_offset() == 0
                && bits.inner().inner().capacity() >= size.div_ceil(8),
            None => tail.null_count() == 0,
        };
    let mut builder = match if reuse { old.into_builder() } else { Err(old) } {
        Ok(builder) => builder,
        Err(old) => {
            let capacity = if tail.is_empty() { size } else { size.max(old.len().saturating_mul(2)) };
            let data = capacity.checked_mul(width).and_then(|n| n.checked_next_multiple_of(64))
                .ok_or_else(|| internal_datafusion_err!("Sliding column size overflow"))?;
            let validity = if old.null_count() + tail.null_count() == 0 {
                0
            } else {
                capacity.div_ceil(8).next_multiple_of(64)
            };
            admit(data.saturating_add(validity).saturating_add(size_of::<PrimitiveArray<T>>()))?;
            #[cfg(test)]
            COPIED_ROWS.with(|n| n.set(n.get() + old.len()));
            let mut out = PrimitiveBuilder::<T>::with_capacity(capacity);
            copy(&mut out, &old);
            out
        }
    };
    #[cfg(test)]
    COPIED_ROWS.with(|n| n.set(n.get() + tail.len()));
    copy(&mut builder, tail);
    Ok(Arc::new(builder.finish().with_data_type(tail.data_type().clone())))
}

/// State for each unique partition determined according to PARTITION BY column(s)
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionBatchState {
    /// The record batch belonging to current partition
    pub record_batch: RecordBatch,
    /// The record batch that contains the most recent row at the input.
    /// Please note that this batch doesn't necessarily have the same partitioning
    /// with `record_batch`. Keeping track of this batch enables us to prune
    /// `record_batch` when cardinality of the partition is sparse.
    pub most_recent_row: Option<RecordBatch>,
    /// Flag indicating whether we have received all data for this partition
    pub is_end: bool,
    /// Number of rows emitted for each partition
    pub n_out_row: usize,
}

impl PartitionBatchState {
    pub fn new(schema: SchemaRef) -> Self {
        Self {
            record_batch: RecordBatch::new_empty(schema),
            most_recent_row: None,
            is_end: false,
            n_out_row: 0,
        }
    }

    pub fn new_with_batch(batch: RecordBatch) -> Self {
        Self {
            record_batch: batch,
            most_recent_row: None,
            is_end: false,
            n_out_row: 0,
        }
    }

    /// Reuse exclusive buffers, never mutating shared or sliced data.
    pub fn extend(&mut self, batch: &RecordBatch) -> Result<()> {
        self.extend_reserved(batch, |_| Ok(()))
    }

    /// Charge a replacement buffer before allocating it. The caller settles
    /// the reservation to retained capacities after the old batch is dropped.
    pub fn extend_reserved(
        &mut self, batch: &RecordBatch, mut admit: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        let buffer = &mut self.record_batch;
        let schema = buffer.schema();
        if buffer.num_columns() == 0 || buffer.num_columns() != batch.num_columns()
            || !buffer.columns().iter().zip(batch.columns()).all(|(a, b)|
                a.data_type() == b.data_type() && a.data_type().is_primitive())
        {
            *buffer = concat_batches(&schema, [&*buffer, batch])?;
            return Ok(());
        }
        let old = std::mem::replace(buffer, RecordBatch::new_empty(schema.clone()));
        let columns = old.columns().to_vec();
        drop(old);
        let columns = columns.into_iter().zip(batch.columns()).map(|(head, tail)| {
            arrow::downcast_primitive_array! {
                tail => append_primitive(head, tail, &mut admit),
                _ => Ok(concat(&[head.as_ref(), tail.as_ref()])?),
            }
        }).collect::<Result<Vec<_>>>()?;
        *buffer = RecordBatch::try_new(schema, columns)?;
        Ok(())
    }

    /// A sliding frame with direct column inputs may keep a dead prefix
    /// until it pays for copying the surviving suffix when compacted.
    pub fn compact_prefix(
        &mut self, count: usize, admit: impl FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        let len = self.record_batch.num_rows();
        if count == 0 || count > len || count < len - count {
            return Ok(0);
        }
        // A slice alone retains the full allocation. Copy only when the
        // removed prefix pays for the suffix and release the old buffers now.
        let empty = RecordBatch::new_empty(self.record_batch.schema());
        if count == len {
            self.record_batch = empty;
        } else {
            self.record_batch = self.record_batch.slice(count, len - count);
            self.extend_reserved(&empty, admit)?;
        }
        Ok(count)
    }

    pub fn set_most_recent_row(&mut self, batch: RecordBatch) {
        // It is enough for the batch to contain only a single row (the rest
        // are not necessary).
        self.most_recent_row = Some(batch);
    }
}

// The two cursors differ only in whether a peer belongs before the
// boundary. Use Arrow's native total order (including signed zero and NaN).
fn advance_edge<T: arrow::datatypes::ArrowPrimitiveType, const LEFT: bool>(
    array: &PrimitiveArray<T>, sort: &SortOptions, row: usize, search: Range<usize>,
    shift: impl FnOnce(T::Native) -> Option<T::Native>,
) -> Option<usize>
where T::Native: ArrowNativeTypeOp {
    let nulls = array.nulls().filter(|n| n.null_count() != 0);
    let is_null = |i| nulls.is_some_and(|n| n.is_null(i));
    let target_null = is_null(row);
    let mut target = array.value(row);
    if !target_null {
        target = shift(target)?;
    }
    let mut i = search.start;
    while i < search.end {
        let before = match (is_null(i), target_null) {
            (true, true) => !LEFT,
            (true, false) => sort.nulls_first,
            (false, true) => !sort.nulls_first,
            (false, false) => {
                let cmp = array.value(i).compare(target);
                let cmp = if sort.descending { cmp.reverse() } else { cmp };
                if LEFT { cmp.is_lt() } else { cmp.is_le() }
            }
        };
        if !before { break; }
        i += 1;
    }
    Some(i)
}

// Calendar months, time zones, fractional ticks and arithmetic outside
// the representable domain must go through the original Arrow operation.
fn fixed_interval(delta: &ScalarValue, nanos_per_tick: i128) -> Option<i64> {
    let nanos = match delta {
        ScalarValue::IntervalDayTime(Some(v)) =>
            i128::from(v.days) * 86_400_000_000_000 + i128::from(v.milliseconds) * 1_000_000,
        ScalarValue::IntervalMonthDayNano(Some(v)) if v.months == 0 =>
            i128::from(v.days) * 86_400_000_000_000 + i128::from(v.nanoseconds),
        _ => return None,
    };
    if nanos % nanos_per_tick != 0 { return None; }
    i64::try_from(nanos / nanos_per_tick).ok()
}

fn native_edge<const LEFT: bool>(
    column: &ArrayRef, sort: &SortOptions, row: usize, search: Range<usize>,
    delta: Option<&ScalarValue>, add: bool,
) -> Option<usize> {
    use arrow::datatypes::*;
    macro_rules! edge {
        ($ty:ty, $shift:expr) => {
            advance_edge::<$ty, LEFT>(column.as_any().downcast_ref()?, sort, row, search, $shift)
        };
    }
    // Checked failure falls through to shift() below, preserving the
    // distinction between checked Int64/UInt64 and wrapping arithmetic.
    macro_rules! number {
        ($ty:ty, $kind:ident) => {
            edge!($ty, |base| {
                let Some(delta) = delta else { return Some(base) };
                let ScalarValue::$kind(Some(step), ..) = delta else { return None };
                if !add && delta.is_unsigned() && base < *step {
                    return Some(Default::default());
                }
                let target = if add { base.add_checked(*step) } else { base.sub_checked(*step) }.ok()?;
                // Let Arrow choose the payload for arithmetic NaNs.
                target.partial_cmp(&target).map(|_| target)
            })
        };
    }
    macro_rules! temporal {
        ($ty:ty, $ticks:expr, $duration:ident) => {
            edge!($ty, |base| {
                let Some(delta) = delta else { return Some(base) };
                let step = match delta {
                    ScalarValue::$duration(Some(value)) => *value,
                    _ => fixed_interval(delta, $ticks)?,
                };
                let target = if add { base.checked_add(step)? } else { base.checked_sub(step)? };
                for value in [base, target] {
                    let sec = (i128::from(value) * $ticks).div_euclid(1_000_000_000);
                    chrono::DateTime::from_timestamp(i64::try_from(sec).ok()?, 0)?;
                }
                Some(target)
            })
        };
    }
    match column.data_type() {
        DataType::Int8 => number!(Int8Type, Int8),
        DataType::Int16 => number!(Int16Type, Int16),
        DataType::Int32 => number!(Int32Type, Int32),
        DataType::Int64 => number!(Int64Type, Int64),
        DataType::UInt8 => number!(UInt8Type, UInt8),
        DataType::UInt16 => number!(UInt16Type, UInt16),
        DataType::UInt32 => number!(UInt32Type, UInt32),
        DataType::UInt64 => number!(UInt64Type, UInt64),
        DataType::Float32 => number!(Float32Type, Float32),
        DataType::Float64 => number!(Float64Type, Float64),
        DataType::Decimal128(_, scale) if delta.is_none_or(|d|
            matches!(d, ScalarValue::Decimal128(_, _, s) if s == scale)) => number!(Decimal128Type, Decimal128),
        DataType::Decimal256(_, scale) if delta.is_none_or(|d|
            matches!(d, ScalarValue::Decimal256(_, _, s) if s == scale)) => number!(Decimal256Type, Decimal256),
        // Date64 interval arithmetic goes through Arrow's calendar date
        // conversion, which discards the time of day even for sub-day deltas.
        DataType::Date32 => edge!(Date32Type, |base| {
            let Some(delta) = delta else { return Some(base) };
            let days = i32::try_from(fixed_interval(delta, 86_400_000_000_000)?).ok()?;
            let target = if add { base.checked_add(days)? } else { base.checked_sub(days)? };
            Date32Type::to_naive_date_opt(base)?;
            Date32Type::to_naive_date_opt(target)?;
            Some(target)
        }),
        DataType::Timestamp(TimeUnit::Second, None) =>
            temporal!(TimestampSecondType, 1_000_000_000_i128, DurationSecond),
        DataType::Timestamp(TimeUnit::Millisecond, None) =>
            temporal!(TimestampMillisecondType, 1_000_000_i128, DurationMillisecond),
        DataType::Timestamp(TimeUnit::Microsecond, None) =>
            temporal!(TimestampMicrosecondType, 1_000_i128, DurationMicrosecond),
        DataType::Timestamp(TimeUnit::Nanosecond, None) =>
            temporal!(TimestampNanosecondType, 1_i128, DurationNanosecond),
        _ => None,
    }
}

/// This structure encapsulates all the state information we require as we scan
/// ranges of data while processing RANGE frames.
/// Attribute `sort_options` stores the column ordering specified by the ORDER
/// BY clause. This information is used to calculate the range.
#[derive(Debug, Default, Clone)]
pub struct WindowFrameStateRange {
    sort_options: Vec<SortOptions>,
    /// Reused only within this partition, never part of the frame cursor.
    pub ready: Vec<Range<usize>>,
}

impl WindowFrameStateRange {
    /// Create a new object to store the search state.
    fn new(sort_options: Vec<SortOptions>) -> Self {
        Self { sort_options, ready: Vec::new() }
    }

    /// This function calculates beginning/ending indices for the frame of the current row.
    // Argument `last_range` stores the resulting indices from the previous search. Since the indices only
    // advance forward, we start from `last_range` subsequently. Thus, the overall
    // time complexity of linear search amortizes to O(n) where n denotes the total
    // row count.
    fn calculate_range(
        &mut self,
        window_frame: &Arc<WindowFrame>,
        last_range: &Range<usize>,
        range_columns: &[ArrayRef],
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        let start = match window_frame.start_bound {
            WindowFrameBound::Preceding(ref n) => {
                if n.is_null() {
                    // UNBOUNDED PRECEDING
                    0
                } else {
                    self.calculate_index_of_row::<true, true>(
                        range_columns,
                        last_range,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<true, true>(
                range_columns,
                last_range,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => self
                .calculate_index_of_row::<true, false>(
                    range_columns,
                    last_range,
                    idx,
                    Some(n),
                    length,
                )?,
        };
        let end = match window_frame.end_bound {
            WindowFrameBound::Preceding(ref n) => self
                .calculate_index_of_row::<false, true>(
                    range_columns,
                    last_range,
                    idx,
                    Some(n),
                    length,
                )?,
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<false, false>(
                range_columns,
                last_range,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => {
                if n.is_null() {
                    // UNBOUNDED FOLLOWING
                    length
                } else {
                    self.calculate_index_of_row::<false, false>(
                        range_columns,
                        last_range,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
        };
        Ok(Range { start, end })
    }

    /// This function does the heavy lifting when finding range boundaries. It is meant to be
    /// called twice, in succession, to get window frame start and end indices (with `SIDE`
    /// supplied as true and false, respectively).
    fn calculate_index_of_row<const SIDE: bool, const SEARCH_SIDE: bool>(
        &mut self,
        range_columns: &[ArrayRef],
        last_range: &Range<usize>,
        idx: usize,
        delta: Option<&ScalarValue>,
        length: usize,
    ) -> Result<usize> {
        let search_start = if SIDE { last_range.start } else { last_range.end };
        if let ([column], [sort]) = (range_columns, self.sort_options.as_slice())
            && idx < length && length <= column.len()
            && let Some(edge) = native_edge::<SIDE>(
                column, sort, idx, search_start..length, delta, SEARCH_SIDE == sort.descending,
            )
        {
            return Ok(edge);
        }
        let shift = |value: &ScalarValue| -> Result<ScalarValue> {
            let Some(delta) = delta else { return Ok(value.clone()) };
            let sort = self.sort_options.first().ok_or_else(|| {
                internal_datafusion_err!("Sort options unexpectedly absent in a window frame")
            })?;
            if value.is_null() {
                return Ok(value.clone());
            }
            let checked = matches!(value, ScalarValue::Int64(_) | ScalarValue::UInt64(_));
            if SEARCH_SIDE == sort.descending {
                if checked { value.add_checked(delta) } else { value.add(delta) }
            } else if value.is_unsigned() && value < delta {
                value.sub(value)
            } else if checked {
                value.sub_checked(delta)
            } else {
                value.sub(delta)
            }
        };
        let compare_fn = |current: &[ScalarValue], target: &[ScalarValue]| -> Result<bool> {
            let cmp = compare_rows(current, target, &self.sort_options)?;
            Ok(if SIDE { cmp.is_lt() } else { cmp.is_le() })
        };
        // Each edge advances independently from the previous half-open
        // frame. Keep single-key comparisons on the stack, including
        // decimal and calendar arithmetic with an INTERVAL offset.
        if let [column] = range_columns {
            let target = [shift(&ScalarValue::try_from_array(column, idx)?)?];
            let mut i = search_start;
            while i < length && compare_fn(&[ScalarValue::try_from_array(column, i)?], &target)? {
                i += 1;
            }
            return Ok(i);
        }
        let row = get_row_at_idx(range_columns, idx)?;
        let end_range = if delta.is_some() {
            row.iter().map(shift).collect::<Result<Vec<_>>>()?
        } else {
            row
        };
        search_in_slice(range_columns, &end_range, compare_fn, search_start, length)
    }
}

// In GROUPS mode, rows with duplicate sorting values are grouped together.
// Therefore, there must be an ORDER BY clause in the window definition to use GROUPS mode.
// The syntax is as follows:
//     GROUPS frame_start [ frame_exclusion ]
//     GROUPS BETWEEN frame_start AND frame_end [ frame_exclusion ]
// The optional frame_exclusion specifier is not yet supported.
// The frame_start and frame_end parameters allow us to specify which rows the window
// frame starts and ends with. They accept the following values:
//    - UNBOUNDED PRECEDING: Start with the first row of the partition. Possible only in frame_start.
//    - offset PRECEDING: When used in frame_start, it refers to the first row of the group
//                        that comes "offset" groups before the current group (i.e. the group
//                        containing the current row). When used in frame_end, it refers to the
//                        last row of the group that comes "offset" groups before the current group.
//    - CURRENT ROW: When used in frame_start, it refers to the first row of the group containing
//                   the current row. When used in frame_end, it refers to the last row of the group
//                   containing the current row.
//    - offset FOLLOWING: When used in frame_start, it refers to the first row of the group
//                        that comes "offset" groups after the current group (i.e. the group
//                        containing the current row). When used in frame_end, it refers to the
//                        last row of the group that comes "offset" groups after the current group.
//    - UNBOUNDED FOLLOWING: End with the last row of the partition. Possible only in frame_end.

/// This structure encapsulates all the state information we require as we
/// scan groups of data while processing window frames.
#[derive(Debug, Default, Clone)]
pub struct WindowFrameStateGroups {
    /// A tuple containing group values and the row index where the group ends.
    /// Example: [[1, 1], [1, 1], [2, 1], [2, 1], ...] would correspond to
    ///          [([1, 1], 2), ([2, 1], 4), ...].
    pub group_end_indices: VecDeque<(Vec<ScalarValue>, usize)>,
    /// The group index to which the row index belongs.
    pub current_group_idx: usize,
}

impl WindowFrameStateGroups {
    fn calculate_range(
        &mut self,
        window_frame: &Arc<WindowFrame>,
        range_columns: &[ArrayRef],
        length: usize,
        idx: usize,
    ) -> Result<Range<usize>> {
        let start = match window_frame.start_bound {
            WindowFrameBound::Preceding(ref n) => {
                if n.is_null() {
                    // UNBOUNDED PRECEDING
                    0
                } else {
                    self.calculate_index_of_row::<true, true>(
                        range_columns,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<true, true>(
                range_columns,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => self
                .calculate_index_of_row::<true, false>(
                    range_columns,
                    idx,
                    Some(n),
                    length,
                )?,
        };
        let end = match window_frame.end_bound {
            WindowFrameBound::Preceding(ref n) => self
                .calculate_index_of_row::<false, true>(
                    range_columns,
                    idx,
                    Some(n),
                    length,
                )?,
            WindowFrameBound::CurrentRow => self.calculate_index_of_row::<false, false>(
                range_columns,
                idx,
                None,
                length,
            )?,
            WindowFrameBound::Following(ref n) => {
                if n.is_null() {
                    // UNBOUNDED FOLLOWING
                    length
                } else {
                    self.calculate_index_of_row::<false, false>(
                        range_columns,
                        idx,
                        Some(n),
                        length,
                    )?
                }
            }
        };
        Ok(Range { start, end })
    }

    /// This function does the heavy lifting when finding range boundaries. It is meant to be
    /// called twice, in succession, to get window frame start and end indices (with `SIDE`
    /// supplied as true and false, respectively). Generic argument `SEARCH_SIDE` determines
    /// the sign of `delta` (where true/false represents negative/positive respectively).
    fn calculate_index_of_row<const SIDE: bool, const SEARCH_SIDE: bool>(
        &mut self,
        range_columns: &[ArrayRef],
        idx: usize,
        delta: Option<&ScalarValue>,
        length: usize,
    ) -> Result<usize> {
        let delta = if let Some(delta) = delta {
            if let ScalarValue::UInt64(Some(value)) = delta {
                *value as usize
            } else {
                return internal_err!(
                    "Unexpectedly got a non-UInt64 value in a GROUPS mode window frame"
                );
            }
        } else {
            0
        };
        let mut group_start = 0;
        let last_group = self.group_end_indices.back_mut();
        if let Some((group_row, group_end)) = last_group {
            if *group_end < length {
                let new_group_row = get_row_at_idx(range_columns, *group_end)?;
                // If last/current group keys are the same, we extend the last group:
                if new_group_row.eq(group_row) {
                    // Update the end boundary of the group (search right boundary):
                    *group_end = search_in_slice(
                        range_columns,
                        group_row,
                        check_equality,
                        *group_end,
                        length,
                    )?;
                }
            }
            // Start searching from the last group boundary:
            group_start = *group_end;
        }

        // Advance groups until `idx` is inside a group:
        while idx >= group_start {
            let group_row = get_row_at_idx(range_columns, group_start)?;
            // Find end boundary of the group (search right boundary):
            let group_end = search_in_slice(
                range_columns,
                &group_row,
                check_equality,
                group_start,
                length,
            )?;
            self.group_end_indices.push_back((group_row, group_end));
            group_start = group_end;
        }

        // Update the group index `idx` belongs to:
        while self.current_group_idx < self.group_end_indices.len()
            && idx >= self.group_end_indices[self.current_group_idx].1
        {
            self.current_group_idx += 1;
        }

        // Find the group index of the frame boundary:
        let group_idx = if SEARCH_SIDE {
            self.current_group_idx.saturating_sub(delta)
        } else {
            self.current_group_idx + delta
        };

        // Extend `group_start_indices` until it includes at least `group_idx`:
        while self.group_end_indices.len() <= group_idx && group_start < length {
            let group_row = get_row_at_idx(range_columns, group_start)?;
            // Find end boundary of the group (search right boundary):
            let group_end = search_in_slice(
                range_columns,
                &group_row,
                check_equality,
                group_start,
                length,
            )?;
            self.group_end_indices.push_back((group_row, group_end));
            group_start = group_end;
        }

        // Calculate index of the group boundary:
        Ok(match (SIDE, SEARCH_SIDE) {
            // Window frame start:
            (true, _) => {
                let group_idx = std::cmp::min(group_idx, self.group_end_indices.len());
                if group_idx > 0 {
                    // Normally, start at the boundary of the previous group.
                    self.group_end_indices[group_idx - 1].1
                } else {
                    // If previous group is out of the table, start at zero.
                    0
                }
            }
            // Window frame end, PRECEDING n
            (false, true) => {
                if self.current_group_idx >= delta {
                    let group_idx = self.current_group_idx - delta;
                    self.group_end_indices[group_idx].1
                } else {
                    // Group is out of the table, therefore end at zero.
                    0
                }
            }
            // Window frame end, FOLLOWING n
            (false, false) => {
                let group_idx = std::cmp::min(
                    self.current_group_idx + delta,
                    self.group_end_indices.len() - 1,
                );
                self.group_end_indices[group_idx].1
            }
        })
    }
}

fn check_equality(current: &[ScalarValue], target: &[ScalarValue]) -> Result<bool> {
    Ok(current == target)
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow::array::Float64Array;

    fn get_test_data() -> (Vec<ArrayRef>, Vec<SortOptions>) {
        let range_columns: Vec<ArrayRef> = vec![Arc::new(Float64Array::from(vec![
            5.0, 7.0, 8.0, 8.0, 9., 10., 10., 10., 11.,
        ]))];
        let sort_options = vec![SortOptions {
            descending: false,
            nulls_first: false,
        }];

        (range_columns, sort_options)
    }

    fn assert_group_ranges(
        window_frame: &Arc<WindowFrame>,
        expected_results: Vec<(Range<usize>, usize)>,
    ) -> Result<()> {
        let mut window_frame_groups = WindowFrameStateGroups::default();
        let (range_columns, _) = get_test_data();
        let n_row = range_columns[0].len();
        for (idx, (expected_range, expected_group_idx)) in
            expected_results.into_iter().enumerate()
        {
            let range = window_frame_groups.calculate_range(
                window_frame,
                &range_columns,
                n_row,
                idx,
            )?;
            assert_eq!(range, expected_range);
            assert_eq!(window_frame_groups.current_group_idx, expected_group_idx);
        }
        Ok(())
    }

    fn assert_frame_ranges(
        window_frame: &Arc<WindowFrame>,
        expected_results: Vec<Range<usize>>,
    ) -> Result<()> {
        let mut window_frame_context =
            WindowFrameContext::new(Arc::clone(window_frame), vec![]);
        let (range_columns, _) = get_test_data();
        let n_row = range_columns[0].len();
        let mut last_range = Range { start: 0, end: 0 };
        for (idx, expected_range) in expected_results.into_iter().enumerate() {
            let range = window_frame_context.calculate_range(
                &range_columns,
                &last_range,
                n_row,
                idx,
            )?;
            assert_eq!(range, expected_range);
            last_range = range;
        }
        Ok(())
    }

    #[test]
    fn test_default_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new(None));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
                (Range { start: 0, end: 9 }, 0),
            ],
        )?;

        assert_frame_ranges(
            &window_frame,
            vec![
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
            ],
        )?;

        Ok(())
    }

    #[test]
    fn test_unordered_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new(Some(false)));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 1 }, 0),
                (Range { start: 0, end: 2 }, 1),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 5 }, 3),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 9 }, 5),
            ],
        )?;

        assert_frame_ranges(
            &window_frame,
            vec![
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
                Range { start: 0, end: 9 },
            ],
        )?;

        Ok(())
    }

    #[test]
    fn test_ordered_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new(Some(true)));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 1 }, 0),
                (Range { start: 0, end: 2 }, 1),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 4 }, 2),
                (Range { start: 0, end: 5 }, 3),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 8 }, 4),
                (Range { start: 0, end: 9 }, 5),
            ],
        )?;

        assert_frame_ranges(
            &window_frame,
            vec![
                Range { start: 0, end: 1 },
                Range { start: 0, end: 2 },
                Range { start: 0, end: 3 },
                Range { start: 0, end: 4 },
                Range { start: 0, end: 5 },
                Range { start: 0, end: 6 },
                Range { start: 0, end: 7 },
                Range { start: 0, end: 8 },
                Range { start: 0, end: 9 },
            ],
        )?;

        Ok(())
    }

    #[test]
    fn test_window_frame_group_boundaries() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Groups,
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
            WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
        ));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range { start: 0, end: 2 }, 0),
                (Range { start: 0, end: 4 }, 1),
                (Range { start: 1, end: 5 }, 2),
                (Range { start: 1, end: 5 }, 2),
                (Range { start: 2, end: 8 }, 3),
                (Range { start: 4, end: 9 }, 4),
                (Range { start: 4, end: 9 }, 4),
                (Range { start: 4, end: 9 }, 4),
                (Range { start: 5, end: 9 }, 5),
            ],
        )
    }

    #[test]
    fn test_window_frame_group_boundaries_both_following() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Groups,
            WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
            WindowFrameBound::Following(ScalarValue::UInt64(Some(2))),
        ));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range::<usize> { start: 1, end: 4 }, 0),
                (Range::<usize> { start: 2, end: 5 }, 1),
                (Range::<usize> { start: 4, end: 8 }, 2),
                (Range::<usize> { start: 4, end: 8 }, 2),
                (Range::<usize> { start: 5, end: 9 }, 3),
                (Range::<usize> { start: 8, end: 9 }, 4),
                (Range::<usize> { start: 8, end: 9 }, 4),
                (Range::<usize> { start: 8, end: 9 }, 4),
                (Range::<usize> { start: 9, end: 9 }, 5),
            ],
        )
    }

    #[test]
    fn test_window_frame_group_boundaries_both_preceding() -> Result<()> {
        let window_frame = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Groups,
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(2))),
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
        ));
        assert_group_ranges(
            &window_frame,
            vec![
                (Range::<usize> { start: 0, end: 0 }, 0),
                (Range::<usize> { start: 0, end: 1 }, 1),
                (Range::<usize> { start: 0, end: 2 }, 2),
                (Range::<usize> { start: 0, end: 2 }, 2),
                (Range::<usize> { start: 1, end: 4 }, 3),
                (Range::<usize> { start: 2, end: 5 }, 4),
                (Range::<usize> { start: 2, end: 5 }, 4),
                (Range::<usize> { start: 2, end: 5 }, 4),
                (Range::<usize> { start: 4, end: 8 }, 5),
            ],
        )
    }

    #[test]
    fn test_window_frame_range_int64_overflow() {
        use arrow::array::{Int64Array, UInt64Array};
        use datafusion_common::DataFusionError;
        use arrow::error::ArrowError;

        let asc = vec![SortOptions {
            descending: false,
            nulls_first: true,
        }];

        // i64::MAX + 1 FOLLOWING overflows
        let frame_pos = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Range,
            WindowFrameBound::CurrentRow,
            WindowFrameBound::Following(ScalarValue::Int64(Some(1))),
        ));
        let cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![i64::MAX]))];
        let mut ctx = WindowFrameContext::new(frame_pos, asc.clone());
        let err = ctx.calculate_range(&cols, &(0..0), 1, 0).unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::ArrowError(ref e, _) if matches!(e.as_ref(), ArrowError::ArithmeticOverflow(_))
        ));

        // i64::MIN - 1 PRECEDING overflows
        let frame_neg = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Range,
            WindowFrameBound::Preceding(ScalarValue::Int64(Some(1))),
            WindowFrameBound::CurrentRow,
        ));
        let cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![i64::MIN]))];
        let mut ctx = WindowFrameContext::new(frame_neg, asc.clone());
        let err = ctx.calculate_range(&cols, &(0..0), 1, 0).unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::ArrowError(ref e, _) if matches!(e.as_ref(), ArrowError::ArithmeticOverflow(_))
        ));

        // u64::MAX + 1 FOLLOWING overflows
        let frame_u64 = Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Range,
            WindowFrameBound::CurrentRow,
            WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
        ));
        let cols: Vec<ArrayRef> = vec![Arc::new(UInt64Array::from(vec![u64::MAX]))];
        let mut ctx = WindowFrameContext::new(frame_u64, asc);
        let err = ctx.calculate_range(&cols, &(0..0), 1, 0).unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::ArrowError(ref e, _) if matches!(e.as_ref(), ArrowError::ArithmeticOverflow(_))
        ));
    }
}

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

//! Physical exec for aggregate window function expressions.

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use crate::aggregate::AggregateFunctionExpr;
use crate::window::window_expr::{AggregateWindowExpr, WindowFn, filter_array};
use crate::window::{
    PartitionBatches, PartitionWindowAggStates, PlainAggregateWindowExpr, WindowExpr,
};
use crate::{PhysicalExpr, expressions::PhysicalSortExpr};

use arrow::array::{
    Array, ArrayRef, BooleanArray, FixedSizeBinaryBuilder, PrimitiveArray, PrimitiveBuilder,
};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Decimal128Type, Decimal256Type, FieldRef, Float64Type,
    Int64Type, UInt64Type,
};
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::{Accumulator, WindowFrame, WindowFrameUnits};

/// A window expr that takes the form of an aggregate function that
/// can be incrementally computed over sliding windows.
///
/// See comments on [`WindowExpr`] for more details.
#[derive(Debug)]
pub struct SlidingAggregateWindowExpr {
    aggregate: Arc<AggregateFunctionExpr>,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: Vec<PhysicalSortExpr>,
    window_frame: Arc<WindowFrame>,
    filter: Option<Arc<dyn PhysicalExpr>>,
}

impl SlidingAggregateWindowExpr {
    /// Create a new (sliding) aggregate window function expression.
    pub fn new(
        aggregate: Arc<AggregateFunctionExpr>,
        partition_by: &[Arc<dyn PhysicalExpr>],
        order_by: &[PhysicalSortExpr],
        window_frame: Arc<WindowFrame>,
        filter: Option<Arc<dyn PhysicalExpr>>,
    ) -> Self {
        Self {
            aggregate,
            partition_by: partition_by.to_vec(),
            order_by: order_by.to_vec(),
            window_frame,
            filter,
        }
    }

    /// Get the [AggregateFunctionExpr] of this object.
    pub fn get_aggregate_expr(&self) -> &AggregateFunctionExpr {
        &self.aggregate
    }

    /// Like plain windows, expressions() does not include the FILTER predicate.
    pub fn has_filter(&self) -> bool {
        self.filter.is_some()
    }

    /// Arguments are evaluated before the trial. Only a single completed
    /// value, without per-row diagnostics, may use the sliding shortcut.
    pub fn direct_sliding_input(&self) -> bool {
        self.filter.is_none() && self.window_frame.exclusion.is_none()
            && !self.aggregate.is_distinct() && self.order_by.len() <= 1
            && matches!(self.window_frame.units, WindowFrameUnits::Rows | WindowFrameUnits::Range)
            && matches!(self.expressions().as_slice(), [arg]
                if arg.as_any().is::<crate::expressions::Literal>()
                    || Self::direct_column(arg.as_ref()).is_some())
    }

    pub(super) fn can_roll(&self, keys: &[ArrayRef]) -> bool {
        if !self.direct_sliding_input() {
            return false;
        }
        match self.window_frame.units {
            WindowFrameUnits::Rows => true,
            WindowFrameUnits::Range => matches!(keys, [key] if key.data_type().is_integer()
                || matches!(key.data_type(), DataType::Decimal32(..) | DataType::Decimal64(..)
                    | DataType::Decimal128(..) | DataType::Decimal256(..)
                    | DataType::Date32 | DataType::Date64 | DataType::Timestamp(..)
                    | DataType::Float32 | DataType::Float64)),
            _ => false,
        }
    }

    /// Identify a column through metadata-only presentations.
    pub fn direct_column(mut expr: &dyn PhysicalExpr) -> Option<usize> {
        while let Some(call) = expr.as_any().downcast_ref::<crate::ScalarFunctionExpr>() {
            let [input] = call.args() else { return None };
            if call.fun().inner().execution_role(1) != datafusion_expr::ScalarExecutionRole::ValuePassthrough {
                return None;
            }
            expr = input.as_ref();
        }
        expr.as_any().downcast_ref::<crate::expressions::Column>().map(|col| col.index())
    }

    pub(super) fn rolling_frames(
        &self,
        value: &ArrayRef,
        accumulator: &mut dyn Accumulator,
        last: &mut Range<usize>,
        rows: Range<usize>,
        frames: datafusion_expr::RollingFrames<'_>,
    ) -> Result<Option<ArrayRef>> {
        if !frames.fits(value.len(), &rows, last) {
            return Ok(None);
        }
        let field = self.aggregate.field();
        let output = field.data_type();
        if let Some(result) = accumulator.try_rolling_frames(
            value, rows, Some(frames), last.clone(),
        )? {
            if result.len() != frames.len() || result.data_type() != output {
                return internal_err!("Rolling aggregate changed its output shape");
            }
            *last = frames.at(frames.len() - 1);
            return Ok(Some(result));
        }
        if self.window_frame.units != WindowFrameUnits::Rows {
            return Ok(None);
        }
        // The typed view fallback cannot restart an accumulator or
        // supply its default value. Leave these transitions to the caller.
        // Constant offsets move by one before clipping. Nonempty first
        // and last frames imply a nonempty interior, and the first adjacent
        // pair distinguishes singleton frames from overlapping frames.
        let first = frames.at(0);
        if first.is_empty() || frames.at(frames.len() - 1).is_empty()
            || (!last.is_empty() && first.start >= last.end)
            || (frames.len() > 1 && frames.at(1).start >= first.end)
        {
            return Ok(None);
        }
        if !matches!(output, DataType::FixedSizeBinary(_) | DataType::Int64 | DataType::UInt64
            | DataType::Float64 | DataType::Decimal128(..) | DataType::Decimal256(..))
            || !accumulator.supports_retract_batch()
        {
            return Ok(None);
        }
        macro_rules! run {
            ($ty:ty) => {{
                let Some(input) = value.as_any().downcast_ref::<PrimitiveArray<$ty>>() else {
                    return Ok(None);
                };
                rolling_views(input, accumulator, last, frames, output)
                    .map(Some)
            }};
        }
        match value.data_type() {
            DataType::Decimal128(..) => run!(Decimal128Type),
            DataType::Decimal256(..) => run!(Decimal256Type),
            DataType::Int64 => run!(Int64Type),
            DataType::UInt64 => run!(UInt64Type),
            DataType::Float64 => run!(Float64Type),
            _ => Ok(None),
        }
    }
}

/// Use a typed zero-copy slice and reuse its Arc allocation only while
/// uniquely owned. Accumulators may retain inputs past the call.
fn rolling_views<T: ArrowPrimitiveType>(
    input: &PrimitiveArray<T>,
    accumulator: &mut dyn Accumulator,
    last: &mut Range<usize>,
    frames: datafusion_expr::RollingFrames<'_>,
    output: &DataType,
) -> Result<ArrayRef> {
    let mut slot = Arc::new(input.slice(0, 0));
    let mut view = |offset, len| -> ArrayRef {
        let slice = input.slice(offset, len);
        if let Some(old) = Arc::get_mut(&mut slot) {
            *old = slice;
        } else {
            slot = Arc::new(slice);
        }
        Arc::clone(&slot) as ArrayRef
    };
    let mut next = |frame: &Range<usize>| {
        let (start, end) = (frame.start, frame.end);
        let enter = if last.is_empty() { start } else { last.end };
        if enter < end {
            accumulator.update_batch(&[view(enter, end - enter)])?;
        }
        if !last.is_empty() && start > last.start {
            accumulator.retract_batch(&[view(last.start, start - last.start)])?;
        }
        let result = accumulator.evaluate()?;
        *last = start..end;
        Ok::<_, datafusion_common::DataFusionError>(result)
    };
    macro_rules! primitive {
        ($ty:ty, $variant:ident) => {{
            let mut builder = PrimitiveBuilder::<$ty>::with_capacity(frames.len())
                .with_data_type(output.clone());
            for i in 0..frames.len() {
                let ScalarValue::$variant(value, ..) = next(&frames.at(i))? else {
                    return internal_err!("Sliding window changed its output type");
                };
                builder.append_option(value);
            }
            Ok(Arc::new(builder.finish()) as ArrayRef)
        }};
    }
    match output {
        DataType::FixedSizeBinary(width) => {
            let mut builder = FixedSizeBinaryBuilder::with_capacity(frames.len(), *width);
            for i in 0..frames.len() {
                match next(&frames.at(i))? {
                    ScalarValue::FixedSizeBinary(_, Some(bytes)) => builder.append_value(bytes)?,
                    ScalarValue::FixedSizeBinary(_, None) => builder.append_null(),
                    _ => return internal_err!("Sliding window changed its state type"),
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Int64 => primitive!(Int64Type, Int64),
        DataType::UInt64 => primitive!(UInt64Type, UInt64),
        DataType::Float64 => primitive!(Float64Type, Float64),
        DataType::Decimal128(..) => primitive!(Decimal128Type, Decimal128),
        DataType::Decimal256(..) => primitive!(Decimal256Type, Decimal256),
        _ => unreachable!(),
    }
}

/// Incrementally update window function using the fact that batch is
/// pre-sorted given the sort columns and then per partition point.
///
/// Evaluates the peer group (e.g. `SUM` or `MAX` gives the same results
/// for peers) and concatenate the results.
impl WindowExpr for SlidingAggregateWindowExpr {
    /// Return a reference to Any that can be used for downcasting
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn field(&self) -> Result<FieldRef> {
        Ok(self.aggregate.field())
    }

    fn name(&self) -> &str {
        self.aggregate.name()
    }

    fn expressions(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.aggregate.expressions()
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ArrayRef> {
        self.aggregate_evaluate(batch)
    }

    fn evaluate_stateful(
        &self,
        partition_batches: &PartitionBatches,
        window_agg_state: &mut PartitionWindowAggStates,
    ) -> Result<()> {
        self.aggregate_evaluate_stateful(partition_batches, window_agg_state)
    }

    fn partition_by(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.partition_by
    }

    fn order_by(&self) -> &[PhysicalSortExpr] {
        &self.order_by
    }

    fn get_window_frame(&self) -> &Arc<WindowFrame> {
        &self.window_frame
    }

    fn get_reverse_expr(&self) -> Option<Arc<dyn WindowExpr>> {
        self.aggregate.reverse_expr().map(|reverse_expr| {
            let reverse_window_frame = self.window_frame.reverse();
            if reverse_window_frame.is_ever_expanding() {
                Arc::new(PlainAggregateWindowExpr::new(
                    Arc::new(reverse_expr),
                    &self.partition_by.clone(),
                    &self
                        .order_by
                        .iter()
                        .map(|e| e.reverse())
                        .collect::<Vec<_>>(),
                    Arc::new(self.window_frame.reverse()),
                    self.filter.clone(),
                )) as _
            } else {
                Arc::new(SlidingAggregateWindowExpr::new(
                    Arc::new(reverse_expr),
                    &self.partition_by.clone(),
                    &self
                        .order_by
                        .iter()
                        .map(|e| e.reverse())
                        .collect::<Vec<_>>(),
                    Arc::new(self.window_frame.reverse()),
                    self.filter.clone(),
                )) as _
            }
        })
    }

    fn uses_bounded_memory(&self) -> bool {
        !self.window_frame.end_bound.is_unbounded()
    }

    fn with_new_expressions(
        &self,
        args: Vec<Arc<dyn PhysicalExpr>>,
        partition_bys: Vec<Arc<dyn PhysicalExpr>>,
        order_by_exprs: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Option<Arc<dyn WindowExpr>> {
        debug_assert_eq!(self.order_by.len(), order_by_exprs.len());

        let new_order_by = self
            .order_by
            .iter()
            .zip(order_by_exprs)
            .map(|(req, new_expr)| PhysicalSortExpr {
                expr: new_expr,
                options: req.options,
            })
            .collect();
        Some(Arc::new(SlidingAggregateWindowExpr {
            aggregate: self
                .aggregate
                .with_new_expressions(args, vec![])
                .map(Arc::new)?,
            partition_by: partition_bys,
            order_by: new_order_by,
            window_frame: Arc::clone(&self.window_frame),
            filter: self.filter.clone(),
        }))
    }

    fn create_window_fn(&self) -> Result<WindowFn> {
        Ok(WindowFn::Aggregate(self.get_accumulator()?))
    }
}

impl AggregateWindowExpr for SlidingAggregateWindowExpr {
    fn get_accumulator(&self) -> Result<Box<dyn Accumulator>> {
        self.aggregate.create_sliding_or_plain_accumulator()
    }

    fn filter_expr(&self) -> Option<&Arc<dyn PhysicalExpr>> {
        self.filter.as_ref()
    }

    /// Given current range and the last range, calculates the accumulator
    /// result for the range of interest.
    fn get_aggregate_result_inside_range(
        &self,
        last_range: &Range<usize>,
        cur_range: &Range<usize>,
        value_slice: &[ArrayRef],
        accumulator: &mut Box<dyn Accumulator>,
        filter_mask: Option<&BooleanArray>,
    ) -> Result<ScalarValue> {
        if cur_range.start == cur_range.end {
            if last_range.start < last_range.end {
                if accumulator.supports_retract_batch() {
                    let retract =
                        slice_values(value_slice, last_range.clone(), filter_mask)?;
                    accumulator.retract_batch(&retract)?;
                } else {
                    *accumulator = self.get_accumulator()?;
                }
            }
            return self
                .aggregate
                .default_value(self.aggregate.field().data_type());
        }

        if last_range.start == last_range.end {
            let update = slice_values(value_slice, cur_range.clone(), filter_mask)?;
            accumulator.update_batch(&update)?;
            return accumulator.evaluate();
        }

        if cur_range.start >= last_range.end
            || cur_range.start < last_range.start
            || cur_range.end < last_range.end
            || (cur_range.start > last_range.start
                && !accumulator.supports_retract_batch())
        {
            *accumulator = self.get_accumulator()?;
            let update = slice_values(value_slice, cur_range.clone(), filter_mask)?;
            accumulator.update_batch(&update)?;
            return accumulator.evaluate();
        }

        // A single unfiltered argument needs no heap vector for either
        // delta. Keep the original update-before-retract order.
        if let ([value], None) = (value_slice, filter_mask) {
            if cur_range.end > last_range.end {
                accumulator.update_batch(&[value.slice(last_range.end, cur_range.end - last_range.end)])?;
            }
            if cur_range.start > last_range.start {
                accumulator.retract_batch(&[value.slice(last_range.start, cur_range.start - last_range.start)])?;
            }
            return accumulator.evaluate();
        }

        // Accumulate any new rows that have entered the window:
        if cur_range.end > last_range.end {
            let update =
                slice_values(value_slice, last_range.end..cur_range.end, filter_mask)?;
            accumulator.update_batch(&update)?;
        }

        // Remove rows that have now left the window:
        if cur_range.start > last_range.start {
            let retract = slice_values(
                value_slice,
                last_range.start..cur_range.start,
                filter_mask,
            )?;
            accumulator.retract_batch(&retract)?;
        }
        accumulator.evaluate()
    }

    fn is_constant_in_partition(&self) -> bool {
        false
    }
}

fn slice_values(
    value_slice: &[ArrayRef],
    range: Range<usize>,
    filter_mask: Option<&BooleanArray>,
) -> Result<Vec<ArrayRef>> {
    let len = range.end - range.start;
    let slice_mask = filter_mask.map(|m| m.slice(range.start, len));
    value_slice
        .iter()
        .map(|v| v.slice(range.start, len))
        .map(|arr| match &slice_mask {
            Some(m) => filter_array(&arr, m),
            None => Ok(arr),
        })
        .collect()
}

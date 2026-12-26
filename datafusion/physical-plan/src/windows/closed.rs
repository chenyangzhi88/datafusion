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

//! Evaluation of consecutive, complete partitions of an already sorted input.

use super::{PlainAggregateWindowExpr, StandardWindowExpr, WindowExpr, WindowUDFExpr};
use arrow::array::{
    Array, ArrayBuilder, ArrayRef, Date32Builder, Date64Builder, Decimal128Builder,
    Decimal256Builder, FixedSizeBinaryBuilder, Float64Builder, Int32Builder, Int64Builder, UInt32Array,
    UInt32Builder, UInt64Builder, make_builder,
};
use arrow::compute::{concat, partition, take};
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_expr::{EmitTo, Volatility, WindowFrameBound, WindowFrameUnits};
use datafusion_physical_expr::{PhysicalExpr, expressions::Literal};
use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;
use std::ops::Range;
use std::sync::Arc;

pub(super) fn direct_column(expr: &dyn PhysicalExpr) -> Option<usize> {
    datafusion_physical_expr::window::SlidingAggregateWindowExpr::direct_column(expr)
}

pub(super) fn partition_column(keys: &[PhysicalSortExpr], schema: &Schema) -> Option<usize> {
    let [key] = keys else { return None };
    let column = direct_column(key.expr.as_ref())?;
    let ty = schema.field(column).data_type();
    (ty.is_integer() || matches!(ty, DataType::Date32 | DataType::Date64))
        .then_some(column)
}

fn exact(ty: &DataType) -> bool {
    ty.is_integer() || matches!(ty, DataType::Date32 | DataType::Date64
        | DataType::Decimal128(..) | DataType::Decimal256(..))
}

pub(super) fn grouped(expr: &dyn WindowExpr, schema: &Schema) -> bool {
    let Some(plain) = expr.as_any().downcast_ref::<PlainAggregateWindowExpr>() else {
        return false;
    };
    let agg = plain.get_aggregate_expr();
    let field = agg.field();
    (exact(field.data_type()) || matches!(field.data_type(), DataType::FixedSizeBinary(_)))
        && !agg.is_distinct()
        && !agg.fun().requires_ordered_input()
        && agg.fun().signature().volatility == Volatility::Immutable
        && agg.order_bys().is_empty()
        && plain.is_unfiltered_partition()
        && matches!(agg.expressions().as_slice(), [arg]
            if (direct_column(arg.as_ref()).is_some() || arg.as_any().is::<Literal>())
                && arg.data_type(schema).is_ok_and(|ty| exact(&ty)))
        && agg.groups_accumulator_supported()
}

pub(super) fn eligible(expr: &dyn WindowExpr, schema: &Schema) -> bool {
    let frame = expr.get_window_frame();
    if frame.exclusion.is_some() || !matches!(&frame.start_bound,
        WindowFrameBound::Preceding(n) if n.is_null())
        || !matches!(frame.units, WindowFrameUnits::Rows | WindowFrameUnits::Range)
        || !(frame.end_bound == WindowFrameBound::CurrentRow || frame.end_bound.is_unbounded())
        || !expr.order_by().iter().all(|key| direct_column(key.expr.as_ref()).is_some())
    {
        return false;
    }
    // Use the selected evaluator, never the SQL or display name. The
    // bounded, causal, nullary case includes ROW_NUMBER and RANK/DENSE_RANK.
    if let Some(standard) = expr.as_any().downcast_ref::<StandardWindowExpr>()
        && let Some(udf) = standard.get_standard_func_expr().as_any().downcast_ref::<WindowUDFExpr>()
        && udf.args().is_empty()
    {
        return !udf.ignore_nulls && udf.fun().signature().volatility == Volatility::Immutable
            && expr.expressions().is_empty()
            && expr.field().is_ok_and(|f| f.data_type() == &DataType::UInt64)
            && expr.order_by().iter().all(|key| key.expr.data_type(schema).is_ok_and(|ty|
                exact(&ty) || matches!(ty, DataType::Binary | DataType::LargeBinary
                    | DataType::Utf8 | DataType::LargeUtf8 | DataType::FixedSizeBinary(_))))
            && standard.get_standard_func_expr().create_evaluator().is_ok_and(|eval|
                eval.supports_bounded_execution() && eval.is_causal() && !eval.uses_window_frame());
    }
    if !expr.order_by().iter().all(|key| key.expr.data_type(schema).is_ok_and(|ty| exact(&ty))) {
        return false;
    }
    if let Some(plain) = expr.as_any().downcast_ref::<PlainAggregateWindowExpr>() {
        if plain.is_unfiltered_partition() {
            return grouped(expr, schema);
        }
        let agg = plain.get_aggregate_expr();
        // Only lossless, unordered exact state carriers. A full inverse
        // must restore the initial state before starting the next partition.
        return !plain.has_filter() && !agg.is_distinct()
            && !agg.fun().requires_ordered_input()
            && agg.fun().signature().volatility == Volatility::Immutable
            && agg.order_bys().is_empty()
            && frame.end_bound == WindowFrameBound::CurrentRow
            && !expr.order_by().is_empty()
            && matches!(agg.field().data_type(), DataType::FixedSizeBinary(_))
            && matches!(agg.expressions().as_slice(), [arg] if direct_column(arg.as_ref()).is_some()
                && arg.data_type(schema).is_ok_and(|ty| matches!(ty, DataType::Int64 | DataType::UInt64 | DataType::Decimal128(..))))
            && agg.groups_accumulator_supported();
    }
    let Some(standard) = expr.as_any().downcast_ref::<StandardWindowExpr>() else {
        return false;
    };
    let Some(udf) = standard.get_standard_func_expr().as_any().downcast_ref::<WindowUDFExpr>() else {
        return false;
    };
    // Keep the selected evaluator, including its default handling. An
    // arbitrary expression (including a cast) must keep its old granularity.
    if udf.ignore_nulls || udf.fun().signature().volatility != Volatility::Immutable
        || !udf.args().iter().all(|arg| direct_column(arg.as_ref()).is_some() || arg.as_any().is::<Literal>())
    {
        return false;
    }
    let args = expr.expressions();
    // A validated NTH_VALUE position is a literal, not a second value
    // column. Only the first argument is gathered from each frame.
    let args = match args.as_slice() {
        [value, n] if n.as_any().is::<Literal>()
            && expr.field().is_ok_and(|f| standard.can_take_frame_values(f.data_type())) =>
        {
            std::slice::from_ref(value)
        }
        args => args,
    };
    !args.is_empty()
        && args.iter().all(|arg| direct_column(arg.as_ref()).is_some())
        && expr.field().is_ok_and(|field| {
            (matches!(field.data_type(), DataType::Int32 | DataType::Int64 | DataType::UInt32
                | DataType::UInt64 | DataType::Date32 | DataType::Date64
                | DataType::Decimal128(..) | DataType::Decimal256(..))
                || (*field.data_type() == DataType::Float64
                    && standard.can_take_frame_values(field.data_type())))
                && args.iter().all(|arg| arg.data_type(schema).is_ok_and(|ty| &ty == field.data_type()))
        })
}

// Dense partition numbers are already group IDs. EmitTo::All empties the
// existing accumulator, so a materialized window can reuse it across chunks.
pub(super) fn totals(
    plain: &PlainAggregateWindowExpr,
    batch: &RecordBatch,
    ranges: &[Range<usize>],
    batch_size: usize,
    memory: &MemoryReservation,
    groups: &mut dyn datafusion_expr::GroupsAccumulator,
) -> Result<ArrayRef> {
    let agg = plain.get_aggregate_expr();
    // Keep COUNT(literal) bounded even when WindowAggExec materialized
    // millions of rows. A direct column only borrows the input array.
    let value = agg.expressions()[0].evaluate(batch)?;
    let scratch = memory.new_empty();
    let literal_width = match &value {
        datafusion_expr::ColumnarValue::Scalar(v) => v.data_type().primitive_width().unwrap_or(0) + 1,
        _ => 0,
    };
    let batch_size = batch_size.min(u32::MAX as usize);
    let mut output = Vec::new();
    let mut first = 0;
    while first < ranges.len() {
        let start = ranges[first].start;
        if ranges[first].len() > batch_size {
            // An oversized partition needs neither dense IDs nor a gather.
            output.push(plain.evaluate(&batch.slice(start, ranges[first].len()))?);
            first += 1;
            continue;
        }
        let mut end = first + 1;
        while end < ranges.len() && ranges[end].end - start <= batch_size {
            end += 1;
        }
        let chunk = &ranges[first..end];
        let rows = chunk.last().unwrap().end - start;
        let bytes = rows.saturating_mul(size_of::<usize>() + size_of::<u32>() + literal_width);
        scratch.try_resize(bytes.saturating_add(groups.size()))?;
        let mut ids = Vec::with_capacity(rows);
        if chunk.len() == rows {
            ids.extend(0..rows);
        } else {
            for (id, range) in chunk.iter().enumerate() {
                ids.resize(range.end - start, id);
            }
        }
        let input = match &value {
            datafusion_expr::ColumnarValue::Array(a) => a.slice(start, rows),
            datafusion_expr::ColumnarValue::Scalar(v) => v.to_array_of_size(rows)?,
        };
        groups.update_batch(&[input], &ids, None, chunk.len())?;
        scratch.try_resize(bytes.saturating_add(groups.size()))?;
        let values = groups.evaluate(EmitTo::All)?;
        if chunk.len() == rows {
            output.push(values);
        } else {
            scratch.try_grow(values.get_array_memory_size())?;
            let indices = UInt32Array::from_iter_values(ids.into_iter().map(|id| id as u32));
            output.push(take(values.as_ref(), &indices, None)?);
        }
        first = end;
    }
    if output.len() == 1 {
        return Ok(output.pop().unwrap());
    }
    Ok(concat(&output.iter().map(AsRef::as_ref).collect::<Vec<_>>())?)
}

fn append(builder: &mut dyn ArrayBuilder, value: ScalarValue) -> Result<()> {
    macro_rules! push {
        ($ty:ty, $value:expr) => {
            builder.as_any_mut().downcast_mut::<$ty>()
                .ok_or_else(|| datafusion_common::internal_datafusion_err!("Window output type changed"))?
                .append_option($value)
        };
    }
    match value {
        ScalarValue::Int32(v) => push!(Int32Builder, v),
        ScalarValue::Int64(v) => push!(Int64Builder, v),
        ScalarValue::Float64(v) => push!(Float64Builder, v),
        ScalarValue::UInt32(v) => push!(UInt32Builder, v),
        ScalarValue::UInt64(v) => push!(UInt64Builder, v),
        ScalarValue::Date32(v) => push!(Date32Builder, v),
        ScalarValue::Date64(v) => push!(Date64Builder, v),
        ScalarValue::Decimal128(v, ..) => push!(Decimal128Builder, v),
        ScalarValue::Decimal256(v, ..) => push!(Decimal256Builder, v),
        ScalarValue::FixedSizeBinary(_, v) => {
            let Some(out) = builder.as_any_mut().downcast_mut::<FixedSizeBinaryBuilder>() else {
                return internal_err!("Window state type changed");
            };
            if let Some(bytes) = v {
                out.append_value(bytes)?;
            } else {
                out.append_null();
            }
        }
        _ => return internal_err!("Unexpected complete window output"),
    }
    Ok(())
}

// The selected evaluator owns offset direction, the default value and
// NULL propagation. Copy its typed result into the common batch builder
// without a ScalarValue per row or retaining an array per partition.
fn append_partition(builder: &mut dyn ArrayBuilder, column: &ArrayRef) -> Result<()> {
    use arrow::array::{AsArray, PrimitiveBuilder};
    use arrow::datatypes::*;
    macro_rules! copy {
        ($ty:ty) => {{
            let values = column.as_primitive::<$ty>();
            let out = builder.as_any_mut().downcast_mut::<PrimitiveBuilder<$ty>>()
                .ok_or_else(|| datafusion_common::internal_datafusion_err!("Window output type changed"))?;
            if values.null_count() == 0 {
                out.append_slice(values.values());
            } else {
                for value in values {
                    out.append_option(value);
                }
            }
        }};
    }
    match column.data_type() {
        DataType::Int32 => copy!(Int32Type),
        DataType::Int64 => copy!(Int64Type),
        DataType::UInt32 => copy!(UInt32Type),
        DataType::UInt64 => copy!(UInt64Type),
        DataType::Date32 => copy!(Date32Type),
        DataType::Date64 => copy!(Date64Type),
        DataType::Decimal128(..) => copy!(Decimal128Type),
        DataType::Decimal256(..) => copy!(Decimal256Type),
        DataType::FixedSizeBinary(_) => {
            let out = builder.as_any_mut().downcast_mut::<FixedSizeBinaryBuilder>()
                .ok_or_else(|| datafusion_common::internal_datafusion_err!("Window state type changed"))?;
            let states = column.as_any().downcast_ref::<arrow::array::FixedSizeBinaryArray>()
                .ok_or_else(|| datafusion_common::internal_datafusion_err!("Expected fixed states"))?;
            for value in states.iter() {
                match value {
                    Some(bytes) => out.append_value(bytes)?,
                    None => out.append_null(),
                }
            }
        }
        _ => return internal_err!("Unsupported complete partition result"),
    }
    Ok(())
}

// Reserve before touching a carried partition. A tight budget must not
// turn a newly eligible value window into a peer-buffer admission error.
pub(super) fn admit_value_peers(
    expressions: &[Arc<dyn WindowExpr>],
    rows: usize,
    memory: &MemoryReservation,
) -> bool {
    !expressions.iter().any(|expr| {
        let frame = expr.get_window_frame();
        !expr.order_by().is_empty()
            && frame.units == WindowFrameUnits::Range
            && frame.end_bound == WindowFrameBound::CurrentRow
            && expr.as_any().downcast_ref::<StandardWindowExpr>().is_some_and(|standard| {
                expr.field().is_ok_and(|field| standard.can_take_frame_values(field.data_type()))
            })
    }) || reserve_peers(rows, memory).is_ok()
}

fn reserve_peers(rows: usize, memory: &MemoryReservation) -> Result<()> {
    memory.try_resize(rows.saturating_mul(size_of::<Range<usize>>() + 1))
}

// Only unbounded prefixes pass eligibility. For RANGE, compare adjacent
// (partition, order...) tuples once, including NULL peers at either edge.
pub(super) fn evaluate(
    expr: &dyn WindowExpr,
    batch: &RecordBatch,
    ranges: &[Range<usize>],
    keys: &mut Vec<ArrayRef>,
    peer_ranges: &mut Vec<Range<usize>>,
    memory: &MemoryReservation,
) -> Result<ArrayRef> {
    let plain = expr.as_any().downcast_ref::<PlainAggregateWindowExpr>();
    if let Some(plain) = plain.filter(|p| p.is_unfiltered_partition()) {
        let mut groups = plain.get_aggregate_expr().create_groups_accumulator()?;
        return totals(plain, batch, ranges, batch.num_rows(), memory, groups.as_mut());
    }
    let mut args = expr.evaluate_args(batch)?;
    let field = expr.field()?;
    let frame = expr.get_window_frame();
    let standard = expr.as_any().downcast_ref::<StandardWindowExpr>();
    let mut evaluator = standard.map(|s| s.get_standard_func_expr().create_evaluator()).transpose()?;
    let uses_frame = evaluator.as_ref().is_none_or(|e| e.uses_window_frame());
    let whole = frame.end_bound.is_unbounded()
        || (frame.units == WindowFrameUnits::Range && expr.order_by().is_empty());
    let peers = uses_frame && !whole && frame.units == WindowFrameUnits::Range;
    let needs_order = evaluator.as_ref().is_some_and(|e| e.uses_window_frame() || e.include_rank());
    // Only direct columns with identical ordering are admitted together.
    // A shift alone never evaluates unused ORDER BY columns.
    if (peers || needs_order) && keys.len() == 1 && !expr.order_by().is_empty() {
        keys.extend(expr.order_by_columns(batch)?.into_iter().map(|c| c.values));
    }
    let rank = evaluator.as_ref().is_some_and(|e| e.include_rank());
    if (peers || rank) && peer_ranges.is_empty() {
        reserve_peers(batch.num_rows(), memory)?;
        *peer_ranges = partition(keys)?.ranges();
    }
    if let Some(standard) = standard.filter(|_| args.is_empty() && !uses_frame) {
        // One partition can return its native column without a second buffer.
        let mut builder = UInt64Builder::with_capacity(if ranges.len() == 1 { 0 } else { batch.num_rows() });
        let mut remaining = peer_ranges.as_mut_slice();
        for range in ranges {
            let mut eval = match evaluator.take() {
                Some(first) => first,
                None => standard.get_standard_func_expr().create_evaluator()?,
            };
            let column = if rank {
                // The leading partition key prevents a peer group straddling
                // two partitions. Rebase in place for the evaluator, then
                // restore the shared boundaries for subsequent expressions.
                let n = remaining.iter().take_while(|peer| peer.end <= range.end).count();
                let (local, rest) = remaining.split_at_mut(n);
                remaining = rest;
                for peer in &mut *local {
                    peer.start -= range.start;
                    peer.end -= range.start;
                }
                let result = eval.evaluate_all_with_rank(range.len(), local);
                for peer in local {
                    peer.start += range.start;
                    peer.end += range.start;
                }
                result?
            } else {
                eval.evaluate_all(&[], range.len())?
            };
            if column.len() != range.len() || column.data_type() != field.data_type() {
                return internal_err!("Window result shape changed");
            }
            if ranges.len() == 1 {
                return Ok(column);
            }
            append_partition(&mut builder, &column)?;
        }
        return Ok(Arc::new(builder.finish()));
    }
    if needs_order {
        args.extend_from_slice(&keys[1..]);
    }
    // RANGE with no ties has precisely the same update sequence as ROWS.
    let singleton_steps = !whole && (!peers || peer_ranges.len() == batch.num_rows());
    // Only one partition's temporary result is live alongside the output.
    // Reserve once per batch. A tight budget keeps the scalar loop.
    let temporary = memory.new_empty();
    let bulk = ((!uses_frame && !rank) || (plain.is_some() && !whole))
        && ranges.iter().map(|r| r.len()).max().is_some_and(|rows| {
            let width = match field.data_type() {
                DataType::FixedSizeBinary(n) => *n as usize,
                ty => ty.primitive_width().unwrap_or(0),
            };
            // A non-NULL shift default can also require a padded array.
            let bytes = rows.saturating_mul(width + 1).saturating_add(128);
            rows > 1 && width != 0 && temporary.try_grow(bytes.saturating_mul(2)).is_ok()
        });
    // A tie in another partition does not change this prefix. Both
    // cursors advance monotonically, including across bulk partitions.
    let mut ties = peer_ranges.iter().filter(|peer| peer.len() > 1).peekable();
    let mut peer_ranges = peer_ranges.iter();
    let mut peer_end = 0;
    let mut end_at = |row: usize, end: usize| {
        if whole {
            end
        } else if !singleton_steps {
            while row >= peer_end {
                peer_end = peer_ranges.next().unwrap().end;
            }
            peer_end
        } else {
            row + 1
        }
    };

    // The shared peer ranges include the partition key. Keep indices in
    // batch coordinates and gather once, even for many tiny partitions.
    if let Some(standard) = standard
        && standard.can_take_frame_values(field.data_type())
        && batch.num_rows() <= u32::MAX as usize
        && temporary.try_grow(batch.num_rows().saturating_mul(5).saturating_add(128)).is_ok()
    {
        let mut indices = UInt32Builder::with_capacity(batch.num_rows());
        for range in ranges {
            for row in range.clone() {
                let frame = range.start..end_at(row, range.end);
                indices.append_option(standard.frame_value_index(&frame));
            }
        }
        return Ok(take(args[0].as_ref(), &indices.finish(), None)?);
    }
    let mut output = make_builder(field.data_type(), batch.num_rows());
    if let Some(standard) = standard {
        let mut values = Vec::with_capacity(args.len());
        for range in ranges {
            // Evaluators can retain partition-local state. The evaluator
            // contract has no reset; only the argument and output buffers span partitions.
            let mut eval = match evaluator.take() {
                Some(first) => first,
                None => standard.get_standard_func_expr().create_evaluator()?,
            };
            values.clear();
            values.extend(args.iter().map(|a| a.slice(range.start, range.len())));
            if bulk && eval.supports_bounded_execution() && range.len() > 1 {
                let column = eval.evaluate_all(&values, range.len())?;
                if column.len() != range.len() || column.data_type() != field.data_type() {
                    return internal_err!("Window result shape changed");
                }
                append_partition(output.as_mut(), &column)?;
                continue;
            }
            for row in range.clone() {
                let frame = if uses_frame {
                    0..end_at(row, range.end) - range.start
                } else {
                    eval.get_range(row - range.start, range.len())?
                };
                append(output.as_mut(), eval.evaluate(&values, &frame)?)?;
            }
        }
    } else {
        let agg = plain.unwrap().get_aggregate_expr();
        let mut acc = agg.create_accumulator()?;
        for (i, range) in ranges.iter().enumerate() {
            let partition = args[0].slice(range.start, range.len());
            let mut singleton_partition = || {
                while ties.peek().is_some_and(|peer| peer.end <= range.start) {
                    ties.next();
                }
                ties.peek().is_none_or(|peer| peer.start >= range.end)
            };
            if bulk && range.len() > 1 && (singleton_steps || singleton_partition())
                && let Some(column) = acc.try_rolling_frames(
                    &partition, 0..range.len(), None, 0..0,
                )?
            {
                if column.len() != range.len() || column.data_type() != field.data_type() {
                    return internal_err!("Window result shape changed");
                }
                append_partition(output.as_mut(), &column)?;
            } else {
                let mut last = range.start;
                for row in range.clone() {
                    let end = end_at(row, range.end);
                    if end > last {
                        acc.update_batch(&[args[0].slice(last, end - last)])?;
                        last = end;
                    }
                    append(output.as_mut(), acc.evaluate()?)?;
                }
            }
            if i + 1 < ranges.len() {
                if acc.supports_retract_batch() {
                    acc.retract_batch(&[partition])?;
                } else {
                    acc = agg.create_accumulator()?;
                }
            }
        }
    }
    Ok(output.finish())
}

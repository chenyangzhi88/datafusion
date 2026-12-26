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

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array};
use arrow::compute::SortOptions;
use datafusion_common::utils::{compare_rows, get_row_at_idx, search_in_slice};
use datafusion_common::{Result, ScalarValue};

use crate::window_state::WindowFrameContext;
use crate::{WindowFrame, WindowFrameBound, WindowFrameUnits};

#[test]
fn double_range_matches_scalar_search_on_sliced_keys() -> Result<()> {
    for descending in [false, true] {
        for nulls_first in [false, true] {
            let sort = SortOptions { descending, nulls_first };
            let mut data = vec![
                Some(-3.), Some(-3.), Some(-0.), Some(0.), Some(3.), Some(3.),
                Some(6.), Some(f64::from_bits(0x7ff8_0000_0000_0042)),
            ];
            if descending {
                data.reverse();
            }
            if nulls_first {
                data.splice(..0, [None, None]);
            } else {
                data.extend([None, None]);
            }
            data.insert(0, Some(123.));
            let col: ArrayRef = Arc::new(Float64Array::from(data).slice(1, 10));
            let columns = [col];
            for following in [false, true] {
                let delta = ScalarValue::Float64(Some(3.));
                let frame = WindowFrame::new_bounds(
                    WindowFrameUnits::Range,
                    WindowFrameBound::Preceding(delta.clone()),
                    if following {
                        WindowFrameBound::Following(delta.clone())
                    } else {
                        WindowFrameBound::CurrentRow
                    },
                );
                let mut ctx = WindowFrameContext::new(Arc::new(frame), vec![sort]);
                let mut last = 0..0;
                for row in 0..columns[0].len() {
                    let key = get_row_at_idx(&columns, row)?;
                    let index = |left: bool, cursor: usize| -> Result<usize> {
                        let target = if key[0].is_null() || (!left && !following) {
                            key[0].clone()
                        } else if left == descending {
                            key[0].add(&delta)?
                        } else {
                            key[0].sub(&delta)?
                        };
                        search_in_slice(&columns, &[target], |x, y| {
                            let order = compare_rows(x, y, &[sort])?;
                            Ok(if left { order.is_lt() } else { order.is_le() })
                        }, cursor, columns[0].len())
                    };
                    let expected = index(true, last.start)?..index(false, last.end)?;
                    let actual = ctx.calculate_range(&columns, &last, columns[0].len(), row)?;
                    assert_eq!(actual, expected, "{sort:?} row={row}, following={following}");
                    last = actual;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn open_primitive_partition_compacts_only_after_linear_work() -> Result<()> {
    use crate::window_state::{COPIED_ROWS, PartitionBatchState};
    use arrow::array::{Array, Int64Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema};

    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    let mut state = PartitionBatchState::new(schema.clone());
    let before = COPIED_ROWS.with(|c| c.get());
    let mut base = 0;
    let value = |i: usize| (i % 7 != 0).then_some(i as i64);
    const STEP: usize = 513;
    const N: usize = STEP * 2048;
    for end in (STEP..=N).step_by(STEP) {
        let column = Int64Array::from_iter(std::iter::once(None).chain((end - STEP..end).map(value)));
        let next = RecordBatch::try_new(schema.clone(), vec![Arc::new(column.slice(1, STEP))])?;
        state.extend(&next)?;
        base += state.compact_prefix(end.saturating_sub(base + 300_000), |_| Ok(()))?;
        let values = state.record_batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(values.len(), end - base);
        for i in [0, values.len() / 2, values.len() - 1] {
            assert_eq!(values.is_valid(i).then(|| values.value(i)), value(base + i));
        }
    }
    let copied = COPIED_ROWS.with(|c| c.get()) - before;
    assert!((N..=8 * N).contains(&copied), "{copied}");
    Ok(())
}

#[test]
fn checked_rolling_intervals_match_rows_and_reject_invalid_cursors() -> Result<()> {
    use crate::RollingFrames;
    for (left, right) in [(-7, -2), (-4, 0), (-2, 3), (0, 0), (1, 4)] {
        let bound = |n: isize| match n {
            0 => WindowFrameBound::CurrentRow,
            n if n < 0 => WindowFrameBound::Preceding(ScalarValue::UInt64(Some((-n) as u64))),
            n => WindowFrameBound::Following(ScalarValue::UInt64(Some(n as u64))),
        };
        let frame = WindowFrame::new_bounds(WindowFrameUnits::Rows, bound(left), bound(right));
        let mut ctx = WindowFrameContext::new(Arc::new(frame), vec![]);
        let batch = RollingFrames::fixed(3..8195, 8195, left, right).unwrap();
        for i in 0..batch.len() {
            assert_eq!(batch.at(i), ctx.calculate_range(&[], &(0..0), 8195, i + 3)?);
        }
    }
    for invalid in [[0..2, 1..4], [1..2, 0..2], [0..3, 0..2], [0..1, std::ops::Range { start: 2, end: 1 }]] {
        assert!(RollingFrames::ranges(0..2, 3, &invalid).is_none());
    }
    assert!(RollingFrames::fixed(0..4, 3, 0, 0).is_none());
    assert!(RollingFrames::fixed(0..3, 3, 1, -1).is_none());
    let ok = RollingFrames::fixed(0..3, 3, 0, 1).unwrap();
    assert!(!ok.fits(3, &(0..3), &(0..3)));
    assert!(!ok.fits(2, &(0..3), &(0..0)));
    Ok(())
}

#[test]
fn native_range_edges_include_peers_and_fixed_time_offsets() -> Result<()> {
    use arrow::array::{Date32Array, Decimal128Array, Decimal256Array, Int32Array, TimestampMicrosecondArray};
    use arrow::datatypes::i256;
    for descending in [false, true] {
        let mut keys = [1_i32, 2, 2, 7];
        if descending { keys.reverse(); }
        let days = ScalarValue::new_interval_dt(1, 0);
        let cases: [(ArrayRef, ScalarValue); 5] = [
            (Arc::new(Int32Array::from_iter_values(keys)), ScalarValue::Int32(Some(1))),
            (Arc::new(Decimal128Array::from_iter_values(keys.map(i128::from))
                .with_precision_and_scale(18, 1)?), ScalarValue::Decimal128(Some(1), 18, 1)),
            (Arc::new(Decimal256Array::from_iter_values(keys.map(|k| i256::from_i128(i128::from(k))))
                .with_precision_and_scale(52, 5)?), ScalarValue::Decimal256(Some(i256::from_i128(1)), 52, 5)),
            (Arc::new(Date32Array::from_iter_values(keys)), days.clone()),
            (Arc::new(TimestampMicrosecondArray::from_iter_values(keys.map(|k| i64::from(k) * 86_400_000_000))), days),
        ];
        let expected = if descending { [0..1, 1..4, 1..4, 1..4] } else { [0..3, 0..3, 0..3, 3..4] };
        for (key, step) in cases {
            let frame = WindowFrame::new_bounds(WindowFrameUnits::Range,
                WindowFrameBound::Preceding(step.clone()), WindowFrameBound::Following(step));
            let mut ctx = WindowFrameContext::new(Arc::new(frame), vec![SortOptions { descending, nulls_first: true }]);
            let mut last = 0..0;
            for (i, range) in expected.iter().enumerate() {
                last = ctx.calculate_range(std::slice::from_ref(&key), &last, 4, i)?;
                assert_eq!(&last, range, "{:?}", key.data_type());
            }
        }
    }
    Ok(())
}

#[test]
fn sliding_compaction_releases_capacity_and_refuses_invalid_pruning() -> Result<()> {
    use crate::window_state::PartitionBatchState;
    use arrow::array::{Int64Array, RecordBatch};
    let batch = RecordBatch::try_from_iter([("k",
        Arc::new(Int64Array::from_iter_values(0..8192)) as ArrayRef)])?;
    let mut state = PartitionBatchState::new_with_batch(batch);
    let initial = state.record_batch.get_array_memory_size();
    assert_eq!(state.compact_prefix(8193, |_| unreachable!())?, 0);
    let mut admitted = 0;
    assert_eq!(state.compact_prefix(6144, |n| { admitted += n; Ok(()) })?, 6144);
    assert_eq!(state.record_batch.num_rows(), 2048);
    assert!(admitted >= 2048 * 8);
    assert!(state.record_batch.get_array_memory_size() < initial / 2);
    Ok(())
}

#[test]
fn date64_range_uses_arrow_calendar_arithmetic_for_subday_and_non_midnight() -> Result<()> {
    use arrow::array::Date64Array;
    const HOUR: i64 = 3_600_000;
    for (keys, step) in [
        ([0, HOUR], ScalarValue::new_interval_dt(0, HOUR as i32)),
        ([HOUR, 25 * HOUR], ScalarValue::new_interval_dt(1, 0)),
    ] {
        for descending in [false, true] {
            let mut sorted = keys;
            if descending { sorted.reverse(); }
            let columns = [Arc::new(Date64Array::from(sorted.to_vec())) as ArrayRef];
            let sort = SortOptions { descending, nulls_first: true };
            let frame = WindowFrame::new_bounds(WindowFrameUnits::Range,
                WindowFrameBound::CurrentRow, WindowFrameBound::Following(step.clone()));
            let mut ctx = WindowFrameContext::new(Arc::new(frame), vec![sort]);
            let mut last = 0..0;
            for row in 0..sorted.len() {
                let current = ScalarValue::Date64(Some(sorted[row]));
                let target = if descending { current.sub(&step)? } else { current.add(&step)? };
                let end = search_in_slice(&columns, &[target], |x, y| {
                    Ok(compare_rows(x, y, &[sort])?.is_le())
                }, last.end, sorted.len())?;
                last = ctx.calculate_range(&columns, &last, sorted.len(), row)?;
                assert_eq!(last, row..end, "{sorted:?}, {step:?}");
                if !descending && row == 0 {
                    assert_eq!(last, 0..1);
                }
            }
        }
    }
    Ok(())
}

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

use super::super::PrimitiveDistinctCountAccumulator;
use arrow::array::{ArrayRef, Date32Array, Int64Array, UInt64Array};
use arrow::datatypes::{DataType, Date32Type, Int64Type, UInt64Type};
use datafusion_common::ScalarValue;
use datafusion_expr_common::accumulator::Accumulator;

#[test]
fn dates_expand_both_ways_and_merge_the_original_list_state() {
    let mut acc = PrimitiveDistinctCountAccumulator::<Date32Type>::new(&DataType::Date32);
    let empty_size = acc.size();
    let nulls: ArrayRef = Arc::new(Date32Array::from(vec![None; 128]));
    acc.update_batch(&[nulls.slice(0, 0)]).unwrap();
    acc.update_batch(&[nulls]).unwrap();
    assert_eq!(acc.evaluate().unwrap(), ScalarValue::Int64(Some(0)));
    for start in [0, -64, 64] {
        let dates: ArrayRef = Arc::new(Date32Array::from_iter(
            (0..257).map(|i| (i % 7 != 0).then_some(start + i % 64)),
        ));
        acc.update_batch(&[dates.slice(1, 256)]).unwrap();
    }
    assert_eq!(acc.evaluate().unwrap(), ScalarValue::Int64(Some(192)));
    if usize::BITS >= 64 {
        assert!((24..=64).contains(&(acc.size() - empty_size)));
    }
    let state = acc.state().unwrap()[0].to_array_of_size(1).unwrap();
    let mut merged = PrimitiveDistinctCountAccumulator::<Date32Type>::new(&DataType::Date32);
    merged.merge_batch(&[state.clone()]).unwrap();
    merged.update_batch(&[Arc::new(Date32Array::from(vec![i32::MIN, -64, 127]))]).unwrap();
    merged.merge_batch(&[state]).unwrap();
    assert_eq!(merged.evaluate().unwrap(), ScalarValue::Int64(Some(193)));
}

#[test]
fn signed_and_unsigned_extremes_survive_bitmap_fallback() {
    let mut signed = PrimitiveDistinctCountAccumulator::<Int64Type>::new(&DataType::Int64);
    signed.update_batch(&[Arc::new(Int64Array::from([i64::MIN, i64::MIN + 1].repeat(64)))]).unwrap();
    signed.update_batch(&[Arc::new(Int64Array::from(vec![i64::MAX, i64::MIN]))]).unwrap();
    assert_eq!(signed.evaluate().unwrap(), ScalarValue::Int64(Some(3)));
    let mut unsigned = PrimitiveDistinctCountAccumulator::<UInt64Type>::new(&DataType::UInt64);
    unsigned.update_batch(&[Arc::new(UInt64Array::from([u64::MAX, u64::MAX - 64].repeat(64)))]).unwrap();
    let state = unsigned.state().unwrap()[0].to_array_of_size(1).unwrap();
    unsigned.update_batch(&[Arc::new(UInt64Array::from(vec![0, u64::MAX]))]).unwrap();
    unsigned.merge_batch(&[state]).unwrap();
    assert_eq!(unsigned.evaluate().unwrap(), ScalarValue::Int64(Some(3)));
}

#[test]
fn sliced_blocks_skip_null_prefix_and_preserve_sparse_tail() {
    for nullable in [false, true] {
        let mut acc = PrimitiveDistinctCountAccumulator::<Int64Type>::new(&DataType::Int64);
        let mut input = vec![Some(999)];
        input.extend(vec![(!nullable).then_some(-1); 64]);
        input.extend((-32..32).map(Some));
        input.extend([Some(i64::MAX), Some(i64::MIN), Some(999)]);
        let array: ArrayRef = Arc::new(Int64Array::from(input));
        acc.update_batch(&[array.slice(1, 128)]).unwrap();
        assert_eq!(acc.evaluate().unwrap(), ScalarValue::Int64(Some(64)));
        acc.update_batch(&[array.slice(1, 130)]).unwrap();
        assert_eq!(acc.evaluate().unwrap(), ScalarValue::Int64(Some(66)));
    }
}

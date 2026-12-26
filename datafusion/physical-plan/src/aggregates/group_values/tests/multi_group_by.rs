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

use super::super::{GroupValues, GroupValuesColumn, GroupValuesRows};
use arrow::array::{ArrayRef, Int64Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::Result;
use datafusion_expr::EmitTo;

#[test]
fn sliced_pairs_keep_ids_across_growth_duplicates_and_partial_emit() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::UInt64, false),
    ]));
    let mut groups = GroupValuesColumn::<false>::try_new(schema.clone())?;
    let mut reference = GroupValuesRows::try_new(schema)?;
    let left: ArrayRef = Arc::new(Int64Array::from_iter_values(-2..4096));
    let right: ArrayRef = Arc::new(UInt64Array::from_iter_values(
        (0..4098).map(|v| u64::MAX - v),
    ));
    let columns = [left.slice(2, 4096), right.slice(2, 4096)];
    for how in [EmitTo::First(137), EmitTo::All] {
        for _ in 0..2 {
            let mut ids = Vec::new();
            let mut expected = Vec::new();
            groups.intern(&columns, &mut ids)?;
            reference.intern(&columns, &mut expected)?;
            assert_eq!(ids, expected);
        }
        let actual = groups.emit(how)?;
        let expected = reference.emit(how)?;
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.to_data(), b.to_data());
        }
    }
    Ok(())
}

#[test]
fn reused_pair_buffers_reset_null_hashes_and_reassign_every_id() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::UInt64, false),
    ]));
    let mut table = GroupValuesColumn::<false>::try_new(schema)?;
    let mut ids = vec![999; 4];
    let mut intern = |a: Vec<Option<i64>>, expected: &[usize]| -> Result<()> {
        let b: ArrayRef = Arc::new(UInt64Array::from(vec![9; a.len()]));
        table.intern(&[Arc::new(Int64Array::from(a)), b], &mut ids)?;
        assert_eq!(ids.as_slice(), expected);
        Ok(())
    };
    intern(vec![Some(1), Some(2), Some(3), Some(1)], &[0, 1, 2, 0])?;
    intern(vec![Some(4), Some(3), Some(2), Some(1)], &[3, 2, 1, 0])?;
    intern(vec![None, None, Some(2), None], &[4, 4, 1, 4])?;
    intern(vec![Some(1), Some(2)], &[0, 1])?;
    intern(vec![Some(4), None, Some(1)], &[3, 4, 0])
}

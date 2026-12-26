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

use super::super::GroupsAccumulatorAdapter;
use arrow::array::{ArrayRef, AsArray, BooleanArray, Int64Array};
use arrow::datatypes::Int64Type;
use datafusion_common::{Result, ScalarValue};
use datafusion_expr_common::accumulator::Accumulator;
use datafusion_expr_common::groups_accumulator::{EmitTo, GroupsAccumulator};
use std::mem::size_of_val;
use std::sync::{Arc, Mutex};

#[derive(Debug)]
struct Probe {
    sum: i64,
    calls: Arc<Mutex<Vec<Vec<i64>>>>,
}

impl Accumulator for Probe {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let rows = values[0].as_primitive::<Int64Type>().values();
        self.sum += rows.iter().sum::<i64>();
        self.calls.lock().unwrap().push(rows.to_vec());
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.sum)))
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![self.evaluate()?])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.update_batch(states)
    }
}

fn values(v: Vec<i64>) -> [ArrayRef; 1] {
    [Arc::new(Int64Array::from(v))]
}

#[test]
fn sparse_batches_keep_callback_order_and_empty_filtered_groups() -> Result<()> {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&calls);
    let mut adapter = GroupsAccumulatorAdapter::new(move || {
        Ok(Box::new(Probe {
            sum: 0,
            calls: Arc::clone(&observed),
        }))
    });
    let filter =
        BooleanArray::from(vec![Some(true), Some(false), None, Some(true), Some(true)]);
    adapter.update_batch(
        &values(vec![7, 11, 23, 5, 9]),
        &[4095, 17, 17, 3, 4095],
        Some(&filter),
        4096,
    )?;
    adapter.update_batch(&values(vec![]), &[], None, 4096)?;
    adapter.update_batch(&values(vec![4]), &[17], None, 4096)?;
    assert_eq!(
        *calls.lock().unwrap(),
        vec![vec![5], vec![], vec![7, 9], vec![4]]
    );
    let result = adapter.evaluate(EmitTo::All)?;
    let mut expected = vec![0; 4096];
    expected[3] = 5;
    expected[17] = 4;
    expected[4095] = 16;
    assert_eq!(
        result.as_primitive::<Int64Type>(),
        &Int64Array::from(expected)
    );
    Ok(())
}

#[test]
fn active_indices_are_local_to_each_merge_after_prefix_emission() -> Result<()> {
    let mut adapter = GroupsAccumulatorAdapter::new(|| {
        Ok(Box::new(Probe {
            sum: 0,
            calls: Arc::default(),
        }))
    });
    adapter.update_batch(&values(vec![3, 7, 9]), &[0, 3, 5], None, 6)?;
    let prefix = adapter.state(EmitTo::First(2))?;
    assert_eq!(
        prefix[0].as_primitive::<Int64Type>(),
        &Int64Array::from(vec![3, 0])
    );
    adapter.merge_batch(&values(vec![4, 2, 1]), &[3, 1, 3], None, 4)?;
    let first = adapter.evaluate(EmitTo::First(2))?;
    assert_eq!(
        first.as_primitive::<Int64Type>(),
        &Int64Array::from(vec![0, 9])
    );
    adapter.update_batch(&values(vec![8]), &[2], None, 3)?;
    let rest = adapter.evaluate(EmitTo::All)?;
    assert_eq!(
        rest.as_primitive::<Int64Type>(),
        &Int64Array::from(vec![0, 14, 8])
    );
    Ok(())
}

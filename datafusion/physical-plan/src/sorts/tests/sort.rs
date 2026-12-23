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

use super::*;
use crate::expressions::{Column, PhysicalSortExpr};
use arrow::array::Int64Array;
use arrow::compute::SortOptions;
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use futures::TryStreamExt;

#[tokio::test]
async fn adjacent_small_batches_bound_sort_fan_in_and_spill() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("v", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
    ]));
    let ordering = LexOrdering::new(vec![
        PhysicalSortExpr::new(Arc::new(Column::new("v", 0)), SortOptions::default()),
        PhysicalSortExpr::new(Arc::new(Column::new("seq", 1)), SortOptions::default()),
    ])
    .unwrap();
    for spill in [false, true] {
        let runtime = if spill {
            RuntimeEnvBuilder::new()
                .with_memory_limit(2 << 20, 1.0)
                .build_arc()?
        } else {
            RuntimeEnvBuilder::new().build_arc()?
        };
        let metrics = ExecutionPlanMetricsSet::new();
        let mut sorter = ExternalSorter::new(
            0,
            schema.clone(),
            ordering.clone(),
            1024,
            512 << 10,
            1 << 20,
            SpillCompression::Uncompressed,
            &metrics,
            runtime,
        )?;
        let mut expected = Vec::new();
        for i in 0..25_000 {
            let n = if (12_345..12_349).contains(&i) {
                16384
            } else {
                1
            };
            let first = expected.len() as i64;
            let seq = first..first + n;
            let keys = seq.clone().map(|j| (j % 13 != 0).then_some(j % 7));
            expected.extend(keys.clone().zip(seq.clone()));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from_iter(keys)),
                    Arc::new(Int64Array::from_iter_values(seq)),
                ],
            )?;
            sorter.insert_batch(batch).await?;
        }
        sorter.pack_tail()?;
        if !spill {
            // Exactly one worker per retained batch on the merge path.
            assert!(sorter.in_mem_batches.len() <= 30);
            assert!(sorter.in_mem_batches.iter().any(|b| b.num_rows() == 16384));
        } else {
            assert!(sorter.spilled_before());
        }
        let mut stream = sorter.sort(SortExecutionMetrics::new(&metrics, 0)).await?;
        expected.sort();
        let mut actual = Vec::new();
        while let Some(batch) = stream.try_next().await? {
            let array = |i| {
                batch
                    .column(i)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
            };
            actual.extend(array(0).iter().zip(array(1).values().iter().copied()));
        }
        assert_eq!(actual, expected);
    }
    Ok(())
}

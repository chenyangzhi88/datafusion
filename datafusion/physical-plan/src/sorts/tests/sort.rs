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

#[tokio::test(flavor = "current_thread")]
async fn dropping_sort_write_retains_the_run_until_the_worker_stops() -> Result<()> {
    use crate::test::memory_pool::{WAIT, paused, sparse_batch};
    let (pool, pause) = paused(1 << 20, 2);
    let batch = sparse_batch()?;
    let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool.clone()).build_arc()?;
    let expr = PhysicalSortExpr::new(Arc::new(Column::new("v", 0)), SortOptions::default());
    let mut sorter = ExternalSorter::new(
        0, batch.schema(), LexOrdering::new([expr]).unwrap(), 8, 0, 0,
        SpillCompression::Uncompressed, &ExecutionPlanMetricsSet::new(), runtime.clone(),
    )?;
    let file = sorter.spill_manager.create_in_progress_file("cancel sort")?;
    let path = file.file().unwrap().path().to_owned();
    sorter.in_progress_spill_file = Some((file, 0));
    let input = Box::pin(EmptyRecordBatchStream::new(batch.schema()));
    // The unadmitted third batch shares the first batch's buffers. The
    // second batch owns independent buffers that must already be released.
    let retained = get_record_batch_memory_size(&batch);
    let mut seen = datafusion_common::HashSet::new();
    let mut batches = Vec::new();
    for part in [batch.slice(0, 1), sparse_batch()?] {
        let sliced = part.sort_output_size()?;
        sorter.reservation.try_grow(get_reserved_bytes_for_record_batch_size(
            get_record_batch_memory_size_with_seen(&part, &mut seen), sliced,
        ))?;
        batches.push((part, sliced));
    }
    let sliced = batch.sort_output_size()?;
    batches.push((batch, sliced));
    let metrics = sorter.spill_manager.metrics.clone();
    let mut write = Box::pin(sorter.consume_and_spill_append(&mut batches, &mut seen, input));
    assert!(futures::poll!(&mut write).is_pending());
    let release = pause.blocked().await;
    assert_eq!(metrics.spilled_rows.value(), 2);
    drop(write);
    drop(sorter);
    assert!(path.exists());
    assert_eq!(pool.reserved(), retained);
    release.send(()).unwrap();
    tokio::time::timeout(WAIT, async {
        while pool.reserved() != 0 || path.exists() || runtime.disk_manager.used_disk_space() != 0 {
            tokio::task::yield_now().await;
        }
    }).await.expect("cancelled spill retained data or its file");
    assert_eq!(metrics.spilled_rows.value(), 2);
    Ok(())
}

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
        let pool = crate::test::memory_pool::bounded(if spill { 2 << 20 } else { 64 << 20 });
        let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool.clone()).build_arc()?;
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
        drop(stream);
        drop(sorter);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn whole_ordered_run_reuses_arrays_but_permutations_still_gather() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let order = LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("v", 0)))]).unwrap();
    for (data, ordered) in [(vec![1, 2, 3], true), (vec![3, 1, 2], false)] {
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(data))])?;
        let batches = sort_batch_chunked(&batch, &order, 3)?;
        assert_eq!(batches.len(), 1);
        let out = batches[0].column(0);
        assert_eq!(Arc::ptr_eq(batch.column(0), out), ordered);
        assert_eq!(out.as_any().downcast_ref::<Int64Array>().unwrap(), &Int64Array::from(vec![1, 2, 3]));
    }
    Ok(())
}

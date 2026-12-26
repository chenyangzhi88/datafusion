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

use crate::metrics::{ExecutionPlanMetricsSet, SpillMetrics};
use crate::spill::SpillManager;
use crate::spill::spill_pool::channel;
use arrow::array::{ArrayRef, Int32Array, RecordBatch};
use datafusion_common::Result;
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::disk_manager::DiskManagerBuilder;
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use futures::TryStreamExt;
use std::sync::{Arc, Barrier};
use std::time::Duration;

#[tokio::test(flavor = "current_thread")]
async fn reader_polls_while_a_producer_holds_the_writer_lock() -> Result<()> {
    use crate::test::memory_pool::{WAIT, paused, sparse_batch};
    let (pool, pause) = paused(1, 1);
    let batch = sparse_batch()?;
    let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool.clone()).build_arc()?;
    let manager = SpillManager::new(
        runtime, SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0), batch.schema(),
    );
    let (writer, mut reader) = channel(1 << 20, Arc::new(manager));
    tokio::time::timeout(WAIT, async {
        assert_eq!(writer.push_batch_async(batch.clone()).await?, 1);
        let mut second = Box::pin(writer.push_batch_async(batch.clone()));
        assert!(futures::poll!(&mut second).is_pending());
        let release = pause.blocked().await;
        assert_eq!(reader.try_next().await?, Some(batch.clone()));
        assert!(futures::poll!(Box::pin(reader.try_next())).is_pending());
        release.send(()).unwrap();
        assert_eq!(second.await?, 1);
        drop(writer);
        assert_eq!(reader.try_next().await?, Some(batch));
        assert!(reader.try_next().await?.is_none());
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }).await.expect("reader blocked behind spill I/O")
}

fn batch(id: i32) -> RecordBatch {
    RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![id])) as ArrayRef)]).unwrap()
}

fn manager(limit: u64) -> Result<Arc<SpillManager>> {
    let runtime = RuntimeEnvBuilder::new()
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_max_temp_directory_size(limit),
        )
        .build_arc()?;
    Ok(Arc::new(SpillManager::new(
        runtime,
        SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        batch(0).schema(),
    )))
}

#[tokio::test]
async fn cloned_writers_rotate_without_stranding_a_reader() -> Result<()> {
    let manager = manager(16 << 20)?;
    let (writer, reader) = channel(512, manager.clone());
    let start = Arc::new(Barrier::new(2));
    let mut tasks = Vec::new();
    for (i, writer) in [writer.clone(), writer].into_iter().enumerate() {
        let start = start.clone();
        tasks.push(SpawnedTask::spawn_blocking(move || -> Result<()> {
            start.wait();
            for n in 0..128 {
                writer.push_batch(&batch(n * 2 + i as i32))?;
                std::thread::yield_now();
            }
            Ok(())
        }));
    }
    tokio::time::timeout(Duration::from_secs(15), async {
        let batches: Vec<_> = reader.try_collect().await?;
        for task in tasks {
            task.await.unwrap()?;
        }
        assert!(manager.metrics.spill_file_count.value() > 1);
        let mut ids = batches.iter().map(|b| {
            assert_eq!(b.num_rows(), 1);
            b.column(0).as_any().downcast_ref::<Int32Array>().unwrap().value(0)
        }).collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, (0..256).collect::<Vec<_>>());
        Ok(())
    }).await.expect("reader did not reach EOF after concurrent rotations")
}

#[tokio::test]
async fn abandoned_pool_drops_file_without_finishing_it() -> Result<()> {
    let manager = manager(1 << 20)?;
    let (writer, reader) = channel(1 << 20, manager.clone());
    let other = writer.clone();
    tokio::time::timeout(crate::test::memory_pool::WAIT, writer.push_batch_async(batch(0)))
        .await.expect("spill stalled")?;
    let bytes = manager.metrics.spilled_bytes.value();
    let disk = &manager.env.disk_manager;
    assert_eq!(disk.spilling_progress().active_files_count, 1);
    drop(reader);
    drop(writer);
    drop(other);
    assert_eq!(disk.spilling_progress().active_files_count, 0);
    assert_eq!(disk.used_disk_space(), 0);
    assert_eq!(manager.metrics.spilled_bytes.value(), bytes);
    Ok(())
}

#[tokio::test]
async fn failed_spill_closes_the_queued_file() -> Result<()> {
    let (writer, mut reader) = channel(1, manager(1)?);
    let result = tokio::time::timeout(Duration::from_secs(5), writer.push_batch_async(batch(0)))
        .await.expect("failed spill was not returned");
    assert!(matches!(result, Err(datafusion_common::DataFusionError::ResourcesExhausted(_))));
    drop(writer);
    let next = tokio::time::timeout(Duration::from_secs(5), reader.try_next())
        .await.expect("reader waited on a failed writer")?;
    assert!(next.is_none());
    Ok(())
}

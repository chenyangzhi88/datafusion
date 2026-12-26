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
use crate::sorts::IncrementalSortIterator;
use crate::spill::spill_manager::GetSlicedSize;
use crate::spill::{SpillManager, get_record_batch_memory_size};
use crate::PhysicalSortExpr;
use arrow::array::{
    Array, ArrayRef, DictionaryArray, Int32Array, ListArray, RecordBatch, StringViewArray,
    StringViewBuilder, StructArray,
};
use arrow::buffer::{Buffer, OffsetBuffer};
use arrow::datatypes::{Field, Int32Type};
use datafusion_common::utils::memory::get_record_batch_memory_size_with_seen;
use datafusion_common::{DataFusionError, Result};
use datafusion_execution::memory_pool::MemoryConsumer;
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_physical_expr::expressions::col;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use futures::TryStreamExt;
use std::sync::Arc;

const BLOCK: usize = 2 * 1024 * 1024;

fn manager(batch: &RecordBatch, limit: usize) -> Result<SpillManager> {
    Ok(SpillManager::new(
        RuntimeEnvBuilder::new().with_memory_pool(crate::test::memory_pool::bounded(limit)).build_arc()?,
        SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        batch.schema(),
    ))
}

#[tokio::test]
async fn grouped_views_spill_only_the_gathered_payload() -> Result<()> {
    const WIDTH: usize = 64;
    const ROWS: usize = 4096;
    let mut views = StringViewBuilder::new();
    // Interleaved keys: each sorted chunk references all three blocks.
    for block in 0..3 {
        let mut bytes = Vec::with_capacity(BLOCK);
        for row in 0..BLOCK / WIDTH {
            bytes.extend_from_slice(format!("{:064}", row * 3 + block).as_bytes());
        }
        let id = views.append_block(Buffer::from_vec(bytes));
        for offset in (0..BLOCK).step_by(WIDTH) {
            views.try_append_view(id, offset as u32, WIDTH as u32)?;
        }
    }
    let input = RecordBatch::try_from_iter([("__mysql_group", Arc::new(views.finish()) as ArrayRef)])?;
    let shared = input.project(&[0, 0])?;
    assert_eq!(get_record_batch_memory_size(&shared), get_record_batch_memory_size(&input));
    assert_eq!(shared.sort_output_size()?, input.num_rows() * 2 * 16);
    let order = LexOrdering::new(vec![PhysicalSortExpr::new_default(col("__mysql_group", &input.schema())?)]).unwrap();
    let manager = manager(&input, 2 * BLOCK)?;
    let mut sorted = IncrementalSortIterator::new(input, order, ROWS);
    let first = sorted.next().unwrap()?;
    let second = sorted.next().unwrap()?;
    let mut seen = datafusion_common::HashSet::new();
    assert_eq!(
        get_record_batch_memory_size_with_seen(&second, &mut seen),
        get_record_batch_memory_size(&second)
    );
    assert_eq!(
        get_record_batch_memory_size_with_seen(&first, &mut seen) + 3 * BLOCK,
        get_record_batch_memory_size(&first)
    );
    let (file, max) = manager.spill_record_batch_iter_and_return_max_batch_memory(
        [Ok(first), Ok(second)].into_iter().chain(sorted), "HashAggSpill",
    )?.unwrap();
    assert!(std::fs::metadata(file.path())?.len() <= (2 * 3 * BLOCK) as u64);
    assert_eq!(max, ROWS * (WIDTH + 16));
    let mut stream = manager.read_spill_as_stream(file, Some(max))?;
    let mut row = 0;
    while let Some(batch) = stream.try_next().await? {
        let keys = batch.column(0).as_any().downcast_ref::<StringViewArray>().unwrap();
        for key in keys.iter() {
            assert_eq!(key.unwrap(), format!("{row:064}"));
            row += 1;
        }
    }
    assert_eq!(row, 3 * BLOCK / WIDTH);
    drop(stream);
    assert_eq!(manager.env.memory_pool.reserved(), 0);
    Ok(())
}

fn sparse_views() -> Result<StringViewArray> {
    sparse_lengths(16, 23)
}

fn sparse_lengths(first: u32, second: u32) -> Result<StringViewArray> {
    let mut views = StringViewBuilder::new();
    let id = views.append_block(Buffer::from_vec(vec![b'x'; BLOCK]));
    views.try_append_view(id, 0, first)?;
    views.append_null();
    views.try_append_view(id, first + 1, second)?;
    views.append_value("inline");
    Ok(views.finish())
}

#[tokio::test]
async fn nested_views_spill_with_sliced_list_offsets_and_dictionary_keys() -> Result<()> {
    let views = sparse_views()?;
    let binary = Arc::new(views.clone().to_binary_view());
    let list = ListArray::new(
        Arc::new(Field::new("item", binary.data_type().clone(), true)),
        OffsetBuffer::new(vec![0i32, 1, 3, 4].into()),
        binary,
        None,
    ).slice(1, 2);
    let dict = DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![2, 0]), Arc::new(views))?;
    let nested = StructArray::from(vec![
        (Arc::new(Field::new("list", list.data_type().clone(), true)), Arc::new(list) as ArrayRef),
        (Arc::new(Field::new("dict", dict.data_type().clone(), true)), Arc::new(dict) as ArrayRef),
    ]);
    let batch = RecordBatch::try_from_iter([("nested", Arc::new(nested) as ArrayRef)])?;
    let manager = manager(&batch, 1024)?;
    let mut writer = manager.create_in_progress_file("nested")?;
    writer.append_measured(&batch, |_| {
        // Dictionary values, sliced list values and rebased i32 offsets.
        assert_eq!(manager.env.memory_pool.reserved(), 4 * 16 + 16 + 23 + 3 * 16 + 23 + 3 * 4);
        Ok(())
    })?;
    assert_eq!(manager.env.memory_pool.reserved(), 0);
    let file = writer.finish()?.unwrap();
    drop(writer);
    assert_eq!(manager.env.memory_pool.reserved(), 0);
    assert!(std::fs::metadata(file.path())?.len() < 4096);
    let actual: Vec<_> = manager.read_spill_as_stream(file, None)?.try_collect().await?;
    assert_eq!(actual, vec![batch]);
    Ok(())
}

#[tokio::test]
async fn sliced_nullable_list_and_map_views_round_trip_including_empty_slice() -> Result<()> {
    use arrow::array::MapArray;
    use arrow::buffer::NullBuffer;

    let views: ArrayRef = Arc::new(sparse_views()?);
    // [NULL, [v1], [v2]]: the null parent owns a skipped child slot.
    // Slicing must rebase both the offsets and the parent validity.
    let list = ListArray::new(
        Arc::new(Field::new("item", views.data_type().clone(), true)),
        OffsetBuffer::new(vec![0i32, 1, 2, 3].into()),
        views.slice(1, 3),
        Some(NullBuffer::from(vec![false, true, true])),
    );
    let keys: ArrayRef = Arc::new(Int32Array::from(vec![0, 1, 2, 3]));
    let entries = StructArray::from(vec![
        (Arc::new(Field::new("key", keys.data_type().clone(), false)), keys),
        (Arc::new(Field::new("value", views.data_type().clone(), true)), views),
    ]);
    let map = MapArray::try_new(
        Arc::new(Field::new("entries", entries.data_type().clone(), false)),
        OffsetBuffer::new(vec![0i32, 1, 3, 4].into()),
        entries,
        None,
        false,
    )?;
    let batch = RecordBatch::try_from_iter([
        ("list", Arc::new(list) as ArrayRef),
        ("map", Arc::new(map) as ArrayRef),
    ])?;
    let slices = vec![batch.slice(1, 2), batch.slice(1, 0)];
    let manager = manager(&batch, 1024)?;
    let mut writer = manager.create_in_progress_file("sliced list and map")?;
    for slice in &slices {
        writer.append_measured(slice, |compact| {
            assert_eq!(compact, slice);
            assert!(get_record_batch_memory_size(compact) < BLOCK);
            Ok(())
        })?;
        assert_eq!(manager.env.memory_pool.reserved(), 0);
    }
    let file = writer.finish()?.unwrap();
    assert!(std::fs::metadata(file.path())?.len() < 16 * 1024);
    let actual: Vec<_> = manager.read_spill_as_stream(file, None)?.try_collect().await?;
    assert_eq!(actual, slices);
    Ok(())
}

#[tokio::test]
async fn spill_compacts_and_reads_back_when_another_partition_fills_the_pool() -> Result<()> {
    let batch = RecordBatch::try_from_iter([("v", Arc::new(sparse_views()?) as ArrayRef)])?;
    let dense = RecordBatch::try_from_iter([("v", Arc::new(sparse_views()?.gc()) as ArrayRef)])?;
    let manager = manager(&batch, 32)?;
    let pool = &manager.env.memory_pool;
    let other = MemoryConsumer::new("other partition").register(pool);
    other.try_grow(32)?;
    let mut writer = manager.create_in_progress_file("full pool")?;
    let mut parts = 0;
    writer.append_measured(&batch, |part| {
        assert_eq!(pool.reserved(), 32);
        assert_eq!(part, &batch);
        assert!(part.get_sliced_size()? < 128);
        parts += 1;
        Ok(())
    })?;
    assert_eq!(parts, 1);
    assert_eq!(pool.reserved(), 32);
    writer.append_measured(&dense, |_| {
        assert_eq!(pool.reserved(), 32);
        Ok(())
    })?;
    let file = writer.finish()?.unwrap();
    assert!(std::fs::metadata(file.path())?.len() < 4096);
    assert_eq!(manager.metrics.spilled_rows.value(), batch.num_rows() * 2);
    let actual: Vec<_> = manager.read_spill_as_stream(file, None)?.try_collect().await?;
    assert_eq!(actual, vec![batch, dense]);
    assert_eq!(pool.reserved(), 32);
    drop(other);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn indivisible_views_compact_once_even_above_the_floor() -> Result<()> {
    let values = Arc::new(sparse_lengths(300_000, 16)?) as ArrayRef;
    let dict = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0, 2]), values.clone(),
    )?;
    let list = ListArray::new(
        Arc::new(Field::new("item", dict.data_type().clone(), true)),
        OffsetBuffer::new(vec![0i32, 1, 2].into()),
        Arc::new(dict),
        None,
    );
    for array in [values.slice(0, 1), Arc::new(list) as ArrayRef] {
        let batch = RecordBatch::try_from_iter([("v", array)])?;
        let manager = manager(&batch, 1)?;
        let mut writer = manager.create_in_progress_file("indivisible")?;
        writer.append_batch(&batch)?;
        let file = writer.finish()?.unwrap();
        assert!(std::fs::metadata(file.path())?.len() < 600_000);
        let actual: Vec<_> = manager.read_spill_as_stream(file, None)?.try_collect().await?;
        assert_eq!(actual, vec![batch]);
        assert_eq!(manager.env.memory_pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn full_pool_limits_compaction_per_fragment_not_per_column() -> Result<()> {
    const ROWS: usize = 8192;
    let mut views = StringViewBuilder::new();
    let buffer = views.append_block(Buffer::from_vec(vec![b'y'; BLOCK]));
    for i in 0..ROWS {
        views.try_append_view(buffer, (i * 50) as u32, 50)?;
    }
    // Each column alone fits at 2048 rows. Both together exceed 256 KiB.
    let v = Arc::new(views.finish()) as ArrayRef;
    let batch = RecordBatch::try_from_iter([("a", v.clone()), ("b", v)])?;
    let manager = manager(&batch, 1)?;
    let pool = &manager.env.memory_pool;
    let other = MemoryConsumer::new("full").register(pool);
    other.try_grow(1)?;
    let mut writer = manager.create_in_progress_file("bounded fragments")?;
    let peak = writer.append_measured(&batch, |part| {
        assert_eq!(pool.reserved(), 1);
        part.get_sliced_size()
    })?;
    assert_eq!(peak, 1024 * 2 * (16 + 50));
    assert!(peak <= 256 * 1024);
    let file = writer.finish()?.unwrap();
    assert!(std::fs::metadata(file.path())?.len() < (2 * ROWS * 100) as u64);
    let actual: Vec<_> = manager.read_spill_as_stream(file, Some(peak))?.try_collect().await?;
    assert_eq!(actual.len(), 8);
    for (i, part) in actual.iter().enumerate() {
        assert_eq!(part, &batch.slice(i * 1024, 1024));
    }
    drop(other);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn measured_spill_retries_only_compaction_and_reports_the_largest_part() -> Result<()> {
    let batch = RecordBatch::try_from_iter([("v", Arc::new(sparse_lengths(150000, 160000)?) as ArrayRef)])?;
    let manager = manager(&batch, 160032)?;
    let mut writer = manager.create_in_progress_file("split max")?;
    let pool = &manager.env.memory_pool;
    let mut charges = Vec::new();
    let mut sizes = Vec::new();
    let max = writer.append_measured(&batch, |part| {
        charges.push(pool.reserved());
        let bytes = part.get_sliced_size()?;
        sizes.push(bytes);
        Ok(bytes)
    })?;
    assert_eq!(charges, [150032, 160032]);
    assert!(sizes[0] < sizes[1]);
    assert_eq!(max, sizes[1]);
    assert_eq!(pool.reserved(), 0);
    let mut calls = 0;
    let failure = writer.append_measured(&batch, |_| -> Result<()> {
        calls += 1;
        Err(DataFusionError::ResourcesExhausted("measurement failed".into()))
    });
    assert!(matches!(failure, Err(DataFusionError::ResourcesExhausted(_))));
    assert_eq!(calls, 1);
    assert_eq!(pool.reserved(), 0);
    let file = writer.finish()?.unwrap();
    let actual: Vec<_> = manager.read_spill_as_stream(file, Some(max))?.try_collect().await?;
    assert_eq!(actual, vec![batch.slice(0, 2), batch.slice(2, 2)]);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn spill_pool_counts_physical_parts_and_releases_each_charge() -> Result<()> {
    let batch = RecordBatch::try_from_iter([("v", Arc::new(sparse_lengths(150000, 160000)?) as ArrayRef)])?;
    let manager = Arc::new(manager(&batch, 160032)?);
    let (writer, reader) = crate::spill::spill_pool::channel(BLOCK, manager.clone());
    assert_eq!(writer.push_batch_count(&batch)?, 2);
    assert_eq!(manager.env.memory_pool.reserved(), 0);
    drop(writer);
    let actual: Vec<_> = reader.try_collect().await?;
    assert_eq!(actual, vec![batch.slice(0, 2), batch.slice(2, 2)]);
    assert_eq!(manager.env.memory_pool.reserved(), 0);
    Ok(())
}

#[test]
fn spill_stops_on_producer_error() -> Result<()> {
    let batch = RecordBatch::try_from_iter([("v", Arc::new(sparse_views()?) as ArrayRef)])?;
    let manager = manager(&batch, 1024)?;
    let source = [Ok(&batch), Err(DataFusionError::Execution("cancelled".into())), Ok(&batch)];
    let failure = manager.spill_record_batch_iter_and_return_max_batch_memory(
        source.into_iter(), "HashAggSpill",
    );
    assert!(matches!(failure, Err(DataFusionError::Execution(msg)) if msg == "cancelled"));
    assert_eq!(manager.metrics.spilled_rows.value(), batch.num_rows());
    assert_eq!(manager.env.memory_pool.reserved(), 0);
    Ok(())
}

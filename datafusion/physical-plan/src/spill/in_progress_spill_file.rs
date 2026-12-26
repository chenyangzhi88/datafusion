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

//! Define the `InProgressSpillFile` struct, which represents an in-progress spill file used for writing `RecordBatch`es to disk, created by `SpillManager`.

use datafusion_common::{DataFusionError, Result};
use std::sync::Arc;

use arrow::array::{Array, ArrayData, GenericByteViewArray, RecordBatch, make_array};
use arrow::array::types::{BinaryViewType, ByteViewType, StringViewType};
use arrow::buffer::Buffer;
use arrow::datatypes::DataType;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_common::exec_datafusion_err;
use datafusion_execution::disk_manager::RefCountedTempFile;

use super::{IPCStreamWriter, spill_manager::SpillManager};

const MIN_COMPACTION_BYTES: usize = 256 * 1024;

// Slicing dictionary keys or run ends does not trim the shared values.
// Check the entire schema, even after finding the first view column.
fn inspect_views(ty: &DataType, views: &mut bool, splittable: &mut bool) {
    use DataType::*;
    match ty {
        Utf8View | BinaryView => *views = true,
        Dictionary(_, values) => {
            *splittable = false;
            inspect_views(values, views, splittable);
        }
        RunEndEncoded(_, values) => {
            *splittable = false;
            inspect_views(values.data_type(), views, splittable);
        }
        List(f) | LargeList(f) | Map(f, _) => inspect_views(f.data_type(), views, splittable),
        FixedSizeList(f, _) | ListView(f) | LargeListView(f) => {
            *splittable = false;
            inspect_views(f.data_type(), views, splittable);
        }
        Struct(fields) => {
            for field in fields {
                inspect_views(field.data_type(), views, splittable);
            }
        }
        Union(fields, mode) => {
            *splittable &= *mode != arrow::datatypes::UnionMode::Dense;
            for (_, field) in fields.iter() {
                inspect_views(field.data_type(), views, splittable);
            }
        }
        _ => {}
    }
}

/// Represents an in-progress spill file used for writing `RecordBatch`es to disk, created by `SpillManager`.
/// Caller is able to use this struct to incrementally append in-memory batches to
/// the file, and then finalize the file by calling the `finish` method.
pub struct InProgressSpillFile {
    pub(crate) spill_writer: Arc<SpillManager>,
    /// Lazily initialized writer
    writer: Option<IPCStreamWriter>,
    scratch: Option<MemoryReservation>,
    splittable: bool,
    /// Lazily initialized in-progress file, it will be moved out when the `finish` method is invoked
    in_progress_file: Option<RefCountedTempFile>,
}

impl InProgressSpillFile {
    pub fn new(
        spill_writer: Arc<SpillManager>,
        in_progress_file: RefCountedTempFile,
    ) -> Self {
        let (mut views, mut splittable) = (false, true);
        for field in spill_writer.schema().fields() {
            inspect_views(field.data_type(), &mut views, &mut splittable);
        }
        Self {
            scratch: views.then(|| {
                MemoryConsumer::new("SpillViewCompaction")
                    .register(&spill_writer.env.memory_pool)
            }),
            splittable,
            spill_writer,
            in_progress_file: Some(in_progress_file),
            writer: None,
        }
    }

    /// Appends a `RecordBatch` to the spill file, initializing the writer if necessary.
    ///
    /// # Errors
    /// - Returns an error if the file is not active (has been finalized)
    /// - Returns an error if appending would exceed the disk usage limit configured
    ///   by `max_temp_directory_size` in `DiskManager`
    pub fn append_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        self.append_measured(batch, |_| Ok(()))
    }

    /// Measure each physical IPC batch, returning the largest measurement.
    pub(crate) fn append_measured<T: Ord>(
        &mut self,
        batch: &RecordBatch,
        mut measure: impl FnMut(&RecordBatch) -> Result<T>,
    ) -> Result<T> {
        if self.in_progress_file.is_none() {
            return Err(exec_datafusion_err!(
                "Append operation failed: No active in-progress file. The file may have already been finalized."
            ));
        }
        let Some(reservation) = &self.scratch else {
            let size = measure(batch)?;
            self.write_batch(batch)?;
            return Ok(size);
        };
        let scratch = reservation.new_empty();
        let mut start = 0;
        let mut rows = batch.num_rows();
        let mut largest: Option<T> = None;
        loop {
            super::task::check_cancelled()?;
            let slice;
            let part = if rows == batch.num_rows() {
                batch
            } else {
                slice = batch.slice(start, rows);
                &slice
            };
            let mut needed = 0usize;
            let mut charge = |bytes| {
                // The floor applies to the whole fragment, not to each leaf.
                needed = needed.saturating_add(bytes);
                match scratch.try_resize(needed) {
                    Err(DataFusionError::ResourcesExhausted(_))
                        if !self.splittable || rows <= 1 || needed <= MIN_COMPACTION_BYTES => Ok(()),
                    result => result,
                }
            };
            let compact = match compact_batch(part, &mut charge) {
                Err(DataFusionError::ResourcesExhausted(_)) if self.splittable && rows > 1 => {
                    scratch.free();
                    rows /= 2;
                    continue;
                }
                result => result?,
            };
            let part = compact.as_ref().unwrap_or(part);
            let size = measure(part)?;
            self.write_batch(part)?;
            let max = match largest {
                Some(prev) => prev.max(size),
                None => size,
            };
            start += rows;
            if start == batch.num_rows() {
                return Ok(max);
            }
            largest = Some(max);
            drop(compact);
            scratch.free();
            // Never retry a larger fragment within this input batch.
            rows = rows.min(batch.num_rows() - start);
        }
    }

    fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.writer.is_none() {
            super::task::check_cancelled()?;
            // Use the SpillManager's declared schema rather than the batch's schema.
            // Individual batches may have different schemas (e.g., different nullability)
            // when they come from different branches of a UnionExec. The SpillManager's
            // schema represents the canonical schema that all batches should conform to.
            let schema = self.spill_writer.schema();
            if let Some(in_progress_file) = &mut self.in_progress_file {
                self.writer = Some(IPCStreamWriter::new(
                    in_progress_file.path(),
                    schema.as_ref(),
                    self.spill_writer.compression,
                )?);

                // Update metrics
                self.spill_writer.metrics.spill_file_count.add(1);

                // Update initial size (schema/header)
                in_progress_file.update_disk_usage()?;
                let initial_size = in_progress_file.current_disk_usage();
                self.spill_writer
                    .metrics
                    .spilled_bytes
                    .add(initial_size as usize);
            }
        }
        if let Some(writer) = &mut self.writer {
            // Creating the file header may itself have blocked.
            super::task::check_cancelled()?;
            let (spilled_rows, _) = writer.write(batch)?;
            if let Some(in_progress_file) = &mut self.in_progress_file {
                let pre_size = in_progress_file.current_disk_usage();
                in_progress_file.update_disk_usage()?;
                let post_size = in_progress_file.current_disk_usage();

                self.spill_writer.metrics.spilled_rows.add(spilled_rows);
                self.spill_writer
                    .metrics
                    .spilled_bytes
                    .add((post_size - pre_size) as usize);
            } else {
                unreachable!() // Already checked inside current function
            }
        }
        // Do not gather another sorted chunk after a cancelled write.
        super::task::check_cancelled()
    }

    pub fn flush(&mut self) -> Result<()> {
        if let Some(writer) = &mut self.writer {
            writer.flush()?;
        }
        Ok(())
    }

    /// Returns a reference to the in-progress file, if it exists.
    /// This can be used to get the file path for creating readers before the file is finished.
    pub fn file(&self) -> Option<&RefCountedTempFile> {
        self.in_progress_file.as_ref()
    }

    /// Finalizes the file, returning the completed file reference.
    /// If there are no batches spilled before, it returns `None`.
    pub fn finish(&mut self) -> Result<Option<RefCountedTempFile>> {
        super::task::check_cancelled()?;
        if let Some(writer) = &mut self.writer {
            writer.finish()?;
        } else {
            return Ok(None);
        }

        // Since spill files are append-only, add the file size to spilled_bytes
        if let Some(in_progress_file) = &mut self.in_progress_file {
            // Since writer.finish() writes continuation marker and message length at the end
            let pre_size = in_progress_file.current_disk_usage();
            in_progress_file.update_disk_usage()?;
            let post_size = in_progress_file.current_disk_usage();
            self.spill_writer
                .metrics
                .spilled_bytes
                .add((post_size - pre_size) as usize);
        }

        Ok(self.in_progress_file.take())
    }
}

// Arrow IPC truncates descriptors but writes *all* attached data buffers.
// A sorted take can retain an entire run for each output batch.
fn compact_batch(
    batch: &RecordBatch,
    charge: &mut impl FnMut(usize) -> Result<()>,
) -> Result<Option<RecordBatch>> {
    let mut columns = None;
    for (index, array) in batch.columns().iter().enumerate() {
        let ty = array.data_type();
        if !ty.is_nested() && !matches!(ty, DataType::Utf8View | DataType::BinaryView
            | DataType::Dictionary(..) | DataType::RunEndEncoded(..)) {
            continue;
        }
        if let Some(data) = compact_data(&array.to_data(), charge)? {
            columns.get_or_insert_with(|| batch.columns().to_vec())[index] = make_array(data);
        }
    }
    columns
        .map(|cols| RecordBatch::try_new(batch.schema(), cols).map_err(Into::into))
        .transpose()
}

fn compact_view<T: ByteViewType>(
    data: &ArrayData,
    charge: &mut impl FnMut(usize) -> Result<()>,
) -> Result<Option<ArrayData>> {
    if data.buffers().len() == 1 {
        return Ok(None);
    }
    let array = GenericByteViewArray::<T>::from(data.clone());
    let attached: usize = array.data_buffers().iter().map(Buffer::len).sum();
    let used = array.total_buffer_bytes_used();
    // gc duplicates repeated references. Never expand a dense/shared payload.
    if used >= attached {
        return Ok(None);
    }
    if used != 0 {
        charge(used + size_of_val(array.views().as_ref()))?;
    }
    // For inline-only slices gc drops the blocks and shares the descriptors.
    Ok(Some(array.gc().into_data()))
}

fn compact_data(
    data: &ArrayData,
    charge: &mut impl FnMut(usize) -> Result<()>,
) -> Result<Option<ArrayData>> {
    // A sliced List still owns the unsliced child. Use the same child range
    // as the IPC writer, rebasing offsets only when the child actually changes.
    macro_rules! list {
        ($offset:ty) => {{
            let offsets = &data.buffer::<$offset>(0)[..=data.len()];
            let start = offsets[0];
            let len = (offsets[data.len()] - start) as usize;
            let child = &data.child_data()[0];
            if start != 0 || len != child.len() {
                let slice = make_array(child.clone()).slice(start as usize, len);
                let Some(values) = compact_data(&slice.to_data(), charge)? else {
                    return Ok(None);
                };
                charge(size_of_val(offsets))?;
                let offsets = Buffer::from_vec(offsets.iter().map(|v| *v - start).collect::<Vec<_>>());
                return Ok(Some(data.clone().into_builder().offset(0)
                    .buffers(vec![offsets]).child_data(vec![values]).build()?));
            }
        }};
    }
    match data.data_type() {
        DataType::Utf8View => return compact_view::<StringViewType>(data, charge),
        DataType::BinaryView => return compact_view::<BinaryViewType>(data, charge),
        DataType::List(_) | DataType::Map(..) => list!(i32),
        DataType::LargeList(_) => list!(i64),
        _ => {}
    }
    let mut children = None;
    for (index, child) in data.child_data().iter().enumerate() {
        if let Some(compact) = compact_data(child, charge)? {
            children.get_or_insert_with(|| data.child_data().to_vec())[index] = compact;
        }
    }
    Ok(children.map(|children| data.clone().into_builder().child_data(children).build()).transpose()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_physical_expr_common::metrics::{
        ExecutionPlanMetricsSet, SpillMetrics,
    };
    use futures::TryStreamExt;

    #[tokio::test]
    async fn test_spill_file_uses_spill_manager_schema() -> Result<()> {
        let nullable_schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("val", DataType::Int64, true),
        ]));
        let non_nullable_schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));

        let runtime = Arc::new(RuntimeEnvBuilder::new().build()?);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let spill_metrics = SpillMetrics::new(&metrics_set, 0);
        let spill_manager = Arc::new(SpillManager::new(
            runtime,
            spill_metrics,
            Arc::clone(&nullable_schema),
        ));

        let mut in_progress = spill_manager.create_in_progress_file("test")?;

        // First batch: non-nullable val (simulates literal-0 UNION branch)
        let non_nullable_batch = RecordBatch::try_new(
            Arc::clone(&non_nullable_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![0, 0, 0])),
            ],
        )?;
        in_progress.append_batch(&non_nullable_batch)?;

        // Second batch: nullable val with NULLs (simulates table UNION branch)
        let nullable_batch = RecordBatch::try_new(
            Arc::clone(&nullable_schema),
            vec![
                Arc::new(Int64Array::from(vec![4, 5, 6])),
                Arc::new(Int64Array::from(vec![Some(10), None, Some(30)])),
            ],
        )?;
        in_progress.append_batch(&nullable_batch)?;

        let spill_file = in_progress.finish()?.unwrap();

        let stream = spill_manager.read_spill_as_stream(spill_file, None)?;

        // Stream schema should be nullable
        assert_eq!(stream.schema(), nullable_schema);

        let batches = stream.try_collect::<Vec<_>>().await?;
        assert_eq!(batches.len(), 2);

        // Both batches must have the SpillManager's nullable schema
        assert_eq!(
            batches[0],
            non_nullable_batch.with_schema(Arc::clone(&nullable_schema))?
        );
        assert_eq!(batches[1], nullable_batch);

        Ok(())
    }
}

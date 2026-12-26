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

//! Define the `SpillManager` struct, which is responsible for reading and writing `RecordBatch`es to raw files based on the provided configurations.

use super::task::SpillTask;
use super::{SpillReaderStream, in_progress_spill_file::InProgressSpillFile};
use crate::coop::cooperative;
use crate::{common::spawn_buffered, metrics::SpillMetrics};
use arrow::array::ArrayData;
use arrow::datatypes::DataType;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::{DataFusionError, Result, config::SpillCompression};
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::disk_manager::RefCountedTempFile;
use datafusion_execution::runtime_env::RuntimeEnv;
use std::borrow::Borrow;
use std::sync::Arc;

/// The `SpillManager` is responsible for the following tasks:
/// - Reading and writing `RecordBatch`es to raw files based on the provided configurations.
/// - Updating the associated metrics.
///
/// Note: The caller (external operators such as `SortExec`) is responsible for interpreting the spilled files.
/// For example, all records within the same spill file are ordered according to a specific order.
#[derive(Debug, Clone)]
pub struct SpillManager {
    pub(super) env: Arc<RuntimeEnv>,
    pub(crate) metrics: SpillMetrics,
    schema: SchemaRef,
    /// Number of batches to buffer in memory during disk reads
    batch_read_buffer_capacity: usize,
    /// general-purpose compression options
    pub(crate) compression: SpillCompression,
    observation: Option<(
        crate::sorts::observation::SortExecutionMetrics,
        Arc<dyn crate::sorts::observation::SortExecutionGuard>,
    )>,
}

impl SpillManager {
    pub fn new(env: Arc<RuntimeEnv>, metrics: SpillMetrics, schema: SchemaRef) -> Self {
        Self {
            env,
            metrics,
            schema,
            batch_read_buffer_capacity: 2,
            compression: SpillCompression::default(),
            observation: None,
        }
    }

    pub fn with_batch_read_buffer_capacity(mut self, batch_read_buffer_capacity: usize) -> Self {
        self.batch_read_buffer_capacity = batch_read_buffer_capacity;
        self
    }

    pub fn with_compression_type(mut self, spill_compression: SpillCompression) -> Self {
        self.compression = spill_compression;
        self
    }

    /// Borrow the existing selected execution's counters/guard. Clones retain
    /// that same owner through actual buffered readers and spill workers.
    pub(crate) fn with_execution_observation(
        mut self,
        metrics: crate::sorts::observation::SortExecutionMetrics,
        guard: Option<Arc<dyn crate::sorts::observation::SortExecutionGuard>>,
    ) -> Self {
        self.observation = guard.map(|guard| (metrics, guard));
        self
    }

    /// Returns the schema for batches managed by this SpillManager
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Creates a temporary file for in-progress operations, returning an error
    /// message if file creation fails. The file can be used to append batches
    /// incrementally and then finish the file when done.
    pub fn create_in_progress_file(&self, request_msg: &str) -> Result<InProgressSpillFile> {
        super::task::check_cancelled()?;
        let temp_file = self.env.disk_manager.create_tmp_file(request_msg)?;
        if let Some((metrics, _)) = &self.observation {
            metrics.temporary_files.add(1);
        }
        Ok(InProgressSpillFile::new(Arc::new(self.clone()), temp_file))
    }

    /// Spill input `batches` into a single file in a atomic operation. If it is
    /// intended to incrementally write in-memory batches into the same spill file,
    /// use [`Self::create_in_progress_file`] instead.
    /// None is returned if no batches are spilled.
    ///
    /// # Errors
    /// - Returns an error if spilling would exceed the disk usage limit configured
    ///   by `max_temp_directory_size` in `DiskManager`
    pub fn spill_record_batch_and_finish(
        &self,
        batches: &[RecordBatch],
        request_msg: &str,
    ) -> Result<Option<RefCountedTempFile>> {
        let mut in_progress_file = self.create_in_progress_file(request_msg)?;

        for batch in batches {
            in_progress_file.append_batch(batch)?;
        }

        in_progress_file.finish()
    }

    /// Spill an iterator of `RecordBatch`es to disk and return the spill file and the size of the largest batch in memory
    pub(crate) fn spill_record_batch_iter_and_return_max_batch_memory(
        &self,
        mut iter: impl Iterator<Item = Result<impl Borrow<RecordBatch>>>,
        request_description: &str,
    ) -> Result<Option<(RefCountedTempFile, usize)>> {
        let mut in_progress_file = self.create_in_progress_file(request_description)?;

        let mut max_record_batch_size = 0;

        iter.try_for_each(|batch| {
            let batch = batch?;
            let borrowed = batch.borrow();
            if borrowed.num_rows() == 0 {
                return Ok(());
            }
            let size = in_progress_file.append_measured(borrowed, RecordBatch::get_sliced_size)?;
            max_record_batch_size = max_record_batch_size.max(size);
            Result::<_, DataFusionError>::Ok(())
        })?;

        let file = in_progress_file.finish()?;

        Ok(file.map(|f| (f, max_record_batch_size)))
    }

    /// Spill a stream of `RecordBatch`es to disk and return the spill file and the size of the largest batch in memory
    pub(crate) async fn spill_record_batch_stream_and_return_max_batch_memory(
        &self,
        mut stream: SendableRecordBatchStream,
        request_description: &'static str,
    ) -> Result<Option<(RefCountedTempFile, usize)>> {
        use futures::StreamExt;

        let manager = self.clone();
        let mut writer = SpillTask::spawn(move || {
            manager.create_in_progress_file(request_description)
        }).await?;
        let mut max_record_batch_size = 0;
        while let Some(batch) = stream.next().await.transpose()? {
            // No read-ahead: run admission may use the entire budget, and
            // a write failure must precede the next input poll. The stream
            // keeps the run reservations live even if our waiter disappears.
            let (file, input, size) = SpillTask::spawn(move || {
                let size = writer.append_measured(&batch, RecordBatch::get_sliced_size)?;
                Ok((writer, stream, size))
            }).await?;
            writer = file;
            stream = input;
            max_record_batch_size = max_record_batch_size.max(size);
        }
        let file = SpillTask::spawn(move || writer.finish()).await?;
        Ok(file.map(|f| (f, max_record_batch_size)))
    }

    /// Reads a spill file as a stream. The file must be created by the current `SpillManager`.
    /// This method will generate output in FIFO order: the batch appended first
    /// will be read first.
    pub fn read_spill_as_stream(
        &self,
        spill_file_path: RefCountedTempFile,
        max_record_batch_memory: Option<usize>,
    ) -> Result<SendableRecordBatchStream> {
        let stream = Box::pin(cooperative(SpillReaderStream::new(
            Arc::clone(&self.schema),
            spill_file_path,
            max_record_batch_memory,
        )));

        let guard = self
            .observation
            .as_ref()
            .map(|(_, guard)| Arc::clone(guard));
        Ok(spawn_buffered(
            crate::sorts::observation::retain_guard(stream, guard),
            self.batch_read_buffer_capacity,
        ))
    }

    /// Same as `read_spill_as_stream`, but without buffering.
    pub fn read_spill_as_stream_unbuffered(
        &self,
        spill_file_path: RefCountedTempFile,
        max_record_batch_memory: Option<usize>,
    ) -> Result<SendableRecordBatchStream> {
        let stream = Box::pin(cooperative(SpillReaderStream::new(
            Arc::clone(&self.schema),
            spill_file_path,
            max_record_batch_memory,
        )));
        Ok(crate::sorts::observation::retain_guard(
            stream,
            self.observation
                .as_ref()
                .map(|(_, guard)| Arc::clone(guard)),
        ))
    }
}

pub(crate) trait GetSlicedSize {
    /// Buffers allocated by take. View payloads stay shared with the input.
    fn sort_output_size(&self) -> Result<usize>;

    /// Size on readback, including the payloads written by IPC.
    fn get_sliced_size(&self) -> Result<usize>;
}

impl GetSlicedSize for RecordBatch {
    fn sort_output_size(&self) -> Result<usize> {
        self.columns().iter().try_fold(0, |total, array| {
            Ok(total + array.to_data().get_slice_memory_size()?)
        })
    }

    fn get_sliced_size(&self) -> Result<usize> {
        // Arrow's layout includes view descriptors but not variadic buffers.
        // IPC writes each occurrence, including nested views, independently.
        fn payload(data: &ArrayData) -> usize {
            if matches!(data.data_type(), DataType::Utf8View | DataType::BinaryView) {
                return data.buffers()[1..].iter().map(|b| b.len()).sum();
            }
            data.child_data().iter().map(payload).sum()
        }
        self.columns().iter().try_fold(0, |total, array| {
            let data = array.to_data();
            Ok(total + data.get_slice_memory_size()? + payload(&data))
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::spill::{get_record_batch_memory_size, spill_manager::GetSlicedSize};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::{
        array::{ArrayRef, StringViewArray},
        record_batch::RecordBatch,
    };
    use datafusion_common::Result;
    use std::sync::Arc;

    #[test]
    fn check_sliced_size_for_string_view_array() -> Result<()> {
        let array_length = 50;
        let short_len = 8;
        let long_len = 25;

        // Build StringViewArray that includes both inline strings and non inlined strings
        let strings: Vec<String> = (0..array_length)
            .map(|i| {
                if i % 2 == 0 {
                    "a".repeat(short_len)
                } else {
                    "b".repeat(long_len)
                }
            })
            .collect();

        let string_array = StringViewArray::from(strings);
        let array_ref: ArrayRef = Arc::new(string_array);
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "strings",
                DataType::Utf8View,
                false,
            )])),
            vec![array_ref],
        )
        .unwrap();

        // A take allocates descriptors only. IPC uses the initialized
        // payload, not the builder's unused block capacity.
        assert_eq!(batch.sort_output_size()?, 16 * array_length);
        let serialized = 16 * array_length + long_len * (array_length / 2);
        assert_eq!(batch.get_sliced_size()?, serialized);
        let data = batch.column(0).to_data();
        assert_eq!(get_record_batch_memory_size(&batch),
            data.buffers().iter().map(|b| b.capacity()).sum::<usize>());

        // Slice the batch into half
        let half_batch = batch.slice(0, array_length / 2);
        // Now sliced_size is smaller because the views buffer is sliced
        assert!(half_batch.get_sliced_size().unwrap() < get_record_batch_memory_size(&half_batch));
        let data = arrow::array::Array::to_data(&half_batch.column(0));
        let views_sliced_size = data.get_slice_memory_size()?;
        // The sliced size should be larger than sliced views buffer size
        assert!(views_sliced_size < half_batch.get_sliced_size().unwrap());

        Ok(())
    }
}

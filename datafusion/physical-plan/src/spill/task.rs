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

use datafusion_common::{DataFusionError, Result, exec_err};
use datafusion_common_runtime::SpawnedTask;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

tokio::task_local! {
    // Scoped to the synchronous writer, including every physical IPC fragment.
    static CANCELLED: Arc<AtomicBool>;
}

pub(super) fn check_cancelled() -> Result<()> {
    if CANCELLED.try_with(|flag| flag.load(Ordering::Acquire)).unwrap_or(false) {
        return exec_err!("Spill write cancelled");
    }
    Ok(())
}

/// Dropping a JoinHandle cannot stop an already running blocking task.
/// Only the worker owns the data, its reservation and the open file.
#[derive(Debug)]
pub(crate) struct SpillTask<T> {
    cancelled: Arc<AtomicBool>,
    task: SpawnedTask<Result<T>>,
}

impl<T: Send + 'static> SpillTask<T> {
    pub(crate) fn spawn(write: impl FnOnce() -> Result<T> + Send + 'static) -> Self {
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        let task = SpawnedTask::spawn_blocking(move || CANCELLED.sync_scope(flag, write));
        Self { cancelled, task }
    }
}

impl<T> Future for SpillTask<T> {
    type Output = Result<T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.task).poll(cx).map(|result| {
            result.unwrap_or_else(|error| Err(DataFusionError::External(Box::new(error))))
        })
    }
}

impl<T> Drop for SpillTask<T> {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

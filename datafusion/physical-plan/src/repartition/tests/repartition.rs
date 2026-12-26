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
use crate::test::TestMemoryExec;
use crate::test::memory_pool::{WAIT, paused, sparse_batch};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;

#[tokio::test(flavor = "current_thread")]
async fn full_output_pool_does_not_block_the_runtime() -> Result<()> {
    let (pool, pause) = paused(1, 0);
    let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool.clone()).build_arc()?;
    let batch = sparse_batch()?;
    let input = TestMemoryExec::try_new_exec(&[vec![batch.clone()]], batch.schema(), None)?;
    let exec = RepartitionExec::try_new(input, Partitioning::RoundRobinBatch(2))?;
    let ctx = Arc::new(TaskContext::default().with_runtime(runtime));
    let left = exec.execute(0, ctx.clone())?;
    let right = exec.execute(1, ctx)?;
    let read = async {
        let mut rows: Vec<_> = left.try_collect().await?;
        rows.extend(right.try_collect::<Vec<_>>().await?);
        assert_eq!(rows, vec![batch]);
        Ok::<_, DataFusionError>(())
    };
    tokio::time::timeout(WAIT, async {
        let (result, ()) = tokio::join!(read, async { pause.blocked().await.send(()).unwrap() });
        result
    }).await.expect("repartition stalled")?;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

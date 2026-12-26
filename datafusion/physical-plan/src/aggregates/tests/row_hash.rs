use super::super::*;
use crate::aggregates::paired_tests::aggregate_exec::{one_row, plan};
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;

#[test]
fn ordered_binding_layout_remains_charged_across_actual_resize_and_drop() {
    let pool = Arc::new(GreedyMemoryPool::new(1 << 20)) as Arc<dyn MemoryPool>;
    let runtime = RuntimeEnvBuilder::default()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()
        .unwrap();
    let context = Arc::new(TaskContext::default().with_runtime(runtime));
    let aggregate = plan(true, true, AggregateMode::Single)
        .with_ordered_input_evaluator(Some(one_row));
    let mut stream =
        GroupedHashAggregateStreamInner::new(&aggregate, &context, 0).unwrap();
    let actual = stream.ordered_arguments.as_ref().unwrap();
    let expected = actual.capacity() * size_of::<Vec<Option<AsyncFuncExpr>>>()
        + actual
            .iter()
            .map(|arguments| arguments.capacity() * size_of::<Option<AsyncFuncExpr>>())
            .sum::<usize>()
        + stream.ordered_filters.as_ref().unwrap().capacity()
            * size_of::<Option<AsyncFuncExpr>>();
    assert_eq!(stream.ordered_binding_bytes().unwrap(), expected);
    assert!(expected > 0);
    for capacity in [0, 8, 64, 0] {
        stream.current_group_indices = Vec::with_capacity(capacity);
        stream.update_memory_reservation().unwrap();
        assert!(stream.reservation.size() >= expected);
        assert_eq!(pool.reserved(), stream.reservation.size());
    }
    assert!(matches!(stream.oom_mode, OutOfMemoryMode::ReportError));
    drop(stream);
    assert_eq!(pool.reserved(), 0);
}
#[test]
fn exact_live_ordered_layout_shortfall_is_refused_without_spilling_or_losing_charge() {
    let aggregate = plan(true, true, AggregateMode::Single)
        .with_ordered_input_evaluator(Some(one_row));
    let unbounded = Arc::new(TaskContext::default());
    let mut sizing =
        GroupedHashAggregateStreamInner::new(&aggregate, &unbounded, 0).unwrap();
    sizing.update_memory_reservation().unwrap();
    let required = sizing.reservation.size();
    assert!(required > sizing.ordered_binding_bytes().unwrap());
    drop(sizing);
    let pool = Arc::new(GreedyMemoryPool::new(required)) as Arc<dyn MemoryPool>;
    let runtime = RuntimeEnvBuilder::default()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()
        .unwrap();
    let context = Arc::new(TaskContext::default().with_runtime(runtime));
    let mut stream =
        GroupedHashAggregateStreamInner::new(&aggregate, &context, 0).unwrap();
    stream.update_memory_reservation().unwrap();
    let held = stream.reservation.size();
    stream.current_group_indices = Vec::with_capacity(64);
    assert!(matches!(
        stream.try_update_memory_reservation().unwrap_err(),
        DataFusionError::ResourcesExhausted(_)
    ));
    assert!(stream.spill_state.spills.is_empty());
    assert_eq!(stream.reservation.size(), held);
    assert_eq!(pool.reserved(), held);
    drop(stream);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn ordered_group_preflight_interns_the_whole_column_in_input_order() {
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;

    let context = Arc::new(TaskContext::default());
    let aggregate = plan(true, true, AggregateMode::Single)
        .with_ordered_input_evaluator(Some(one_row));
    let mut stream = GroupedHashAggregateStreamInner::new(&aggregate, &context, 0).unwrap();
    let input = RecordBatch::try_from_iter([
        ("g", Arc::new(Int64Array::from(vec![9, 2, 9, 2])) as ArrayRef),
        ("v", Arc::new(Int64Array::from(vec![Some(1), None, Some(3), Some(4)])) as ArrayRef),
    ]).unwrap();
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![col("v", &input.schema()).unwrap()])
            .schema(input.schema())
            .alias("count_v")
            .build().unwrap(),
    );
    stream.accumulators[0] = create_group_accumulator(&count, true).unwrap();
    stream.group_aggregate_batch_ordered(&input).await.unwrap();
    assert_eq!(stream.current_group_indices, [0, 1, 0, 1]);
    let counts = stream.accumulators[0].evaluate(EmitTo::All).unwrap();
    assert_eq!(counts.as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), &[2, 1]);
}

#[tokio::test]
async fn ordered_batches_refuse_reordering_where_mergeable_groups_spill() -> Result<()> {
    use crate::common::collect;
    use crate::execution_plan::ExecutionPlan;
    use crate::test::TestMemoryExec;
    use datafusion_execution::config::SessionConfig;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;

    let ordered = plan(true, true, AggregateMode::Single)
        .with_ordered_input_evaluator(Some(one_row));
    let schema = ordered.input_schema();
    let count = Arc::new(
        AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
            .schema(schema.clone())
            .alias("count_v")
            .build()?,
    );
    let pool = crate::test::memory_pool::bounded(128 << 10);
    let runtime = RuntimeEnvBuilder::default()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()?;
    let context = Arc::new(TaskContext::default()
        .with_session_config(SessionConfig::new().with_batch_size(32))
        .with_runtime(runtime));
    let mut batches = Vec::new();
    // 8192 keys and counts alone take 128 KiB. The group index and hash
    // table force pressure even without the mergeable plan's sort headroom.
    for block in 0..256_i64 {
        let keys = Int64Array::from_iter_values((0..32).map(|i| block * 32 + i));
        batches.push(RecordBatch::try_new(schema.clone(), vec![
            Arc::new(keys), Arc::new(Int64Array::from(vec![1; 32])),
        ])?);
    }
    // Isolate the stream's ordered-input contract using a batch-capable
    // accumulator. No numeric state or ordering decision is mocked on spill.
    let mut stream = GroupedHashAggregateStreamInner::new(&ordered, &context, 0)?;
    stream.accumulators[0] = create_group_accumulator(&count, true)?;
    let mut exhausted = false;
    for batch in &batches {
        stream.group_aggregate_batch_ordered(batch).await?;
        assert_eq!(stream.current_group_indices.len(), batch.num_rows());
        match stream.try_update_memory_reservation() {
            Err(DataFusionError::ResourcesExhausted(_)) => {
                exhausted = true;
                break;
            }
            other => assert!(other?.is_none()),
        }
    }
    assert!(exhausted && stream.spill_state.spills.is_empty());
    drop(stream);
    assert_eq!(pool.reserved(), 0);

    batches.extend_from_within(..);
    let mergeable = AggregateExec::try_new(
        AggregateMode::Single, ordered.group_expr().clone(), vec![count], vec![None],
        Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?), schema,
    )?;
    let output = collect(mergeable.execute(0, context)?).await?;
    let mut seen = vec![false; 256 * 32];
    for batch in output {
        let keys = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        let counts = batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        for (row, &key) in keys.values().iter().enumerate() {
            assert!(!std::mem::replace(&mut seen[key as usize], true));
            assert_eq!(counts.value(row), 2);
        }
    }
    assert!(seen.into_iter().all(|found| found));
    assert!(mergeable.metrics().unwrap().spill_count().unwrap() > 0);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn ordered_group_columns_require_passthrough_or_a_successful_probe() {
    use arrow::datatypes::{DataType, Field};
    use datafusion_expr::{
        ColumnarValue, ScalarExecutionRole, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
        Signature, Volatility,
    };
    use datafusion_physical_expr::{ScalarFunctionExpr, expressions::lit};

    #[derive(Debug, Eq, PartialEq, Hash)]
    struct Presenter(Signature, ScalarExecutionRole);

    impl ScalarUDFImpl for Presenter {
        fn as_any(&self) -> &dyn std::any::Any { self }
        fn name(&self) -> &str { "field" }
        fn signature(&self) -> &Signature { &self.0 }
        fn execution_role(&self, _: usize) -> ScalarExecutionRole { self.1 }
        fn return_type(&self, _: &[DataType]) -> Result<DataType> { Ok(DataType::Int64) }
        fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            // The computed key must not be called on single rows during replay.
            assert_eq!(args.number_rows, 4);
            Ok(args.args[0].clone())
        }
    }
    let wrap = |role, args: Vec<Arc<dyn PhysicalExpr>>| -> Arc<dyn PhysicalExpr> {
        let function = Presenter(Signature::any(args.len(), Volatility::Immutable), role);
        Arc::new(ScalarFunctionExpr::new(
            "field", Arc::new(ScalarUDF::from(function)), args,
            Arc::new(Field::new("g", DataType::Int64, true)), Default::default(),
        ))
    };
    let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("g", 0));
    let pass = ScalarExecutionRole::ValuePassthrough;
    let wrapped = wrap(pass, vec![column.clone()]);
    assert!(ordered_group_column(wrap(pass, vec![wrapped]).as_ref()));
    assert!(!ordered_group_column(wrap(pass, vec![lit(1i64)]).as_ref()));
    assert!(!ordered_group_column(wrap(pass, vec![column.clone(), column.clone()]).as_ref()));
    assert!(!ordered_group_column(wrap(ScalarExecutionRole::Ordinary, vec![column]).as_ref()));

    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    fn probe<'a>(
        expr: &'a Arc<dyn PhysicalExpr>,
        batch: &'a RecordBatch,
        options: &'a Arc<ConfigOptions>,
    ) -> futures::future::BoxFuture<'a, Result<Option<ArrayRef>>> {
        if expr.as_any().is::<ScalarFunctionExpr>() {
            return Box::pin(async move {
                expr.evaluate(batch)?.into_array_of_size(batch.num_rows()).map(Some)
            });
        }
        one_row(expr, batch, options)
    }
    let input = RecordBatch::try_from_iter([
        ("g", Arc::new(Int64Array::from(vec![2, 4, 2, 2])) as ArrayRef),
        ("v", Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef),
    ]).unwrap();
    let key = wrap(ScalarExecutionRole::Ordinary, vec![
        Arc::new(Column::new("g", 0)), lit("control"),
    ]);
    for replay in [false, true] {
        let plan = plan(true, true, AggregateMode::Single)
            .with_ordered_input_evaluator(Some(probe));
        let mut stream = GroupedHashAggregateStreamInner::new(
            &plan, &Arc::new(TaskContext::default()), 0,
        ).unwrap();
        stream.group_by = Arc::new(PhysicalGroupBy::new_single(vec![(key.clone(), "g".into())]));
        if replay {
            // Decline only the argument, leaving the clean computed key live.
            stream.aggregate_arguments[0][0] = lit(1_i64);
        }
        let count = Arc::new(AggregateExprBuilder::new(
            count_udaf(), stream.aggregate_arguments[0].clone(),
        ).schema(input.schema()).alias("n").build().unwrap());
        stream.accumulators[0] = create_group_accumulator(&count, true).unwrap();
        stream.group_aggregate_batch_ordered(&input).await.unwrap();
        let (vector, scalar) = stream.ordered_rows.as_ref().unwrap();
        assert_eq!((vector.value(), scalar.value()), if replay { (0, 4) } else { (4, 0) });
        let counts = stream.accumulators[0].evaluate(EmitTo::All).unwrap();
        assert_eq!(counts.as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), &[3, 1]);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn high_cardinality_view_spills_merge_under_fallible_admission() -> Result<()> {
    use crate::test::TestMemoryExec;
    use arrow::array::{ArrayRef, Int64Array, StringViewArray, StringViewBuilder};
    use arrow::buffer::Buffer;
    use datafusion_execution::config::SessionConfig;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;
    use futures::TryStreamExt;

    const ROWS: usize = 32_768;
    const WIDTH: usize = 128;
    let mut keys = StringViewBuilder::new();
    for parity in 0..2 {
        let mut bytes = Vec::with_capacity(ROWS / 2 * WIDTH);
        for i in (parity..ROWS).step_by(2) {
            bytes.extend_from_slice(format!("{i:0width$}", width = WIDTH).as_bytes());
        }
        let block = keys.append_block(Buffer::from_vec(bytes));
        for row in 0..ROWS / 2 {
            keys.try_append_view(block, (row * WIDTH) as u32, WIDTH as u32)?;
        }
    }
    let batch = RecordBatch::try_from_iter([
        ("k", Arc::new(keys.finish()) as ArrayRef),
        ("v", Arc::new(Int64Array::from(vec![1; ROWS])) as ArrayRef),
    ])?;
    let schema = batch.schema();
    let count = AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
        .schema(schema.clone()).alias("n").build()?;
    let agg = AggregateExec::try_new(
        AggregateMode::Single,
        PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".into())]),
        vec![Arc::new(count)],
        vec![None],
        Arc::new(TestMemoryExec::try_new(&[vec![]], schema.clone(), None)?),
        schema,
    )?;
    use crate::test::memory_pool::{WAIT, paused};
    let (pool, pause) = paused(32 << 20, 1);
    let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool.clone()).build_arc()?;
    let ctx = Arc::new(TaskContext::default()
        .with_session_config(SessionConfig::new().with_batch_size(1024))
        .with_runtime(runtime.clone()));
    let mut stream = GroupedHashAggregateStreamInner::new(&agg, &ctx, 0)?;
    stream.group_aggregate_batch(&batch)?;
    stream.update_memory_reservation()?;
    stream.exec_state = stream.spill()?.expect("nonempty run");
    let release = pause.blocked().await;
    let rows = stream.spill_state.spill_manager.metrics.spilled_rows.clone();
    assert_eq!(rows.value(), 1024);
    assert!(futures::poll!(Box::pin(stream.try_next())).is_pending());
    drop(stream);
    assert!(pool.reserved() >= WIDTH * ROWS);
    assert_eq!(runtime.disk_manager.spilling_progress().active_files_count, 1);
    release.send(()).unwrap();
    tokio::time::timeout(WAIT, async {
        while pool.reserved() != 0 || runtime.disk_manager.used_disk_space() != 0
            || runtime.disk_manager.spilling_progress().active_files_count != 0
        {
            tokio::task::yield_now().await;
        }
    }).await.expect("cancelled hash spill retained the run");
    assert_eq!(rows.value(), 1024);
    assert_eq!(runtime.disk_manager.used_disk_space(), 0);

    let mut stream = GroupedHashAggregateStreamInner::new(&agg, &ctx, 0)?;
    for _ in 0..2 {
        stream.group_aggregate_batch(&batch)?;
        stream.update_memory_reservation()?;
        stream.exec_state = stream.spill()?.expect("nonempty run");
        tokio::time::timeout(WAIT, poll_fn(
            |cx| stream.poll_spill(cx),
        )).await.expect("hash spill stalled")?;
        let run = stream.spill_state.spills.last().unwrap();
        assert!(std::fs::metadata(run.file.path())?.len() <= (2 * WIDTH * ROWS) as u64);
        assert!(run.max_record_batch_memory <= 1024 * WIDTH * 2);
    }
    assert_eq!(stream.spill_state.spills.len(), 2);
    let mut seen = vec![false; ROWS];
    while let Some(output) = tokio::time::timeout(WAIT, stream.try_next()).await.unwrap()? {
        let keys = output.column(0).as_any().downcast_ref::<StringViewArray>().unwrap();
        let counts = output.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        for (key, count) in keys.iter().zip(counts.iter()) {
            let i = key.unwrap().parse::<usize>().unwrap();
            assert!(!std::mem::replace(&mut seen[i], true));
            assert_eq!(count, Some(2));
        }
    }
    assert!(seen.into_iter().all(|found| found));
    drop(stream);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn partial_skip_releases_hash_storage_but_holds_the_unsent_batch() -> Result<()> {
    use crate::test::TestMemoryExec;
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;
    use futures::TryStreamExt;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = |keys: Vec<i64>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(keys.clone())),
                Arc::new(Int64Array::from(keys)),
            ],
        )
    };
    let probe = batch((0..4096).collect())?;
    let next = batch(vec![3, 3, 4096])?;
    let source = TestMemoryExec::try_new(&[vec![next]], schema.clone(), None)?;
    let group = PhysicalGroupBy::new_single(vec![
        (col("k", &schema)?, "k".into()),
        (col("v", &schema)?, "v".into()),
    ]);
    let count = AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
        .schema(schema.clone())
        .alias("n")
        .build()?;
    let agg = AggregateExec::try_new(
        AggregateMode::Partial,
        group,
        vec![Arc::new(count)],
        vec![None],
        Arc::new(source),
        schema,
    )?;
    let normal = crate::test::memory_pool::bounded(8 << 20);
    let ctx = TaskContext::default().with_runtime(
        RuntimeEnvBuilder::new().with_memory_pool(normal.clone()).build_arc()?,
    );
    let mut config = ctx.session_config().clone().with_batch_size(1024);
    config
        .options_mut()
        .execution
        .skip_partial_aggregation_probe_rows_threshold = 4097;
    let ctx = Arc::new(ctx.with_session_config(config));
    let mut stream = GroupedHashAggregateStreamInner::new(&agg, &ctx, 0)?;
    stream.group_aggregate_batch(&probe)?;
    stream.finish_input_batch(probe.num_rows())?;
    assert!(matches!(stream.exec_state, ExecutionState::ReadingInput));
    let before = stream.reservation.size();
    stream.group_aggregate_batch(&probe.slice(0, 1))?;
    stream.finish_input_batch(1)?;
    let ExecutionState::ProducingOutput(ref output) = stream.exec_state else {
        panic!("expected a partial output before skipping");
    };
    let held = get_record_batch_memory_size(output);
    let draining = stream.reservation.size();
    assert!(held > 0 && draining >= held && draining < before);
    assert_eq!(stream.current_group_indices.capacity(), 0);
    assert!(stream.group_values.is_empty());
    let mut total = 0_i64;
    for i in 0..4 {
        let slice = stream.try_next().await?.unwrap();
        assert_eq!(slice.num_rows(), 1024);
        total += slice
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .iter()
            .sum::<i64>();
        if i < 3 {
            assert_eq!(stream.reservation.size(), draining);
        }
    }
    assert_eq!(total, 4097);
    assert!(matches!(
        stream.exec_state,
        ExecutionState::SkippingAggregation
    ));
    assert_eq!(stream.reservation.size(), draining - held);
    let states = stream.try_next().await?.unwrap();
    for (column, expected) in [(0, [3_i64, 3, 4096]), (2, [1, 1, 1])] {
        let values = states
            .column(column)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.values().as_ref(), &expected);
    }
    assert_eq!(stream.current_group_indices.capacity(), 0);
    assert!(stream.try_next().await?.is_none());
    drop(stream);
    assert_eq!(normal.reserved(), 0);

    // The probe can tip on its first batch, before the table has ever
    // been charged. Even a pool smaller than the output must let it drain.
    let mut config = ctx.session_config().clone();
    config
        .options_mut()
        .execution
        .skip_partial_aggregation_probe_rows_threshold = 4096;
    let pool = crate::test::memory_pool::bounded(held / 2);
    let runtime = RuntimeEnvBuilder::default()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()?;
    let small = Arc::new(
        TaskContext::default()
            .with_runtime(runtime)
            .with_session_config(config),
    );
    let mut tight = GroupedHashAggregateStreamInner::new(&agg, &small, 0)?;
    tight.group_aggregate_batch(&probe)?;
    tight.finish_input_batch(probe.num_rows())?;
    let ExecutionState::ProducingOutput(ref output) = tight.exec_state else {
        panic!("expected the drained state even under memory pressure");
    };
    let retained = get_record_batch_memory_size(output);
    let charged = tight.reservation.size();
    let base = tight.reservation_size(0)?;
    assert!(retained > held / 2);
    assert_eq!(pool.reserved(), held / 2);
    assert_eq!(charged, pool.reserved());
    assert!(tight.spill_state.peak_mem_used.value() >= base + retained);
    for _ in 0..4 {
        assert_eq!(tight.reservation.size(), charged);
        let slice = tight.try_next().await?.unwrap();
        assert_eq!(slice.num_rows(), 1024);
        let counts = slice.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
        assert!(counts.iter().all(|count| count == Some(1)));
    }
    assert!(matches!(
        tight.exec_state,
        ExecutionState::SkippingAggregation
    ));
    assert_eq!(tight.reservation.size(), charged.min(base));
    assert_eq!(tight.try_next().await?.unwrap().num_rows(), 3);
    assert!(tight.try_next().await?.is_none());
    drop(tight);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

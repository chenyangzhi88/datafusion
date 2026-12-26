use crate::test::TestMemoryExec;
use crate::windows::{BoundedWindowAggExec, create_window_expr};
use crate::{ExecutionPlan, InputOrderMode};
use arrow::array::{Int64Array, RecordBatch};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::{Result, ScalarValue};
use datafusion_execution::TaskContext;
use datafusion_expr::{WindowFrame, WindowFrameBound, WindowFrameUnits, WindowFunctionDefinition};
use datafusion_functions_aggregate::count::count_udaf;
use datafusion_functions_window::lead_lag::{lag_udwf, lead_udwf};
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr, expressions::col};
use futures::TryStreamExt;
use std::sync::Arc;

#[tokio::test]
async fn closed_and_split_partitions_use_the_same_rows() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let k = col("k", &schema)?;
    let v = col("v", &schema)?;
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![None, None, None, None, Some(1), Some(1), Some(2), Some(2), Some(2), Some(2)])),
        Arc::new(Int64Array::from(vec![Some(1), None, Some(3), Some(4), Some(5), Some(6), Some(7), Some(8), Some(9), Some(10)])),
    ])?;
    let batches = vec![data.slice(0, 1), data.slice(1, 2), data.slice(3, 4), data.slice(7, 1), data.slice(8, 2)];
    let order = LexOrdering::new([PhysicalSortExpr::new_default(k.clone())]).unwrap();
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![order])?);
    for (function, expected) in [
        (WindowFunctionDefinition::AggregateUDF(count_udaf()), vec![Some(3), Some(3), Some(3), Some(3), Some(2), Some(2), Some(4), Some(4), Some(4), Some(4)]),
        (WindowFunctionDefinition::WindowUDF(lag_udwf()), vec![None, Some(1), None, Some(3), None, Some(5), None, Some(7), Some(8), Some(9)]),
        (WindowFunctionDefinition::WindowUDF(lead_udwf()), vec![None, Some(3), Some(4), None, Some(6), None, Some(8), Some(9), Some(10), None]),
    ] {
        let frame = WindowFrame::new_bounds(WindowFrameUnits::Range,
            WindowFrameBound::Preceding(ScalarValue::UInt64(None)), WindowFrameBound::CurrentRow);
        let expr = create_window_expr(&function, "w".into(), std::slice::from_ref(&v),
            std::slice::from_ref(&k), &[], Arc::new(frame), schema.clone(), false, false, None)?;
        let plan = BoundedWindowAggExec::try_new(vec![expr], input.clone(), InputOrderMode::Sorted, false)?;
        let result: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?.try_collect().await?;
        let output = concat_batches(&plan.schema(), &result)?;
        assert_eq!(output.column(1), data.column(1));
        assert_eq!(output.column(2).as_any().downcast_ref::<Int64Array>().unwrap(), &Int64Array::from(expected));
    }
    Ok(())
}

#[tokio::test]
async fn cumulative_range_keeps_null_peers_and_waits_for_split_ties() -> Result<()> {
    use datafusion_functions_window::nth_value::first_value_udwf;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let v = col("v", &schema)?;
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![None, None, Some(3), Some(3), Some(3), Some(1)])),
        Arc::new(Int64Array::from(vec![Some(8), None, Some(3), Some(4), Some(5), Some(6)])),
    ])?;
    let key = PhysicalSortExpr::new(col("k", &schema)?,
        arrow::compute::SortOptions { descending: true, nulls_first: true });
    let batches = vec![data.slice(0, 3), data.slice(3, 1), data.slice(4, 2)];
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![LexOrdering::new([key.clone()]).unwrap()])?);
    let mut exprs = vec![];
    for (name, function) in [
        ("count", WindowFunctionDefinition::AggregateUDF(count_udaf())),
        ("first", WindowFunctionDefinition::WindowUDF(first_value_udwf())),
    ] {
        let frame = WindowFrame::new_bounds(WindowFrameUnits::Range,
            WindowFrameBound::Preceding(ScalarValue::UInt64(None)), WindowFrameBound::CurrentRow);
        exprs.push(create_window_expr(&function, name.into(), std::slice::from_ref(&v),
            &[], std::slice::from_ref(&key), Arc::new(frame), schema.clone(), false, false, None)?);
    }
    let plan = BoundedWindowAggExec::try_new(exprs, input, InputOrderMode::Sorted, false)?;
    let result: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?.try_collect().await?;
    let output = concat_batches(&plan.schema(), &result)?;
    assert_eq!(output.column(2).as_any().downcast_ref::<Int64Array>().unwrap(), &Int64Array::from(vec![1, 1, 4, 4, 4, 5]));
    assert_eq!(output.column(3).as_any().downcast_ref::<Int64Array>().unwrap(), &Int64Array::from(vec![8; 6]));
    Ok(())
}

#[tokio::test]
async fn sorted_complete_partitions_match_materialized_windows() -> Result<()> {
    use crate::windows::{WindowAggExec, closed};
    use arrow::array::Date32Array;
    use datafusion_functions_window::nth_value::first_value_udwf;
    use datafusion_physical_expr::expressions::lit;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Date32, true),
        Field::new("v", DataType::Int64, true),
        Field::new("d", DataType::Int64, false),
    ]));
    let k = col("k", &schema)?;
    let v = col("v", &schema)?;
    let d = col("d", &schema)?;
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Date32Array::from(vec![
            None, None, Some(1), Some(2), Some(2), Some(3), Some(4), Some(4),
            Some(5), Some(5), Some(6), Some(7), Some(8), Some(9), Some(9),
        ])),
        Arc::new(Int64Array::from(vec![
            None, Some(2), Some(3), Some(4), Some(5), None, Some(7), None,
            Some(9), Some(10), Some(11), Some(12), None, Some(14), Some(15),
        ])),
        Arc::new(Int64Array::from_iter_values(100..115)),
    ])?;
    let order = PhysicalSortExpr::new_default(k.clone());
    let frame = Arc::new(WindowFrame::new_bounds(WindowFrameUnits::Range,
        WindowFrameBound::Preceding(ScalarValue::UInt64(None)), WindowFrameBound::CurrentRow));
    let mut exprs = Vec::new();
    for (name, function, args) in [
        ("lag", WindowFunctionDefinition::WindowUDF(lag_udwf()), vec![v.clone(), lit(1_i64), lit(-9_i64)]),
        ("lead", WindowFunctionDefinition::WindowUDF(lead_udwf()), vec![v.clone(), lit(1_i64), d.clone()]),
        ("first", WindowFunctionDefinition::WindowUDF(first_value_udwf()), vec![v.clone()]),
        ("count", WindowFunctionDefinition::AggregateUDF(count_udaf()), vec![v.clone()]),
    ] {
        let expr = create_window_expr(&function, name.into(), &args,
            std::slice::from_ref(&k), &[], frame.clone(), schema.clone(), false, false, None)?;
        assert!(closed::eligible(expr.as_ref(), &schema), "{name}");
        exprs.push(expr);
    }
    let ignore = create_window_expr(&WindowFunctionDefinition::WindowUDF(lag_udwf()),
        "ignore".into(), &[v], std::slice::from_ref(&k), &[], frame,
        schema.clone(), true, false, None)?;
    assert!(!closed::eligible(ignore.as_ref(), &schema));

    // The second batch continues a partition, the third starts exactly at
    // a boundary. Compare also with entirely single-row and NULL-key batches.
    for sizes in [vec![4, 6, 1, 4], vec![1; 15], vec![2, 13], vec![15]] {
        let mut start = 0;
        let batches = sizes.into_iter().map(|size| {
            let batch = data.slice(start, size);
            start += size;
            batch
        }).collect::<Vec<_>>();
        let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
            .try_with_sort_information(vec![LexOrdering::new([order.clone()]).unwrap()])?);
        let expected = WindowAggExec::try_new(exprs.clone(), input.clone(), false)?;
        let actual = BoundedWindowAggExec::try_new(
            exprs.clone(), input.clone(), InputOrderMode::Sorted, false,
        )?;
        let context = Arc::new(TaskContext::default());
        let rows: Vec<_> = expected.execute(0, context.clone())?.try_collect().await?;
        let expected = concat_batches(&expected.schema(), &rows)?;
        let rows: Vec<_> = actual.execute(0, context.clone())?.try_collect().await?;
        let actual = concat_batches(&actual.schema(), &rows)?;
        assert_eq!(actual, expected);

        let count = WindowAggExec::try_new(vec![exprs[3].clone()], input, false)?;
        let rows: Vec<_> = count.execute(0, context)?.try_collect().await?;
        assert_eq!(rows[0].column(3), expected.column(6));
    }
    Ok(())
}

#[tokio::test]
async fn materialized_totals_reuse_composite_partition_ranges() -> Result<()> {
    use crate::windows::{WindowAggExec, closed};
    use datafusion_functions_aggregate::sum::sum_udaf;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("o", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![1, 1, 1, 2, 2, 2, 3])),
        Arc::new(Int64Array::from(vec![None, None, Some(1), Some(1), Some(1), Some(1), Some(1)])),
        Arc::new(Int64Array::from(vec![None, None, Some(i64::MIN), Some(i64::MAX), None, Some(-1), Some(7)])),
    ])?;
    let keys = [col("k", &schema)?, col("o", &schema)?];
    let order = LexOrdering::new(keys.iter().cloned().map(PhysicalSortExpr::new_default)).unwrap();
    let input = TestMemoryExec::try_new(
        &[vec![data.slice(0, 4), data.slice(4, 3)]], schema.clone(), None,
    )?.try_with_sort_information(vec![order])?;
    let expr = create_window_expr(
        &WindowFunctionDefinition::AggregateUDF(sum_udaf()), "total".into(),
        &[col("v", &schema)?], &keys, &[], Arc::new(WindowFrame::new(None)),
        schema, false, false, None,
    )?;
    assert!(closed::grouped(expr.as_ref(), &data.schema()));
    let exec = WindowAggExec::try_new(vec![expr], Arc::new(input), false)?;
    let rows: Vec<_> = exec.execute(0, Arc::new(TaskContext::default()))?
        .try_collect().await?;
    let total = i64::MAX - 1;
    let expected = Int64Array::from(vec![
        None, None, Some(i64::MIN), Some(total), Some(total), Some(total), Some(7),
    ]);
    assert_eq!(rows[0].column(3).as_any().downcast_ref::<Int64Array>(), Some(&expected));
    Ok(())
}

#[tokio::test]
async fn decimal_shifts_match_single_row_batches_across_peers() -> Result<()> {
    use arrow::array::Decimal128Array;
    use crate::windows::closed;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("o", DataType::Int64, false),
        Field::new("v", DataType::Decimal128(15, 2), true),
    ]));
    let limit = 999_999_999_999_999_i128;
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![0, 1, 1, 1, 1, 2, 3, 3, 4, 4, 5])),
        Arc::new(Int64Array::from(vec![0, 1, 1, 2, 3, 0, 0, 0, 0, 1, 0])),
        Arc::new(Decimal128Array::from(vec![
            None, Some(limit), None, Some(-limit), Some(0), Some(3), None, None,
            Some(limit), Some(-limit), Some(9),
        ]).with_precision_and_scale(15, 2)?),
    ])?;
    let k = col("k", &schema)?;
    let order = PhysicalSortExpr::new_default(col("o", &schema)?);
    let ordering = LexOrdering::new([
        PhysicalSortExpr::new_default(k.clone()), order.clone(),
    ]).unwrap();
    let mut exprs = Vec::new();
    for (name, fun) in [("prev", lag_udwf()), ("next", lead_udwf())] {
        let expr = create_window_expr(
            &WindowFunctionDefinition::WindowUDF(fun), name.into(), &[col("v", &schema)?],
            std::slice::from_ref(&k), std::slice::from_ref(&order),
            Arc::new(WindowFrame::new(Some(false))), schema.clone(), false, false, None,
        )?;
        assert!(closed::eligible(expr.as_ref(), &schema));
        exprs.push(expr);
    }
    let mut reference = None;
    for sizes in [vec![], vec![1; 11], vec![11], vec![2, 4, 5], vec![5, 4, 2]] {
        let mut start = 0;
        let batches = sizes.into_iter().map(|len| {
            let batch = data.slice(start, len);
            start += len;
            batch
        }).collect::<Vec<_>>();
        let input = TestMemoryExec::try_new(&[batches], schema.clone(), None)?
            .try_with_sort_information(vec![ordering.clone()])?;
        let exec = BoundedWindowAggExec::try_new(
            exprs.clone(), Arc::new(input), InputOrderMode::Sorted, false,
        )?;
        let rows: Vec<_> = exec.execute(0, Arc::new(TaskContext::default()))?
            .try_collect().await?;
        let actual = concat_batches(&exec.schema(), &rows)?;
        assert_eq!(actual.num_rows(), start);
        if let Some(expected) = &reference {
            assert_eq!(&actual, expected);
        } else if start != 0 {
            reference = Some(actual);
        }
    }
    Ok(())
}

#[tokio::test]
async fn failing_partition_keeps_the_previous_batch_and_error_boundary() -> Result<()> {
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, lit};

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let k = col("k", &schema)?;
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![1, 1, 2, 3, 4, 5])),
        Arc::new(Int64Array::from(vec![1, 2, 3, 4, 0, 6])),
    ])?;
    let batches = vec![data.slice(0, 3), data.slice(3, 3)];
    let order = LexOrdering::new([PhysicalSortExpr::new_default(k.clone())]).unwrap();
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![order])?);
    let quotient = BinaryExpr::new(lit(12_i64), Operator::Divide, col("v", &schema)?);
    let expr = create_window_expr(&WindowFunctionDefinition::WindowUDF(lag_udwf()),
        "w".into(), &[Arc::new(quotient)], &[k], &[], Arc::new(WindowFrame::new(None)),
        schema.clone(), false, false, None)?;
    assert!(!crate::windows::closed::eligible(expr.as_ref(), &schema));
    let plan = BoundedWindowAggExec::try_new(vec![expr], input, InputOrderMode::Sorted, false)?;
    let mut stream = plan.execute(0, Arc::new(TaskContext::default()))?;
    let first = stream.try_next().await?.unwrap();
    assert_eq!(first.num_rows(), 3);
    assert_eq!(first.column(2).as_any().downcast_ref::<Int64Array>().unwrap(),
        &Int64Array::from(vec![None, Some(12), None]));
    let error = stream.try_next().await.unwrap_err().to_string().to_lowercase();
    assert!(error.contains("zero"), "{error}");
    Ok(())
}

#[tokio::test]
async fn sorted_prefix_peers_stop_at_partition_boundaries() -> Result<()> {
    use crate::windows::WindowAggExec;
    use datafusion_functions_window::nth_value::last_value_udwf;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("o", DataType::Int64, true),
        Field::new("v", DataType::Int64, false),
    ]));
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![1, 1, 2, 2, 2, 3, 3, 4])),
        Arc::new(Int64Array::from(vec![None, None, None, Some(1), Some(1), Some(1), Some(1), Some(1)])),
        Arc::new(Int64Array::from_iter_values(1..=8)),
    ])?;
    let k = col("k", &schema)?;
    let o = PhysicalSortExpr::new_default(col("o", &schema)?);
    let order = LexOrdering::new([PhysicalSortExpr::new_default(k.clone()), o.clone()]).unwrap();
    let input = Arc::new(TestMemoryExec::try_new(&[vec![data.slice(0, 6), data.slice(6, 2)]],
        schema.clone(), None)?.try_with_sort_information(vec![order])?);
    let mut exprs = Vec::new();
    for (name, strict) in [("peers", false), ("rows", true)] {
        exprs.push(create_window_expr(&WindowFunctionDefinition::WindowUDF(last_value_udwf()),
            name.into(), &[col("v", &schema)?], std::slice::from_ref(&k), std::slice::from_ref(&o),
            Arc::new(WindowFrame::new(Some(strict))), schema.clone(), false, false, None)?);
    }
    let oracle = WindowAggExec::try_new(exprs.clone(), input.clone(), false)?;
    let plan = BoundedWindowAggExec::try_new(exprs, input, InputOrderMode::Sorted, false)?;
    let context = Arc::new(TaskContext::default());
    let rows: Vec<_> = oracle.execute(0, context.clone())?.try_collect().await?;
    let expected = concat_batches(&oracle.schema(), &rows)?;
    let rows: Vec<_> = plan.execute(0, context)?.try_collect().await?;
    let actual = concat_batches(&plan.schema(), &rows)?;
    assert_eq!(actual, expected);
    assert_eq!(actual.column(3).as_any().downcast_ref::<Int64Array>().unwrap(),
        &Int64Array::from(vec![2, 2, 3, 5, 5, 7, 7, 8]));
    assert_eq!(actual.column(4), actual.column(2));
    Ok(())
}

#[tokio::test]
async fn opposite_single_row_frames_stream_without_partition_by() -> Result<()> {
    use datafusion_functions_window::nth_value::first_value_udwf;
    use datafusion_physical_expr::window::{StandardWindowExpr, WindowExpr};

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, true),
    ]));
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from_iter_values(0..8)),
        Arc::new(Int64Array::from(vec![
            Some(3), None, Some(5), Some(1), Some(4), None, Some(8), Some(9),
        ])),
    ])?;
    let order = PhysicalSortExpr::new_default(col("k", &schema)?);
    let batches = vec![data.slice(0, 4), data.slice(4, 1), data.slice(5, 3)];
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![LexOrdering::new([order.clone()]).unwrap()])?);
    let mut exprs: Vec<Arc<dyn WindowExpr>> = Vec::new();
    for (name, bound) in [
        ("prev", WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1)))),
        ("next", WindowFrameBound::Following(ScalarValue::UInt64(Some(1)))),
    ] {
        let frame = WindowFrame::new_bounds(WindowFrameUnits::Rows, bound.clone(), bound);
        let expr = create_window_expr(
            &WindowFunctionDefinition::WindowUDF(first_value_udwf()), name.into(),
            &[col("v", &schema)?], &[], std::slice::from_ref(&order),
            Arc::new(frame), schema.clone(), false, false, None,
        )?;
        let bound = expr.as_any().downcast_ref::<StandardWindowExpr>().unwrap()
            .with_frame_position(1);
        exprs.push(Arc::new(bound));
    }
    let plan = BoundedWindowAggExec::try_new(exprs, input, InputOrderMode::Sorted, false)?;
    let result: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?.try_collect().await?;
    assert!(result.iter().filter(|batch| batch.num_rows() > 0).count() > 1);
    let out = concat_batches(&plan.schema(), &result)?;
    for (index, expected) in [
        (2, vec![None, Some(3), None, Some(5), Some(1), Some(4), None, Some(8)]),
        (3, vec![None, Some(5), Some(1), Some(4), None, Some(8), Some(9), None]),
    ] {
        assert_eq!(out.column(index).as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(expected));
    }
    Ok(())
}

#[tokio::test]
async fn frame_positions_match_scalar_evaluators_across_pruning_and_empty_frames() -> Result<()> {
    use arrow::array::{ArrayRef, Date32Array, Decimal128Array, Float64Array, StringArray};
    use datafusion_expr::WindowFrameBound::{CurrentRow, Following, Preceding};
    use datafusion_functions_window::nth_value::{
        NthValue, first_value_udwf, last_value_udwf, nth_value_udwf,
    };
    use datafusion_physical_expr::expressions::lit;
    use datafusion_physical_expr::window::{StandardWindowExpr, WindowExpr};

    let values = [Some(4), Some(9), None, Some(2), None, Some(6), Some(7),
        Some(1), None, Some(3), Some(8), None, Some(5), Some(0)];
    let inputs: Vec<ArrayRef> = vec![
        Arc::new(Float64Array::from(values.map(|v| v.map(f64::from)).to_vec())),
        Arc::new(Date32Array::from(values.to_vec())),
        Arc::new(Decimal128Array::from(values.map(|v| v.map(i128::from)).to_vec())
            .with_precision_and_scale(15, 2)?),
        Arc::new(StringArray::from(values.map(|v| v.map(|n| format!("值{n}"))).to_vec())),
    ];
    let one = ScalarValue::UInt64(Some(1));
    let frames = [
        WindowFrame::new(Some(false)),
        WindowFrame::new(Some(true)),
        WindowFrame::new(None),
        WindowFrame::new_bounds(WindowFrameUnits::Rows, Preceding(one.clone()), Preceding(one.clone())),
        WindowFrame::new_bounds(WindowFrameUnits::Rows, Following(one.clone()), Following(one.clone())),
        WindowFrame::new_bounds(WindowFrameUnits::Rows, Preceding(one.clone()), Following(one.clone())),
        WindowFrame::new_bounds(WindowFrameUnits::Rows, CurrentRow, Following(one)),
    ];
    for column in inputs {
        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int64, false),
            Field::new("k", DataType::Int64, true),
            Field::new("v", column.data_type().clone(), true),
        ]));
        let data = RecordBatch::try_new(schema.clone(), vec![
            Arc::new(Int64Array::from(vec![0,0,0,0,0,0,0,0,1,2,2,3,3,3])),
            Arc::new(Int64Array::from(vec![None, None, Some(1), Some(2), Some(2), Some(3),
                Some(4), Some(5), None, Some(1), Some(1), Some(1), Some(1), Some(2)])),
            column,
        ])?;
        let p = col("p", &schema)?;
        let k = PhysicalSortExpr::new(col("k", &schema)?,
            arrow::compute::SortOptions { descending: false, nulls_first: true });
        let order = LexOrdering::new([PhysicalSortExpr::new_default(p.clone()), k.clone()]).unwrap();
        // Split a peer group, then allow pruning before the third batch.
        // The final batch contains closed partitions, including a singleton.
        let batches = vec![data.slice(0, 4), data.slice(4, 1), data.slice(5, 9)];
        let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
            .try_with_sort_information(vec![order])?);
        for frame in &frames {
            let mut slow = Vec::new();
            let mut fast: Vec<Arc<dyn WindowExpr>> = Vec::new();
            for (name, fun, n) in [
                ("first", first_value_udwf(), None),
                ("last", last_value_udwf(), None),
                ("nth", nth_value_udwf(), Some(2_i64)),
                ("back", nth_value_udwf(), Some(-2_i64)),
            ] {
                let mut args = vec![col("v", &schema)?];
                if let Some(n) = n {
                    args.push(lit(n));
                }
                let pos = fun.inner().as_any().downcast_ref::<NthValue>().unwrap()
                    .frame_position(&args)?;
                let original = create_window_expr(&WindowFunctionDefinition::WindowUDF(fun),
                    name.into(), &args, std::slice::from_ref(&p), std::slice::from_ref(&k),
                    Arc::new(frame.clone()), schema.clone(), false, false, None)?;
                let bound = original.as_any().downcast_ref::<StandardWindowExpr>().unwrap()
                    .with_frame_position(pos);
                assert!(bound.can_take_frame_values(data.column(2).data_type()));
                let first = data.slice(0, 8);
                assert_eq!(original.evaluate(&first)?.to_data(), bound.evaluate(&first)?.to_data());
                slow.push(original);
                fast.push(Arc::new(bound));
            }
            if frame.end_bound.is_unbounded() {
                continue;
            }
            let run = |exprs| {
                let input = input.clone();
                async move {
                    let plan = BoundedWindowAggExec::try_new(
                        exprs, input, InputOrderMode::Sorted, false,
                    )?;
                    let batches: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?
                        .try_collect().await?;
                    Ok::<_, datafusion_common::DataFusionError>((
                        batches.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
                        concat_batches(&plan.schema(), &batches)?,
                    ))
                }
            };
            let expected = run(slow.clone()).await?;
            assert_eq!(expected.1.num_rows(), data.num_rows());
            assert_eq!(run(fast.clone()).await?, expected, "{frame:?}");
            if data.column(2).data_type() == &DataType::Float64
                && frame.units == WindowFrameUnits::Range
            {
                // FIRST/LAST alone also take the shared closed-partition path.
                assert!(crate::windows::closed::eligible(fast[0].as_ref(), &schema));
                assert_eq!(run(fast[..2].to_vec()).await?, run(slow[..2].to_vec()).await?);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn fixed_rows_match_original_deltas_across_batches() -> Result<()> {
    use arrow::array::{ArrayRef, Decimal128Array, Float64Array};
    use datafusion_functions_aggregate::sum::sum_udaf;
    use datafusion_physical_expr::expressions::lit;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("n", DataType::Int64, true),
        Field::new("d", DataType::Decimal128(18, 2), true),
        Field::new("f", DataType::Float64, true),
    ]));
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from_iter_values(0..11)),
        Arc::new(Int64Array::from(vec![None, None, Some(3), Some(-3), Some(5), None,
            Some(1), Some(2), None, Some(-6), None])),
        Arc::new(Decimal128Array::from(vec![None, Some(1), Some(-1), Some(99_999_999_999),
            Some(1), None, Some(-100_000_000_000), None, Some(10), Some(-1), None])
            .with_precision_and_scale(18, 2)?),
        Arc::new(Float64Array::from(vec![Some(1e16), Some(1.0), Some(-1e16), None, Some(0.25),
            Some(3.0), Some(-3.0), None, Some(9.0), Some(-0.5), None])),
    ])?;
    let order = PhysicalSortExpr::new_default(col("id", &schema)?);
    let batches = vec![data.slice(0, 1), data.slice(1, 2), data.slice(3, 1),
        data.slice(4, 6), data.slice(10, 1)];
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![LexOrdering::new([order.clone()]).unwrap()])?);
    for (preceding, following) in [(6, 0), (1, 2), (0, 3), (2, 20), (0, 0)] {
        let frame = Arc::new(WindowFrame::new_bounds(WindowFrameUnits::Rows,
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(preceding))),
            if following == 0 { WindowFrameBound::CurrentRow }
            else { WindowFrameBound::Following(ScalarValue::UInt64(Some(following))) }));
        let mut expected = Vec::<RecordBatch>::new();
        // A TRUE filter forces the original slice_values and frame-context
        // path. Compare each emitted batch, including the final EOF flush.
        for filter in [Some(lit(true)), None] {
            let mut exprs = Vec::new();
            for (name, func, arg) in [
                ("sum_i", sum_udaf(), "n"), ("count", count_udaf(), "n"),
                ("sum_d", sum_udaf(), "d"), ("sum_f", sum_udaf(), "f"),
            ] {
                exprs.push(create_window_expr(&WindowFunctionDefinition::AggregateUDF(func),
                    name.into(), &[col(arg, &schema)?], &[], std::slice::from_ref(&order),
                    frame.clone(), schema.clone(), false, false, filter.clone())?);
            }
            let plan = BoundedWindowAggExec::try_new(
                exprs, input.clone(), InputOrderMode::Sorted, false,
            )?;
            let result: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?
                .try_collect().await?;
            if filter.is_some() {
                expected = result;
                continue;
            }
            assert_eq!(result.len(), expected.len());
            assert_eq!(result.iter().map(RecordBatch::num_rows).sum::<usize>(), data.num_rows());
            for (actual, reference) in result.iter().zip(&expected) {
                assert_eq!(actual, reference);
                let bits = |a: &ArrayRef| a.as_any().downcast_ref::<Float64Array>().unwrap()
                    .iter().map(|v| v.map(f64::to_bits)).collect::<Vec<_>>();
                assert_eq!(bits(actual.column(7)), bits(reference.column(7)));
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn ranks_match_single_row_execution_across_peers_and_partitions() -> Result<()> {
    use crate::windows::{WindowAggExec, closed};
    use arrow::array::{ArrayRef, BinaryArray, Decimal128Array, Float64Array, UInt64Array};
    use arrow::compute::SortOptions;
    use datafusion_functions_window::rank::{dense_rank_udwf, percent_rank_udwf, rank_udwf};
    use datafusion_functions_window::row_number::row_number_udwf;

    let groups = Arc::new(Int64Array::from(vec![
        None, None, Some(1), Some(2), Some(2), Some(2), Some(2),
        Some(3), Some(3), Some(4), Some(4), Some(4), Some(5),
    ]));
    let values: [Option<i128>; 13] = [None, None, None, None, Some(1), Some(1), Some(3),
        Some(3), Some(3), Some(1), Some(1), Some(2), Some(2)];
    let decimal: ArrayRef = Arc::new(Decimal128Array::from(values.to_vec())
        .with_precision_and_scale(15, 2)?);
    let weights: ArrayRef = Arc::new(BinaryArray::from_iter(values.iter()
        .map(|v| v.map(|x| x.to_be_bytes()))));
    let floats: ArrayRef = Arc::new(Float64Array::from(vec![
        None, None, None, Some(-0.0), Some(0.0), Some(f64::NAN), Some(f64::NAN),
        Some(1.0), Some(1.0), Some(0.0), Some(0.0), Some(1.0), Some(2.0),
    ]));
    for (keys, eligible) in [(decimal, true), (weights, true), (floats, false)] {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("o", keys.data_type().clone(), true),
        ]));
        let data = RecordBatch::try_new(schema.clone(), vec![groups.clone(), keys])?;
        let k = col("k", &schema)?;
        let options = SortOptions { descending: false, nulls_first: true };
        let o = PhysicalSortExpr::new(col("o", &schema)?, options);
        let order = LexOrdering::new([PhysicalSortExpr::new(k.clone(), options), o.clone()]).unwrap();
        let mut exprs = vec![];
        for (name, function) in [
            ("r", rank_udwf()), ("dense", dense_rank_udwf()), ("rn", row_number_udwf()),
            ("percent", percent_rank_udwf()),
        ] {
            let expr = create_window_expr(&WindowFunctionDefinition::WindowUDF(function),
                name.into(), &[], std::slice::from_ref(&k), std::slice::from_ref(&o),
                Arc::new(WindowFrame::new(Some(false))), schema.clone(), false, false, None)?;
            assert_eq!(closed::eligible(expr.as_ref(), &schema), eligible && name != "percent");
            exprs.push(expr);
        }
        let mut reference = None;
        for sizes in [vec![1; 13], vec![13], vec![5, 7, 1], vec![3, 3, 2, 5]] {
            let mut start = 0;
            let batches = sizes.iter().map(|&len| {
                let batch = data.slice(start, len);
                start += len;
                batch
            }).collect::<Vec<_>>();
            let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
                .try_with_sort_information(vec![order.clone()])?);
            let plan = BoundedWindowAggExec::try_new(exprs[..3].to_vec(), input.clone(),
                InputOrderMode::Sorted, false)?;
            let context = Arc::new(TaskContext::default());
            let rows: Vec<_> = plan.execute(0, context.clone())?.try_collect().await?;
            let actual = concat_batches(&plan.schema(), &rows)?;
            let expected = reference.get_or_insert_with(|| actual.clone());
            assert_eq!(&actual.columns()[2..], &expected.columns()[2..]);
            if eligible && sizes.len() == 1 {
                let materialized = WindowAggExec::try_new(exprs.clone(), input, false)?;
                let rows: Vec<_> = materialized.execute(0, context)?.try_collect().await?;
                let all = concat_batches(&materialized.schema(), &rows)?;
                assert_eq!(&all.columns()[2..5], &expected.columns()[2..]);
                let rank = expected.column(2).as_any().downcast_ref::<UInt64Array>().unwrap();
                let percent = all.column(5).as_any().downcast_ref::<Float64Array>().unwrap();
                for group in [0..2, 2..3, 3..7, 7..9, 9..12, 12..13] {
                    let denominator = group.len().saturating_sub(1).max(1) as f64;
                    for row in group {
                        assert_eq!(percent.value(row).to_bits(),
                            (((rank.value(row) - 1) as f64) / denominator).to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn row_number_continues_after_pruning_without_partition_by() -> Result<()> {
    use arrow::array::UInt64Array;
    use datafusion_functions_window::row_number::row_number_udwf;

    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![1, 1, 1, 1, 2, 2, 3, 4, 5])),
    ])?;
    let order = PhysicalSortExpr::new_default(col("v", &schema)?);
    let expr = create_window_expr(&WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        "rn".into(), &[], &[], std::slice::from_ref(&order),
        Arc::new(WindowFrame::new(Some(false))), schema.clone(), false, false, None)?;
    let batches = vec![data.slice(0, 3), data.slice(3, 1), data.slice(4, 5)];
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema, None)?
        .try_with_sort_information(vec![LexOrdering::new([order]).unwrap()])?);
    let plan = BoundedWindowAggExec::try_new(vec![expr], input, InputOrderMode::Sorted, false)?;
    let rows: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?.try_collect().await?;
    let actual = concat_batches(&plan.schema(), &rows)?;
    assert_eq!(actual.column(1).as_any().downcast_ref::<UInt64Array>().unwrap(),
        &UInt64Array::from_iter_values(1..=9));
    Ok(())
}

#[tokio::test]
async fn open_range_prefix_waits_for_split_peers_and_restarts_count() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int64, false),
        Field::new("o", DataType::Int64, false),
        Field::new("v", DataType::Int64, true),
    ]));
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3])),
        Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4, 5, 5, 6, 1, 2, 1])),
        Arc::new(Int64Array::from(vec![Some(9), Some(1), None, Some(1), Some(1),
            None, Some(1), None, None, None, Some(1)])),
    ])?;
    let group = col("g", &schema)?;
    let order = PhysicalSortExpr::new_default(col("o", &schema)?);
    let batches = vec![data.slice(1, 3), data.slice(4, 2), data.slice(6, 3), data.slice(9, 2)];
    let ordering = LexOrdering::new([
        PhysicalSortExpr::new_default(group.clone()), order.clone(),
    ]).unwrap();
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![ordering])?);
    let frame = WindowFrame::new_bounds(WindowFrameUnits::Range,
        WindowFrameBound::Preceding(ScalarValue::UInt64(None)), WindowFrameBound::CurrentRow);
    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
        "n".into(), &[col("v", &schema)?], &[group], &[order], Arc::new(frame),
        schema, false, false, None)?;
    let plan = BoundedWindowAggExec::try_new(vec![expr], input, InputOrderMode::Sorted, false)?;
    let batches: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?
        .try_collect().await?;
    let result = concat_batches(&plan.schema(), &batches)?;
    assert_eq!(result.column(3).as_any().downcast_ref::<Int64Array>().unwrap(),
        &Int64Array::from(vec![1, 1, 2, 3, 4, 4, 4, 0, 0, 1]));
    Ok(())
}

#[tokio::test]
async fn streamed_rank_reuses_keys_without_losing_secondary_peers() -> Result<()> {
    use arrow::array::{BinaryArray, UInt64Array};
    use datafusion_functions_window::rank::{dense_rank_udwf, rank_udwf};
    let schema = Arc::new(Schema::new(vec![
        Field::new("w", DataType::Binary, true),
        Field::new("o", DataType::Int64, false),
    ]));
    let a = Some(&b"abc"[..]);
    let b = Some(&b"abd"[..]);
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(BinaryArray::from(vec![None, None, a, a, a, b, b])),
        Arc::new(Int64Array::from(vec![0, 0, 1, 1, 2, 2, 2])),
    ])?;
    let order = [PhysicalSortExpr::new_default(col("w", &schema)?),
        PhysicalSortExpr::new_default(col("o", &schema)?)];
    let input = Arc::new(TestMemoryExec::try_new(
        &[vec![data.slice(0, 1), data.slice(1, 2), data.slice(3, 3), data.slice(6, 1)]],
        schema.clone(), None,
    )?.try_with_sort_information(vec![LexOrdering::new(order.clone()).unwrap()])?);
    let mut expressions = Vec::new();
    for (name, function) in [("r", rank_udwf()), ("d", dense_rank_udwf())] {
        expressions.push(create_window_expr(&WindowFunctionDefinition::WindowUDF(function),
            name.into(), &[], &[], &order, Arc::new(WindowFrame::new(Some(false))),
            schema.clone(), false, false, None)?);
    }
    let plan = BoundedWindowAggExec::try_new(expressions, input, InputOrderMode::Sorted, false)?;
    let batches: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?
        .try_collect().await?;
    let result = concat_batches(&plan.schema(), &batches)?;
    assert_eq!(result.column(2).as_any().downcast_ref::<UInt64Array>().unwrap(),
        &UInt64Array::from(vec![1, 1, 3, 3, 5, 6, 6]));
    assert_eq!(result.column(3).as_any().downcast_ref::<UInt64Array>().unwrap(),
        &UInt64Array::from(vec![1, 1, 2, 2, 3, 4, 4]));
    Ok(())
}

#[tokio::test]
async fn ntile_assigns_remainders_to_leading_buckets_in_each_partition() -> Result<()> {
    use crate::windows::WindowAggExec;
    use arrow::array::UInt64Array;
    use datafusion_functions_window::ntile::ntile_udwf;
    use datafusion_physical_expr::expressions::lit;

    let schema = Arc::new(Schema::new(vec![Field::new("g", DataType::Int64, false)]));
    let input = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(
        vec![1, 1, 1, 1, 1, 1, 2, 2, 2, 3],
    ))])?;
    let g = col("g", &schema)?;
    let source = Arc::new(TestMemoryExec::try_new(
        &[vec![input.slice(0, 4), input.slice(4, 6)]], schema.clone(), None,
    )?.try_with_sort_information(vec![LexOrdering::new([
        PhysicalSortExpr::new_default(g.clone()),
    ]).unwrap()])?);
    for (n, expected) in [
        (4, vec![1, 1, 2, 2, 3, 4, 1, 2, 3, 1]),
        (3, vec![1, 1, 2, 2, 3, 3, 1, 2, 3, 1]),
        (u64::MAX, vec![1, 2, 3, 4, 5, 6, 1, 2, 3, 1]),
    ] {
        let expr = create_window_expr(&WindowFunctionDefinition::WindowUDF(ntile_udwf()),
            "bucket".into(), &[lit(n)], std::slice::from_ref(&g), &[],
            Arc::new(WindowFrame::new(None)), schema.clone(), false, false, None)?;
        let plan = WindowAggExec::try_new(vec![expr], source.clone(), false)?;
        let rows: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?.try_collect().await?;
        let result = concat_batches(&plan.schema(), &rows)?;
        assert_eq!(result.column(1).as_any().downcast_ref::<UInt64Array>().unwrap(),
            &UInt64Array::from(expected));
    }
    Ok(())
}

#[test]
fn sliding_range_matches_filtered_scalar_boundaries() -> Result<()> {
    use arrow::array::{Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array,
        Float32Array, Float64Array, TimestampMillisecondArray, UInt64Array};

    for descending in [false, true] {
        let mut keys = vec![Some(1_i64), Some(1), Some(2), Some(3), Some(6), Some(20)];
        if descending { keys.reverse(); }
        keys.splice(..0, [None, None]);
        let mut float = vec![Some(-0.0_f64), Some(0.0), Some(0.), Some(1.),
            Some(2.), Some(f64::from_bits(0x7ff800000000002a))];
        if descending { float.reverse(); }
        float.splice(..0, [None, None]);
        let cases: Vec<(ArrayRef, ScalarValue)> = vec![
            (Arc::new(Int64Array::from(keys.clone())), ScalarValue::Int64(Some(1))),
            (Arc::new(UInt64Array::from_iter(keys.iter().map(|v| v.map(|i| i as u64)))),
                ScalarValue::UInt64(Some(2))),
            (Arc::new(Float32Array::from_iter(float.iter().map(|v| v.map(|i| i as f32)))),
                ScalarValue::Float32(Some(1.))),
            (Arc::new(Float64Array::from(float)), ScalarValue::Float64(Some(1.))),
            (Arc::new(Decimal128Array::from_iter(keys.iter().map(|v| v.map(|i| i128::from(i) * 100)))
                .with_precision_and_scale(12, 2)?), ScalarValue::Decimal128(Some(100), 12, 2)),
            (Arc::new(Date32Array::from_iter(keys.iter().map(|v| v.map(|i| i as i32)))),
                ScalarValue::new_interval_dt(1, 0)),
            (Arc::new(TimestampMillisecondArray::from_iter(keys.iter().map(|v| v.map(|i| i * 86400000)))),
                ScalarValue::new_interval_dt(1, 0)),
        ];
        for (key, step) in cases {
            let data = RecordBatch::try_from_iter(vec![
                ("k", key.clone()),
                ("v", Arc::new(Int64Array::from(vec![None, None, Some(2), Some(3),
                    None, Some(4), Some(5), Some(6)])) as ArrayRef),
                ("keep", Arc::new(BooleanArray::from(vec![true; 8])) as ArrayRef),
            ])?;
            let schema = data.schema();
            let order = PhysicalSortExpr::new(col("k", &schema)?,
                arrow::compute::SortOptions { descending, nulls_first: true });
            for end in [WindowFrameBound::CurrentRow, WindowFrameBound::Following(step.clone())] {
                let frame = Arc::new(WindowFrame::new_bounds(WindowFrameUnits::Range,
                    WindowFrameBound::Preceding(step.clone()), end));
                let evaluate = |filter| {
                    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
                        "n".into(), &[col("v", &schema)?], &[], std::slice::from_ref(&order),
                        frame.clone(), schema.clone(), false, false, filter)?;
                    expr.evaluate(&data)
                };
                let expected = evaluate(Some(col("keep", &schema)?))?;
                let actual = evaluate(None)?;
                assert_eq!(actual.to_data(), expected.to_data(), "{:?} {descending}", key.data_type());
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn sliding_range_waits_for_peers_across_batches_and_resets_on_partition_change() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![0, 0, 0, 0, 0, 1, 1, 1])),
        Arc::new(Int64Array::from(vec![1, 1, 3, 3, 9, 1, 1, 9])),
        Arc::new(Int64Array::from(vec![Some(1), None, Some(2), Some(3), None, None, None, Some(5)])),
    ])?;
    let p = col("p", &schema)?;
    let k = PhysicalSortExpr::new_default(col("k", &schema)?);
    let ordering = LexOrdering::new([PhysicalSortExpr::new_default(p.clone()), k.clone()]).unwrap();
    let batches = vec![batch.slice(0, 1), batch.slice(1, 2), batch.slice(3, 3), batch.slice(6, 2)];
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![ordering])?);
    let frame = WindowFrame::new_bounds(WindowFrameUnits::Range,
        WindowFrameBound::Preceding(ScalarValue::Int64(Some(2))), WindowFrameBound::CurrentRow);
    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
        "n".into(), &[col("v", &schema)?], &[p], &[k], Arc::new(frame), schema, false, false, None)?;
    let plan = BoundedWindowAggExec::try_new(vec![expr], input, InputOrderMode::Sorted, false)?;
    let result: Vec<_> = plan.execute(0, Arc::new(TaskContext::default()))?.try_collect().await?;
    let output = concat_batches(&plan.schema(), &result)?;
    assert_eq!(output.column(3).as_any().downcast_ref::<Int64Array>().unwrap(),
        &Int64Array::from(vec![1, 1, 3, 3, 0, 0, 0, 1]));
    Ok(())
}

#[test]
fn sliding_ranges_cross_blocks_without_changing_reduction_order() -> Result<()> {
    use arrow::array::{ArrayRef, Float64Array};
    use datafusion_functions_aggregate::{average::avg_udaf, min_max::{min_udaf, max_udaf}, sum::sum_udaf};
    use datafusion_physical_expr::expressions::lit;
    use datafusion_physical_expr::window::SlidingAggregateWindowExpr;

    let key = Int64Array::from_iter_values((0..1651).map(|i| (i / 7) * 3));
    let values = Float64Array::from_iter((0..1651).map(|i| {
        [Some(1e16), Some(-0.0), Some(-1e16), Some(0.1), None, Some(-0.3)][i % 6]
    }));
    let batch = RecordBatch::try_from_iter([
        ("k", Arc::new(key) as ArrayRef), ("v", Arc::new(values) as ArrayRef),
    ])?.slice(1, 1650);
    let schema = batch.schema();
    let order = PhysicalSortExpr::new_default(col("k", &schema)?);
    for end in [WindowFrameBound::CurrentRow, WindowFrameBound::Following(ScalarValue::Int64(Some(6)))] {
        let frame = Arc::new(WindowFrame::new_bounds(WindowFrameUnits::Range,
            WindowFrameBound::Preceding(ScalarValue::Int64(Some(9))), end));
        for fun in [sum_udaf(), avg_udaf(), min_udaf(), max_udaf()] {
            let evaluate = |bulk: bool| -> Result<ArrayRef> {
                let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(fun.clone()),
                    "w".into(), &[col("v", &schema)?], &[], std::slice::from_ref(&order),
                    frame.clone(), schema.clone(), false, false, (!bulk).then(|| lit(true)))?;
                let sliding = expr.as_any().downcast_ref::<SlidingAggregateWindowExpr>().unwrap();
                assert_eq!(sliding.direct_sliding_input(), bulk);
                expr.evaluate(&batch)
            };
            let bits = |a: ArrayRef| a.as_any().downcast_ref::<Float64Array>().unwrap()
                .iter().map(|v| v.map(f64::to_bits)).collect::<Vec<_>>();
            assert_eq!(bits(evaluate(true)?), bits(evaluate(false)?), "{}", fun.name());
        }
    }
    Ok(())
}

#[test]
fn sliding_range_replays_checked_offset_error_after_ready_rows() -> Result<()> {
    use datafusion_physical_expr::expressions::lit;
    let data = RecordBatch::try_from_iter([("k", Arc::new(Int64Array::from(vec![
        1, 2, i64::MAX,
    ])) as arrow::array::ArrayRef)])?;
    let schema = data.schema();
    let key = col("k", &schema)?;
    let order = PhysicalSortExpr::new_default(key.clone());
    let frame = Arc::new(WindowFrame::new_bounds(WindowFrameUnits::Range,
        WindowFrameBound::CurrentRow, WindowFrameBound::Following(ScalarValue::Int64(Some(1)))));
    let error = |filter| -> Result<String> {
        let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
            "n".into(), std::slice::from_ref(&key), &[], std::slice::from_ref(&order),
            frame.clone(), schema.clone(), false, false, filter)?;
        Ok(expr.evaluate(&data).unwrap_err().to_string())
    };
    assert_eq!(error(None)?, error(Some(lit(true)))?);
    Ok(())
}

#[test]
fn sliding_all_null_after_retraction_resets_sum_and_average() -> Result<()> {
    use arrow::array::{ArrayRef, Decimal128Array, Decimal256Array, Float64Array};
    use arrow::datatypes::i256;
    use datafusion_functions_aggregate::{average::avg_udaf, sum::sum_udaf};
    use datafusion_physical_expr::expressions::lit;

    for base in [[Some(2_i64), None, None, Some(5)], [None, None, Some(5), None]] {
        let columns: [ArrayRef; 3] = [
            Arc::new(Float64Array::from_iter(base.map(|v| v.map(|x| x as f64)))),
            Arc::new(Decimal128Array::from_iter(base.map(|v| v.map(i128::from)))
                .with_precision_and_scale(12, 0)?),
            Arc::new(Decimal256Array::from_iter(base.map(|v| v.map(|x| i256::from_i128(i128::from(x)))))
                .with_precision_and_scale(45, 0)?),
        ];
        let offset = WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1)));
        let end = if base[0].is_some() { WindowFrameBound::CurrentRow } else { offset.clone() };
        let frame = Arc::new(WindowFrame::new_bounds(WindowFrameUnits::Rows, offset, end));
        for column in columns {
            let batch = RecordBatch::try_from_iter([("v", column)])?;
            let schema = batch.schema();
            for fun in [sum_udaf(), avg_udaf()] {
                let eval = |filter| -> Result<ArrayRef> {
                    create_window_expr(&WindowFunctionDefinition::AggregateUDF(fun.clone()),
                        "w".into(), &[col("v", &schema)?], &[], &[], frame.clone(), schema.clone(),
                        false, false, filter)?.evaluate(&batch)
                };
                let actual = eval(None)?;
                let reference = eval(Some(lit(true)))?;
                assert_eq!(actual.to_data(), reference.to_data());
                assert_eq!(actual.is_valid(0), base[0].is_some());
                assert_eq!(actual.is_valid(1), base[0].is_some());
                assert!(actual.is_null(2));
                let five = ScalarValue::Int64(Some(5)).cast_to(actual.data_type())?;
                assert_eq!(ScalarValue::try_from_array(&actual, 3)?, five);
            }
        }
    }
    Ok(())
}

#[test]
fn sliding_stddev_does_not_keep_nan_after_its_last_value_leaves() -> Result<()> {
    use arrow::array::{ArrayRef, Float64Array};
    use datafusion_functions_aggregate::stddev::stddev_pop_udaf;
    let values: ArrayRef = Arc::new(Float64Array::from(vec![Some(3.), None, None, Some(2.), Some(6.)]));
    let batch = RecordBatch::try_from_iter([("v", values)])?;
    let schema = batch.schema();
    let frame = WindowFrame::new_bounds(WindowFrameUnits::Rows,
        WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))), WindowFrameBound::CurrentRow);
    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(stddev_pop_udaf()),
        "s".into(), &[col("v", &schema)?], &[], &[], Arc::new(frame), schema, false, false, None)?;
    let out = expr.evaluate(&batch)?;
    assert_eq!(out.as_any().downcast_ref::<Float64Array>().unwrap(),
        &Float64Array::from(vec![Some(0.), Some(0.), None, Some(0.), Some(2.)]));
    Ok(())
}

#[tokio::test]
async fn sliding_pending_input_and_growth_share_the_window_limit() -> Result<()> {
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use futures::StreamExt;
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let batches = (0..4).map(|i| RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from_iter_values(i * 1024..(i + 1) * 1024)),
    ])).collect::<std::result::Result<Vec<_>, _>>()?;
    let bytes = batches[0].get_array_memory_size();
    let order = PhysicalSortExpr::new_default(col("k", &schema)?);
    let input = Arc::new(TestMemoryExec::try_new(&[batches], schema.clone(), None)?
        .try_with_sort_information(vec![LexOrdering::new([order.clone()]).unwrap()])?);
    let frame = WindowFrame::new_bounds(WindowFrameUnits::Range, WindowFrameBound::CurrentRow,
        WindowFrameBound::Following(ScalarValue::Int64(Some(100_000))));
    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
        "n".into(), &[col("k", &schema)?], &[], &[order], Arc::new(frame), schema, false, false, None)?;
    let plan = BoundedWindowAggExec::try_new(vec![expr], input, InputOrderMode::Sorted, false)?;
    // Two pending batches plus the new 2048-row partition must coexist.
    for (limit, cancel) in [(bytes * 3, false), (bytes * 16, true), (bytes * 16, false)] {
        let pool = Arc::new(GreedyMemoryPool::new(limit));
        let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool.clone()).build_arc()?;
        let mut stream = plan.execute(0, Arc::new(TaskContext::default().with_runtime(runtime)))?;
        assert!(futures::poll!(stream.next()).is_pending());
        assert_eq!(pool.reserved(), bytes);
        if cancel {
            drop(stream);
        } else if limit == bytes * 3 {
            let err = stream.next().await.unwrap().unwrap_err();
            assert!(matches!(err, datafusion_common::DataFusionError::ResourcesExhausted(_)), "{err}");
        } else {
            let batch = stream.next().await.unwrap()?;
            assert_eq!(batch.num_rows(), 4096);
            assert!(stream.next().await.is_none());
        }
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn one_rolling_submission_checks_cancellation_inside_large_batches() -> Result<()> {
    use datafusion_expr::RollingFrames;
    use datafusion_physical_expr::window::SlidingAggregateWindowExpr;
    let values = Arc::new(Int64Array::from_iter_values(0..8192)) as arrow::array::ArrayRef;
    let batch = RecordBatch::try_from_iter([("k", values.clone())])?;
    let schema = batch.schema();
    let key = col("k", &schema)?;
    let frame = WindowFrame::new_bounds(WindowFrameUnits::Rows,
        WindowFrameBound::Preceding(ScalarValue::UInt64(Some(3))), WindowFrameBound::CurrentRow);
    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
        "n".into(), &[key], &[], &[], Arc::new(frame), schema, false, false, None)?;
    let sliding = expr.as_any().downcast_ref::<SlidingAggregateWindowExpr>().unwrap();
    let mut acc = sliding.get_aggregate_expr().create_sliding_or_plain_accumulator()?;
    let checks = std::cell::Cell::new(0);
    let check = || {
        checks.set(checks.get() + 1);
        if checks.get() == 4 {
            return datafusion_common::exec_err!("cancel rolling batch");
        }
        Ok(())
    };
    let frames = RollingFrames::fixed(0..8192, 8192, -3, 0).unwrap();
    assert!(acc.try_rolling_frames(&values, 0..8192, Some(frames), 0..5)?.is_none());
    let err = acc.try_rolling_frames(&values, 0..8192, Some(frames.with_checkpoint(&check)), 0..0).unwrap_err();
    assert!(err.to_string().contains("cancel rolling batch"));
    assert_eq!(checks.get(), 4);
    Ok(())
}

#[tokio::test]
async fn dequeue_transfers_open_tail_without_reacquiring_memory() -> Result<()> {
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool, MemoryReservation};
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Pool(GreedyMemoryPool, AtomicUsize);
    impl MemoryPool for Pool {
        fn grow(&self, _: &MemoryReservation, _: usize) { panic!("unchecked growth") }
        fn shrink(&self, r: &MemoryReservation, bytes: usize) { self.0.shrink(r, bytes); }
        fn try_grow(&self, r: &MemoryReservation, bytes: usize) -> Result<()> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.try_grow(r, bytes)
        }
        fn reserved(&self) -> usize { self.0.reserved() }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
    ]));
    let batches = [0_i64, 1].map(|p| RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![p; 1000])),
        Arc::new(Int64Array::from_iter_values(0..1000)),
    ]).unwrap());
    let bytes = batches[0].get_array_memory_size();
    let p = col("p", &schema)?;
    let k = PhysicalSortExpr::new_default(col("k", &schema)?);
    let order = LexOrdering::new([PhysicalSortExpr::new_default(p.clone()), k.clone()]).unwrap();
    let input = Arc::new(TestMemoryExec::try_new(&[Vec::from(batches)], schema.clone(), None)?
        .try_with_sort_information(vec![order])?);
    let frame = WindowFrame::new_bounds(WindowFrameUnits::Rows,
        WindowFrameBound::Preceding(ScalarValue::UInt64(Some(600))), WindowFrameBound::CurrentRow);
    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
        "n".into(), &[col("k", &schema)?], &[p], &[k], Arc::new(frame), schema, false, false, None)?;
    let plan = BoundedWindowAggExec::try_new(vec![expr], input, InputOrderMode::Sorted, false)?;
    let pool = Arc::new(Pool(GreedyMemoryPool::new(2 * bytes), AtomicUsize::new(0)));
    let runtime = RuntimeEnvBuilder::new().with_memory_pool(pool.clone()).build_arc()?;
    let mut stream = plan.execute(0, Arc::new(TaskContext::default().with_runtime(runtime)))?;
    for calls in 1..=2 {
        let out = stream.try_next().await?.unwrap();
        assert_eq!(out.num_rows(), 1000);
        let counts = out.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!((counts.value(0), counts.value(999)), (1, 601));
        assert_eq!(pool.reserved(), bytes);
        assert_eq!(pool.1.load(Ordering::Relaxed), calls);
    }
    assert!(stream.try_next().await?.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn following_releases_ready_storage_larger_than_the_arriving_batch() -> Result<()> {
    use datafusion_expr::window_state::{PartitionBatchState, WindowFrameContext};
    use datafusion_physical_expr::window::{PartitionBatches, PartitionWindowAggStates};
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let key = col("k", &schema)?;
    let frame = WindowFrame::new_bounds(WindowFrameUnits::Range, WindowFrameBound::CurrentRow,
        WindowFrameBound::Following(ScalarValue::Int64(Some(3000))));
    let expr = create_window_expr(&WindowFunctionDefinition::AggregateUDF(count_udaf()),
        "n".into(), std::slice::from_ref(&key), &[], &[PhysicalSortExpr::new_default(key.clone())],
        Arc::new(frame), schema.clone(), false, false, None)?;
    let mut states = PartitionWindowAggStates::default();
    let mut batches = PartitionBatches::default();
    batches.insert(vec![], PartitionBatchState::new(schema.clone()));
    for rows in [0..1024, 1024..2048, 100_000..100_001] {
        let batch = RecordBatch::try_new(schema.clone(), vec![
            Arc::new(Int64Array::from_iter_values(rows)),
        ])?;
        batches.first_mut().unwrap().1.extend(&batch)?;
        expr.evaluate_stateful(&batches, &mut states)?;
        let state = &states.first().unwrap().1.state;
        let Some(WindowFrameContext::Range { state: range, .. }) = &state.window_frame_ctx else {
            panic!("missing RANGE context")
        };
        assert!(range.ready.capacity() <= batch.num_rows());
        assert_eq!(state.last_calculated_index, if batch.num_rows() == 1 { 2048 } else { 0 });
    }
    Ok(())
}

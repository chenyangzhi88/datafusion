use std::sync::Arc;

use crate::test::TestMemoryExec;
use crate::windows::{WindowAggExec, create_window_expr};
use crate::ExecutionPlan;
use arrow::array::{Float64Array, Int64Array, RecordBatch};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::Result;
use datafusion_execution::{TaskContext, config::SessionConfig};
use datafusion_expr::{WindowFrame, WindowFunctionDefinition};
use datafusion_functions_aggregate::count::count_udaf;
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr, expressions::col};
use futures::TryStreamExt;

#[tokio::test]
async fn partition_counts_match_scalar_partitions_across_slices() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Float64, true),
    ]));
    let k = col("k", &schema)?;
    let data = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from(vec![-1, 0, 1, 2, 3, 3, 4, 4, 4, 4, 5])),
        Arc::new(Float64Array::from(vec![
            None, Some(-0.), None, Some(f64::NAN), None, None,
            Some(1.), None, Some(2.), Some(3.), Some(4.),
        ])),
    ])?.slice(1, 10);
    let expr = create_window_expr(
        &WindowFunctionDefinition::AggregateUDF(count_udaf()), "n".into(),
        &[col("v", &schema)?], std::slice::from_ref(&k), &[],
        Arc::new(WindowFrame::new(None)), schema.clone(), false, false, None,
    )?;
    let expected = Int64Array::from(vec![1, 0, 1, 0, 0, 3, 3, 3, 3, 1]);
    for parts in [vec![], vec![10], vec![4, 0, 3, 3], vec![1; 10]] {
        let mut start = 0;
        let batches = parts.into_iter().map(|len| {
            let slice = data.slice(start, len);
            start += len;
            slice
        }).collect::<Vec<_>>();
        let order = LexOrdering::new([PhysicalSortExpr::new_default(k.clone())]).unwrap();
        let input = TestMemoryExec::try_new(&[batches], schema.clone(), None)?
            .try_with_sort_information(vec![order])?;
        let exec = WindowAggExec::try_new(vec![expr.clone()], Arc::new(input), false)?;
        let context = TaskContext::default().with_session_config(
            SessionConfig::default().with_batch_size(3),
        );
        let batches: Vec<_> = exec.execute(0, Arc::new(context))?.try_collect().await?;
        if start == 0 {
            assert!(batches.is_empty());
            continue;
        }
        let out = concat_batches(&exec.schema(), &batches)?;
        assert_eq!(out.column(2).as_any().downcast_ref::<Int64Array>(), Some(&expected));
        assert_eq!(out.column(0), data.column(0));
    }
    Ok(())
}

use super::super::streaming_merge::StreamingMergeBuilder;
use crate::expressions::{Column, PhysicalSortExpr};
use crate::metrics::{BaselineMetrics, ExecutionPlanMetricsSet};
use crate::stream::RecordBatchStreamAdapter;
use crate::SendableRecordBatchStream;
use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::Result;
use datafusion_execution::memory_pool::MemoryConsumer;
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_physical_expr_common::sort_expr::LexOrdering;
use futures::TryStreamExt;
use std::sync::Arc;

#[tokio::test]
async fn offset_advances_each_cursor_across_batch_boundaries() -> Result<()> {
    let runtime = RuntimeEnvBuilder::new().build_arc()?;
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false), Field::new("t", DataType::Int64, false)]));
    let key = PhysicalSortExpr::new_default(Arc::new(Column::new("v", 0)));
    let tie = PhysicalSortExpr::new_default(Arc::new(Column::new("t", 1)));
    for order in [vec![key.clone()], vec![key, tie]] {
        let order = LexOrdering::new(order).unwrap();
        for skip in [0, 1, 4, 7, 10, 12, 13] {
            let mut streams = Vec::<SendableRecordBatchStream>::new();
            for start in 0..2_i64 {
                let batches = (0..3).map(|i| {
                    let v = start + 4 * i;
                    RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![v, v + 2])), Arc::new(Int64Array::from(vec![0, 0]))])
                }).collect::<std::result::Result<Vec<_>, _>>()?;
                streams.push(Box::pin(RecordBatchStreamAdapter::new(schema.clone(),
                    futures::stream::iter(batches.into_iter().map(Ok)))));
            }
            let output: Vec<_> = StreamingMergeBuilder::new()
                .with_schema(schema.clone()).with_streams(streams).with_expressions(&order)
                .with_metrics(BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0))
                .with_batch_size(2).with_fetch(Some(4))
                .with_reservation(MemoryConsumer::new("offset").register(&runtime.memory_pool))
                .build_with_skip(skip)?.try_collect().await?;
            let actual = output.iter().flat_map(|batch| {
                batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().iter().copied()
            }).collect::<Vec<_>>();
            assert_eq!(actual, (0..12_i64).skip(skip).take(4).collect::<Vec<_>>());
        }
    }
    Ok(())
}

#[tokio::test]
async fn strict_runs_match_row_replays_at_ties_and_fetch() -> Result<()> {
    use arrow::compute::concat_batches;

    let runtime = RuntimeEnvBuilder::new().build_arc()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, true),
        Field::new("id", DataType::Int64, false),
    ]));
    let order = LexOrdering::new([
        PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0))),
    ]).unwrap();
    for round_robin in [false, true] {
        for (skip, fetch) in [(0, None), (0, Some(6)), (3, Some(13)), (8, Some(10))] {
            let mut outputs = Vec::new();
            for batch_size in [1, 4, 8] {
                let mut streams = Vec::<SendableRecordBatchStream>::new();
                for (stream, values) in [
                    vec![None, Some(1), Some(1), Some(2), Some(3), Some(4), Some(8), Some(8)],
                    vec![None, Some(8), Some(8), Some(9), Some(10), Some(11), Some(12)],
                    vec![Some(8), Some(8), Some(12), Some(13), Some(14), Some(15)],
                ].into_iter().enumerate() {
                    let start = stream as i64 * 100;
                    let ids = Int64Array::from_iter_values(start..start + values.len() as i64);
                    let batch = RecordBatch::try_new(schema.clone(), vec![
                        Arc::new(Int64Array::from(values)), Arc::new(ids),
                    ])?;
                    let batches = vec![Ok(batch.slice(0, 5)), Ok(batch.slice(5, batch.num_rows() - 5))];
                    streams.push(Box::pin(RecordBatchStreamAdapter::new(
                        schema.clone(), futures::stream::iter(batches),
                    )));
                }
                let batches: Vec<_> = StreamingMergeBuilder::new()
                    .with_schema(schema.clone()).with_streams(streams).with_expressions(&order)
                    .with_round_robin_tie_breaker(round_robin)
                    .with_batch_size(batch_size).with_fetch(fetch)
                    .with_metrics(BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0))
                    .with_reservation(MemoryConsumer::new("runs").register(&runtime.memory_pool))
                    .build_with_skip(skip)?.try_collect().await?;
                outputs.push(concat_batches(&schema, &batches)?);
            }
            assert_eq!(outputs[0], outputs[1]);
            assert_eq!(outputs[0], outputs[2]);
        }
    }
    Ok(())
}

// Merge the same streams a second time with a single Binary key containing
// Arrow's original row bytes. The byte-array cursor has no normalized cache.
#[tokio::test]
async fn normalized_heads_match_raw_rows_including_round_robin_and_fetch() -> Result<()> {
    use arrow::array::{ArrayRef, BinaryBuilder, Decimal128Array, UInt32Array};
    use arrow::compute::{SortOptions, concat_batches, take_record_batch};
    use arrow::row::{RowConverter, SortField};
    let runtime = RuntimeEnvBuilder::new().build_arc()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("decimal", DataType::Decimal128(15, 2), true),
        Field::new("number", DataType::Int64, true),
        Field::new("text", DataType::Binary, true),
        Field::new("raw", DataType::Binary, false),
        Field::new("id", DataType::Int64, false),
    ]));
    let mut seed = 217_u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 32
    };
    for variable in [false, true] {
        for descending in [true, false] {
            let width = if variable { 3 } else { 2 };
            let options = |i| SortOptions {
                descending: descending != (i == 1),
                nulls_first: descending == (i == 0),
            };
            let order = LexOrdering::new((0..width).map(|i| PhysicalSortExpr::new(
                Arc::new(Column::new(schema.field(i).name(), i)), options(i),
            ))).unwrap();
            let raw = LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("raw", 3)))]).unwrap();
            let converter = RowConverter::new((0..width).map(|i|
                SortField::new_with_options(schema.field(i).data_type().clone(), options(i))
            ).collect())?;
            let mut inputs = vec![];
            for (stream, size) in [1, 91, 18, 75, 2, 49, 53].into_iter().enumerate() {
                let mut text = BinaryBuilder::new();
                let mut decimals = vec![];
                let mut numbers = vec![];
                for _ in 0..size {
                    let k = draw() % 8;
                    decimals.push((k != 0).then_some((k % 3) as i128 - 1));
                    numbers.push((k != 1).then_some((draw() % 3) as i64 - 1));
                    let mut value = vec![b'x'; [0, 1, 32, 68][draw() as usize % 4]];
                    value.push((draw() % 3) as u8);
                    if k == 2 { text.append_null() } else { text.append_value(value) }
                }
                let mut columns: Vec<ArrayRef> = vec![
                    Arc::new(Decimal128Array::from(decimals).with_precision_and_scale(15, 2)?),
                    Arc::new(Int64Array::from(numbers)), Arc::new(text.finish()),
                ];
                let rows = converter.convert_columns(&columns[..width])?;
                let mut bytes = BinaryBuilder::new();
                for i in 0..size {
                    bytes.append_value(rows.row(i).as_ref());
                }
                columns.push(Arc::new(bytes.finish()));
                columns.push(Arc::new(Int64Array::from_iter_values(
                    (0..size).map(|i| (stream * 1000 + i) as i64))));
                let mut indices = (0..size as u32).collect::<Vec<_>>();
                indices.sort_by(|&a, &b| rows.row(a as usize).cmp(&rows.row(b as usize)));
                let batch = RecordBatch::try_new(schema.clone(), columns)?;
                inputs.push(take_record_batch(&batch, &UInt32Array::from(indices))?);
            }
            for round_robin in [false, true] {
                for fetch in [None, Some(1), Some(93), Some(280)] {
                    let mut result = vec![];
                    for ordering in [&raw, &order] {
                        let mut streams = Vec::<SendableRecordBatchStream>::new();
                        for batch in &inputs {
                            let slices = (0..batch.num_rows()).step_by(7).map(|i|
                                Ok(batch.slice(i, (batch.num_rows() - i).min(7)))
                            ).collect::<Vec<Result<_>>>();
                            streams.push(Box::pin(RecordBatchStreamAdapter::new(
                                schema.clone(), futures::stream::iter(slices))));
                        }
                        let batches: Vec<_> = StreamingMergeBuilder::new()
                            .with_schema(schema.clone()).with_streams(streams)
                            .with_expressions(ordering).with_round_robin_tie_breaker(round_robin)
                            .with_batch_size(13).with_fetch(fetch)
                            .with_metrics(BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0))
                            .with_reservation(MemoryConsumer::new("heads").register(&runtime.memory_pool))
                            .build()?.try_collect().await?;
                        result.push(concat_batches(&schema, &batches)?);
                    }
                    assert_eq!(result[0], result[1]);
                }
            }
        }
    }
    Ok(())
}

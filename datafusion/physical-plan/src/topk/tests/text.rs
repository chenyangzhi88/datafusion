use crate::topk::*;
use arrow::array::{Int64Array, StringArray};
use arrow::compute::SortOptions;
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_physical_expr::expressions::Column;
use futures::TryStreamExt;

#[tokio::test]
async fn sparse_text_candidates_retain_payload_and_first_tie() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new("id", DataType::Int64, false),
    ]));
    for descending in [false, true] {
        for nulls_first in [false, true] {
            let options = SortOptions { descending, nulls_first };
            let ordering = LexOrdering::new([PhysicalSortExpr::new(Arc::new(Column::new("s", 0)), options)]).unwrap();
            let mut top = TopK::try_new(0, schema.clone(), vec![], ordering, 1, 32,
                Arc::new(RuntimeEnv::default()), &ExecutionPlanMetricsSet::new(),
                Arc::new(RwLock::new(TopKDynamicFilters::new(Arc::new(
                    DynamicFilterPhysicalExpr::new(vec![], lit(true)))))))?;
            for start in [0_i64, 32] {
                let mut values = vec![Some("m"); 32];
                values[9] = if start == 0 { Some("m") } else if descending { Some("z") } else { Some("a") };
                values[19] = values[9];
                values[21] = None;
                top.insert_batch(RecordBatch::try_new(schema.clone(), vec![
                    Arc::new(StringArray::from(values)),
                    Arc::new(Int64Array::from_iter_values(start..start+32)),
                ])?)?;
            }
            let output: Vec<_> = top.emit()?.try_collect().await?;
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0),
                if nulls_first { 21 } else { 41 });
        }
    }
    Ok(())
}

use arrow::array::{BinaryArray, BooleanArray};
use datafusion_common::config::ConfigOptions;
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility};
use datafusion_physical_expr::ScalarFunctionExpr;

#[derive(Debug, PartialEq, Eq, Hash)]
struct CheckedKey(Signature);

impl ScalarUDFImpl for CheckedKey {
    fn as_any(&self) -> &dyn std::any::Any { self }
    fn name(&self) -> &str { "checked_key" }
    fn signature(&self) -> &Signature { &self.0 }
    fn return_type(&self, _: &[DataType]) -> Result<DataType> { Ok(DataType::Binary) }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let input = args.args[0].clone().into_array(args.number_rows)?;
        if input.as_any().downcast_ref::<BinaryArray>().unwrap().iter().flatten()
            .any(|s| std::str::from_utf8(s).is_err())
        {
            return datafusion_common::exec_err!("invalid key encoding");
        }
        Ok(ColumnarValue::Array(input))
    }

    fn topk_candidates(
        &self, input: &ArrayRef, _: &arrow::datatypes::FieldRef,
        bound: Option<&[u8]>, options: SortOptions, _: &ConfigOptions,
    ) -> Result<Option<BooleanArray>> {
        let array = input.as_any().downcast_ref::<BinaryArray>().unwrap();
        if array.iter().flatten().any(|s| !s.is_ascii()) {
            return Ok(None);
        }
        Ok(Some(BooleanArray::from_iter(array.iter().map(|value| Some(match (value, bound) {
            (None, None) => true,
            (None, _) => options.nulls_first,
            (_, None) => !options.nulls_first,
            (Some(a), Some(b)) if options.descending => a >= b,
            (Some(a), Some(b)) => a <= b,
        })))))
    }
}

#[tokio::test]
async fn binary_threshold_preserves_full_sort_ties_and_diagnostics() -> Result<()> {
    use arrow::compute::{SortColumn, lexsort_to_indices};
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Binary, true),
        Field::new("id", DataType::Int64, false),
    ]));
    let batch = |strings: Vec<Option<&[u8]>>, base: i64| {
        let ids = Int64Array::from_iter_values(base..base + strings.len() as i64);
        RecordBatch::try_new(schema.clone(), vec![Arc::new(BinaryArray::from(strings)), Arc::new(ids)])
    };
    let key = Arc::new(ScalarFunctionExpr::new("checked_key",
        Arc::new(ScalarUDF::new_from_impl(CheckedKey(Signature::exact(
            vec![DataType::Binary], Volatility::Immutable)))),
        vec![Arc::new(Column::new("s", 0))], schema.fields()[0].clone(),
        Arc::new(ConfigOptions::default())));
    let equal = Some(b"very long shared prefix m".as_slice());
    for descending in [false, true] {
        for nulls_first in [false, true] {
            let options = SortOptions { descending, nulls_first };
            let ordering = LexOrdering::new([
                PhysicalSortExpr::new(key.clone(), options),
                PhysicalSortExpr::new(Arc::new(Column::new("id", 1)), SortOptions::default()),
            ]).unwrap();
            for initial in [equal, None] {
                let mut top = TopK::try_new(0, schema.clone(), vec![], ordering.clone(), 3, 256,
                    Arc::new(RuntimeEnv::default()), &ExecutionPlanMetricsSet::new(),
                    Arc::new(RwLock::new(TopKDynamicFilters::new(Arc::new(
                        DynamicFilterPhysicalExpr::new(vec![], lit(true)))))))?;
                let first = batch(vec![initial; 3], 200)?;
                let mut values = vec![equal; 128];
                values[9] = Some(b"very long shared prefix a");
                values[30] = Some(b"very long shared prefix z");
                values[72] = None;
                let second = batch(values, 0)?;
                assert!(top.binary_candidates(&first)?.is_none());
                top.insert_batch(first.clone())?;
                // Another partition can observe the bound before filling its own heap.
                let peer = TopK::try_new(1, schema.clone(), vec![], ordering.clone(), 3, 256,
                    Arc::new(RuntimeEnv::default()), &ExecutionPlanMetricsSet::new(),
                    Arc::clone(&top.filter))?;
                let filtered = peer.binary_candidates(&second)?;
                let expected = match initial {
                    Some(_) => 126 + usize::from(nulls_first),
                    None if nulls_first => 1,
                    None => 128,
                };
                assert_eq!(filtered.as_ref().map_or(128, |(b, _)| b.num_rows()), expected);
                drop(filtered);
                let bad = batch(vec![equal, Some(b"z\xff")], 300)?;
                assert!(top.binary_candidates(&bad)?.is_none());
                assert!(top.insert_batch(bad).unwrap_err().to_string().contains("invalid key encoding"));
                let mixed = batch(vec![Some("中".as_bytes()), equal], 400)?;
                assert!(top.binary_candidates(&mixed)?.is_none());
                let full = arrow::compute::concat_batches(&schema, &[first, second.clone(), mixed.clone()])?;
                let indices = lexsort_to_indices(&[
                    SortColumn { values: full.column(0).clone(), options: Some(options) },
                    SortColumn { values: full.column(1).clone(), options: None },
                ], Some(3))?;
                let ids = arrow::compute::take(full.column(1).as_ref(), &indices, None)?;
                top.insert_batch(second)?;
                top.insert_batch(mixed)?;
                let result: Vec<_> = top.emit()?.try_collect().await?;
                let actual = arrow::compute::concat_batches(&schema, &result)?;
                assert_eq!(actual.column(1).as_ref(), ids.as_ref());
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn fixed_prefix_keeps_late_text_winners_including_null_ties() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("time", DataType::Int64, true),
        Field::new("s", DataType::Utf8, false),
    ]));
    for descending in [false, true] {
        for nulls_first in [false, true] {
            let ordering = LexOrdering::new([
                PhysicalSortExpr::new(Arc::new(Column::new("time", 0)),
                    SortOptions { descending, nulls_first }),
                PhysicalSortExpr::new(Arc::new(Column::new("s", 1)),
                    SortOptions { descending: false, nulls_first: false }),
            ]).unwrap();
            let mut top = TopK::try_new(0, schema.clone(), vec![], ordering, 2, 64,
                Arc::new(RuntimeEnv::default()), &ExecutionPlanMetricsSet::new(),
                Arc::new(RwLock::new(TopKDynamicFilters::new(Arc::new(
                    DynamicFilterPhysicalExpr::new(vec![], lit(true)))))))?;
            let best = if nulls_first { None } else { Some(4_i64) };
            let mut times = vec![Some(if descending { 3 } else { 5 }); 64];
            let mut text = vec!["ignored"; 64];
            for (i, value) in [(0, "z"), (1, "y"), (30, "a"), (63, "b")] {
                times[i] = best;
                text[i] = value;
            }
            let keys: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(times)), Arc::new(StringArray::from(text))];
            assert_eq!(top.direct_text_key(&keys, 64), Some(0));
            assert_eq!(top.initial_text_candidates(&keys[0])?.true_count(), 4);
            top.insert_batch(RecordBatch::try_new(schema.clone(), keys)?)?;
            let batches: Vec<_> = top.emit()?.try_collect().await?;
            let values = batches[0].column(1).as_any().downcast_ref::<StringArray>().unwrap();
            assert_eq!((values.value(0), values.value(1)), ("a", "b"));
        }
    }
    Ok(())
}

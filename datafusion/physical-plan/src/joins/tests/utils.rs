use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array, RecordBatch, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_common::{JoinSide, JoinType, Result};

use crate::joins::utils::{ColumnIndex, build_batch_from_indices};

#[test]
fn only_complete_identity_indices_share_the_probe_column() -> Result<()> {
    let values = Arc::new(Int32Array::from(vec![10, 20, 30])) as ArrayRef;
    let probe = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)])),
        vec![values.clone()],
    )?;
    for (indices, expected, shared) in [
        (vec![Some(0), Some(1), Some(2)], vec![Some(10), Some(20), Some(30)], true),
        (vec![Some(0), Some(0), Some(2)], vec![Some(10), Some(10), Some(30)], false),
        (vec![Some(0), None, Some(2)], vec![Some(10), None, Some(30)], false),
        (vec![Some(0)], vec![Some(10)], false),
    ] {
        let output = build_batch_from_indices(
            &probe.schema(),
            &probe,
            &probe,
            &UInt64Array::from(vec![0_u64; indices.len()]),
            &UInt32Array::from(indices),
            &[ColumnIndex { index: 0, side: JoinSide::Right }],
            JoinSide::Left,
            JoinType::Left,
        )?;
        assert_eq!(Arc::ptr_eq(output.column(0), &values), shared);
        assert_eq!(output.column(0).as_any().downcast_ref::<Int32Array>().unwrap(), &Int32Array::from(expected));
    }
    Ok(())
}

#[test]
fn integer_hash_candidates_still_check_collisions_and_nulls() -> Result<()> {
    use crate::joins::utils::equal_rows_arr;
    use arrow::array::Int64Array;
    use datafusion_common::NullEquality;

    let build: ArrayRef = Arc::new(Int64Array::from(vec![i64::MAX, -1]));
    let left = UInt64Array::from_iter_values((0..65).map(|i| i % 2));
    let right = UInt32Array::from_iter_values((0..65).rev());
    let mut keys = [Some(i64::MAX), Some(-1)].repeat(33);
    let compare = |keys: &[Option<i64>]| {
        let probe: ArrayRef = Arc::new(Int64Array::from(keys.to_vec()));
        equal_rows_arr(&left, &right, std::slice::from_ref(&build), &[probe], NullEquality::NullEqualsNothing)
    };
    let (l, r) = compare(&keys)?;
    assert_eq!(l.values().as_ptr(), left.values().as_ptr());
    assert_eq!(r.values().as_ptr(), right.values().as_ptr());
    keys[0] = Some(i64::MIN);
    let (l, r) = compare(&keys)?;
    assert_eq!(l, left.slice(0, 64));
    assert_eq!(r, right.slice(0, 64));
    keys[1] = None;
    let (l, r) = compare(&keys)?;
    assert_eq!(l, left.slice(0, 63));
    assert_eq!(r, right.slice(0, 63));
    Ok(())
}

#[test]
fn dense_binary_probe_keeps_sliced_offsets_and_validity() -> Result<()> {
    use crate::joins::utils::dense_probe;
    use arrow::array::BinaryArray;

    for nullable in [false, true] {
        let raw = BinaryArray::from_iter((0..168).map(|i| {
            (!nullable || i % 13 != 0).then_some(&b"abcdefghij"[..i % 11])
        }));
        let array: ArrayRef = Arc::new(raw.slice(5, 153));
        let batch = RecordBatch::try_from_iter([("payload", array.clone())])?;
        let indices = UInt32Array::from_iter_values((0..153).filter(|i| i % 11 != 5));
        let indices = indices.slice(2, indices.len() - 3);
        assert!(dense_probe(&indices, batch.num_rows()));
        let output = build_batch_from_indices(
            &batch.schema(), &batch, &batch, &UInt64Array::from(vec![0; indices.len()]), &indices,
            &[ColumnIndex { index: 0, side: JoinSide::Right }], JoinSide::Left, JoinType::Inner,
        )?;
        assert!(Arc::ptr_eq(&output.schema(), &batch.schema()));
        let reference = arrow::compute::take(array.as_ref(), &indices, None)?;
        assert_eq!(output.column(0).to_data(), reference.to_data());
        let mut repeated = indices.values().to_vec();
        repeated[2] = repeated[1];
        assert!(!dense_probe(&UInt32Array::from(repeated), batch.num_rows()));
    }
    Ok(())
}

#[test]
fn contiguous_build_slices_and_outer_padding_keep_row_order() -> Result<()> {
    let input: ArrayRef = Arc::new(Int32Array::from((0..16).collect::<Vec<i32>>()));
    let batch = RecordBatch::try_from_iter([("v", input.clone())])?;
    let field = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, true)]));
    let ids = UInt64Array::from_iter_values(0..16);
    for selected in [
        ids.slice(1, 15),
        UInt64Array::from(vec![Some(4), Some(4), Some(2), None]),
        UInt64Array::from(vec![None::<u64>, None]),
    ] {
        let output = build_batch_from_indices(
            &field, &batch, &batch, &selected, &UInt32Array::from(vec![0; selected.len()]),
            &[ColumnIndex { index: 0, side: JoinSide::Left }], JoinSide::Left, JoinType::Right,
        )?;
        let reference = arrow::compute::take(input.as_ref(), &selected, None)?;
        assert_eq!(output.column(0).to_data(), reference.to_data());
        if selected.len() == 15 {
            let ptr = |a: &ArrayRef| a.as_any().downcast_ref::<Int32Array>().unwrap().values().as_ptr();
            assert_eq!(ptr(output.column(0)), ptr(&input.slice(1, 15)));
        }
    }
    Ok(())
}

#[test]
fn join_schema_shares_unchanged_fields_and_validates_name_and_ordinal() -> Result<()> {
    use crate::joins::utils::{build_join_schema, check_join_is_valid};
    use datafusion_physical_expr::expressions::Column;
    let input = Schema::new(vec![
        Field::new("k", DataType::Int32, false), Field::new("s", DataType::Binary, true),
    ]);
    let (joined, _) = build_join_schema(&input, &input, &JoinType::Left);
    assert!(Arc::ptr_eq(&joined.fields()[0], &input.fields()[0]));
    assert!(Arc::ptr_eq(&joined.fields()[3], &input.fields()[1]));
    assert!(joined.field(2).is_nullable());
    assert!(!input.field(0).is_nullable());
    for (name, ordinal, valid) in [("k", 0, true), ("k", 1, false), ("s", 2, false)] {
        let checked = check_join_is_valid(&input, &input,
            &[(Arc::new(Column::new(name, ordinal)), Arc::new(Column::new("k", 0)))]);
        assert_eq!(checked.is_ok(), valid);
    }
    Ok(())
}

#[test]
fn small_join_equivalence_recognizes_distinct_arcs_but_not_other_ordinals() {
    use datafusion_physical_expr::{
        PhysicalExprRef, equivalence::{EquivalenceClass, EquivalenceGroup},
        expressions::Column,
    };
    let column = |i| -> PhysicalExprRef { Arc::new(Column::new("k", i)) };
    let left = column(0);
    let group = EquivalenceGroup::new([EquivalenceClass::new([left.clone(), column(1)])]);
    assert!(group.get_equivalence_class(&column(1)).is_some());
    assert!(group.get_equivalence_class(&column(2)).is_none());
    assert!(Arc::ptr_eq(&left, &group.normalize_expr(column(1))));
    assert!(Arc::ptr_eq(&left, &group.normalize_expr(left.clone())));
}

#[test]
fn wide_join_payloads_retain_slices_and_restore_declared_types() -> Result<()> {
    use crate::joins::utils::concat_join_batches;
    use arrow::array::{Array, BinaryArray, BinaryViewArray, StringArray, StringViewArray};
    use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, UnboundedMemoryPool};
    use datafusion_physical_expr::PhysicalExprRef;
    use datafusion_physical_expr::expressions::Column;

    let text = "longer than an inline view";
    let bytes = b"binary bytes \xff\x00 with a suffix".as_slice();
    let source = RecordBatch::try_from_iter([
        ("s", Arc::new(StringArray::from(vec![Some("skip"), Some(text), None])) as ArrayRef),
        ("b", Arc::new(BinaryArray::from(vec![Some(bytes), Some(bytes), None])) as ArrayRef),
        ("k", Arc::new(Int32Array::from(vec![None, Some(1), Some(2)])) as ArrayRef),
    ])?;
    let batches = [source.slice(1, 1), source.slice(2, 1), source.slice(1, 1)];
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let mut memory = MemoryConsumer::new("wide join test").register(&pool);
    memory.try_grow(1024)?;
    let gauge = crate::metrics::Gauge::new();
    let key = Arc::new(Column::new("k", 2)) as PhysicalExprRef;
    let regular = concat_join_batches::<64>(
        &source.schema(), batches.iter(), Some(&[key.clone()]), &mut memory, &gauge,
    )?;
    assert_eq!(regular.schema(), source.schema());
    assert_eq!(memory.size(), 1024);
    // At exactly 52 bytes only the binary payload exceeds the limit.
    let mixed = concat_join_batches::<52>(
        &source.schema(), batches.iter(), Some(&[key.clone()]), &mut memory, &gauge,
    )?;
    assert_eq!(mixed.column(0).data_type(), &DataType::Utf8);
    assert_eq!(mixed.column(1).data_type(), &DataType::BinaryView);
    let wide = concat_join_batches::<40>(
        &source.schema(), batches.iter().rev(), Some(&[key]), &mut memory, &gauge,
    )?;
    assert!(memory.size() > 1024);
    let strings = wide.column(0).as_any().downcast_ref::<StringViewArray>().unwrap();
    let binary = wide.column(1).as_any().downcast_ref::<BinaryViewArray>().unwrap();
    assert_eq!(strings.value(0).as_ptr(),
        source.column(0).as_any().downcast_ref::<StringArray>().unwrap().value(1).as_ptr());
    assert_eq!(binary.value(2), bytes);
    assert!(strings.is_null(1) && binary.is_null(1));
    let indices = (0..3).map(|index| ColumnIndex { index, side: JoinSide::Left }).collect::<Vec<_>>();
    for join in [JoinType::LeftSemi, JoinType::LeftAnti, JoinType::Full] {
        let out = build_batch_from_indices(
            &source.schema(), &wide, &source, &UInt64Array::from(vec![Some(2), None, Some(1)]),
            &UInt32Array::from(vec![0; 3]), &indices, JoinSide::Left, join,
        )?;
        assert_eq!(out.schema(), source.schema());
        assert_eq!(out.column(0).as_any().downcast_ref::<StringArray>().unwrap().value(0), text);
        assert_eq!(out.column(1).as_any().downcast_ref::<BinaryArray>().unwrap().value(0), bytes);
        assert!(out.column(0).is_null(1) && out.column(1).is_null(2));
    }
    let filter = crate::joins::utils::JoinFilter::new(
        Arc::new(datafusion_physical_expr::expressions::IsNotNullExpr::new(
            Arc::new(Column::new("s", 0)),
        )),
        vec![ColumnIndex { index: 0, side: JoinSide::Left }],
        Arc::new(source.schema().project(&[0])?),
    );
    let (kept, _) = crate::joins::utils::apply_join_filter_to_indices(
        &wide, &source, UInt64Array::from(vec![2, 1, 0]), UInt32Array::from(vec![1, 2, 0]),
        &filter, JoinSide::Left, Some(2), JoinType::Inner,
    )?;
    assert_eq!(kept, UInt64Array::from(vec![2, 0]));
    let key = Arc::new(Column::new("s", 0)) as PhysicalExprRef;
    assert!(matches!(concat_join_batches::<40>(
        &source.schema(), batches.iter(), Some(&[key]), &mut memory, &gauge,
    ), Err(datafusion_common::DataFusionError::ResourcesExhausted(_))));
    Ok(())
}

#[test]
fn outer_join_null_indices_do_not_charge_the_first_view() -> Result<()> {
    use crate::joins::utils::{build_batch_empty_build_side, restore_join_bytes};
    use arrow::array::{Array, StringArray, StringViewArray};

    const TEXT: &str = "a long value outside the inline view";
    let build = RecordBatch::try_from_iter([(
        "payload", Arc::new(StringViewArray::from(vec![TEXT])) as ArrayRef,
    )])?;
    let probe = RecordBatch::try_from_iter([(
        "id", Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef,
    )])?;
    let schema = Arc::new(Schema::new(vec![Field::new("payload", DataType::Utf8, true)]));
    let columns = [ColumnIndex { index: 0, side: JoinSide::Left }];
    let left = UInt64Array::from(vec![None, None, Some(0), None, None]);
    let right = UInt32Array::from(vec![0, 1, 2, 3, 4]);
    let expected = StringArray::from(vec![None, None, Some(TEXT), None, None]);

    // A null index can copy view zero into the physical slot. Only one
    // string is live and its length exactly exhausts the test budget.
    let taken = arrow::compute::take(build.column(0).as_ref(), &left, None)?;
    let restored = restore_join_bytes::<{ TEXT.len() }>(taken, &DataType::Utf8)?;
    assert_eq!(restored.as_any().downcast_ref::<StringArray>().unwrap(), &expected);
    let two = UInt64Array::from(vec![Some(0), None, Some(0)]);
    let taken = arrow::compute::take(build.column(0).as_ref(), &two, None)?;
    assert!(matches!(
        restore_join_bytes::<{ TEXT.len() }>(taken, &DataType::Utf8),
        Err(datafusion_common::DataFusionError::ResourcesExhausted(_))
    ));

    for kind in [JoinType::Right, JoinType::Full] {
        let out = build_batch_from_indices(
            &schema, &build, &probe, &left, &right, &columns, JoinSide::Left, kind,
        )?;
        assert_eq!(out.column(0).as_any().downcast_ref::<StringArray>().unwrap(), &expected);
        let empty = build_batch_empty_build_side(&schema, &probe, &columns, kind)?;
        assert_eq!(empty.column(0).data_type(), &DataType::Utf8);
        assert_eq!(empty.column(0).null_count(), probe.num_rows());
    }
    Ok(())
}

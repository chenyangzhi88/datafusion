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

use std::sync::Arc;

use super::super::{
    GroupValues, GroupValuesColumn, GroupValuesRows, new_group_values, short,
};
use crate::aggregates::order::{GroupOrdering, GroupOrderingFull};
use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, BinaryViewArray, Date32Array,
    FixedSizeBinaryArray, Int16Array, StringArray, StringViewArray, UInt32Array,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion_common::Result;
use datafusion_expr::EmitTo;

fn schema_of(cols: &[ArrayRef]) -> SchemaRef {
    Arc::new(Schema::new(
        cols.iter()
            .enumerate()
            .map(|(i, col)| Field::new(format!("k{i}"), col.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ))
}

fn compare(
    actual: &mut dyn GroupValues,
    original: &mut dyn GroupValues,
    cols: &[ArrayRef],
) -> Result<Vec<usize>> {
    let mut ids = vec![usize::MAX; 7];
    let mut expected = Vec::new();
    actual.intern(cols, &mut ids)?;
    original.intern(cols, &mut expected)?;
    assert_eq!(ids, expected);
    assert_eq!(actual.len(), original.len());
    assert_eq!(actual.is_empty(), original.is_empty());
    Ok(ids)
}

fn emit(
    actual: &mut dyn GroupValues,
    original: &mut dyn GroupValues,
    how: EmitTo,
) -> Result<()> {
    let a = actual.emit(how)?;
    let b = original.emit(how)?;
    assert_eq!(a.len(), b.len());
    for (left, right) in a.iter().zip(&b) {
        assert_eq!(
            Array::to_data(left.as_ref()),
            Array::to_data(right.as_ref())
        );
    }
    assert_eq!(actual.len(), original.len());
    Ok(())
}

#[test]
fn short_views_distinguish_null_lengths_and_column_boundaries() -> Result<()> {
    let views = |pairs: &[(Option<&str>, Option<&str>)]| -> Vec<ArrayRef> {
        vec![
            Arc::new(StringViewArray::from_iter(pairs.iter().map(|p| p.0))),
            Arc::new(BinaryViewArray::from_iter(
                pairs.iter().map(|p| p.1.map(str::as_bytes)),
            )),
        ]
    };
    let first = views(&[
        (Some("skip"), None),
        (Some("ab"), Some("c")),
        (Some("a"), Some("bc")),
        (Some("a"), Some("")),
        (Some("a\0"), Some("")),
        (None, Some("")),
        (Some(""), None),
        (None, None),
        (Some(""), Some("")),
        (Some("1234"), Some("5678")),
        (Some("ab"), Some("c")),
    ]);
    let input = first.iter().map(|a| a.slice(1, 10)).collect::<Vec<_>>();
    let schema = schema_of(&input);
    let mut actual = new_group_values(schema.clone(), &GroupOrdering::None)?;
    let mut original = GroupValuesColumn::<false>::try_new(schema)?;
    let ids = compare(actual.as_mut(), &mut original, &input)?;
    assert_eq!(actual.len(), 9);
    assert_eq!(ids[0], ids[9]);
    compare(actual.as_mut(), &mut original, &input)?;
    // One oversized tuple forces the *entire* batch through the original table.
    let mixed = views(&[
        (Some("1234"), Some("5678")),
        (Some("1234"), Some("56789")),
        (Some("an indirect view"), None),
        (Some("1234"), Some("56789")),
        (None, None),
    ]);
    let ids = compare(actual.as_mut(), &mut original, &mixed)?;
    assert_eq!(ids[1], ids[3]);
    assert_ne!(ids[0], ids[1]);
    // Two tagged 32-bit IDs exceed the payload limit. The suffix of the
    // second ID must still distinguish groups even when the prefix matches.
    let tagged = views(&[
        (Some("\0\x01\0\0\0"), Some("\0\x02\0\0\0")),
        (Some("\0\x01\0\0\0"), Some("\0\x02\0\0\x01")),
        (Some("\0\x01\0\0\0"), Some("\0\x02\0\0\0")),
    ]);
    let ids = compare(actual.as_mut(), &mut original, &tagged)?;
    assert_ne!(ids[0], ids[1]);
    assert_eq!(ids[0], ids[2]);
    compare(actual.as_mut(), &mut original, &input)?;
    emit(actual.as_mut(), &mut original, EmitTo::All)
}

#[test]
fn short_hits_skip_hashes_and_invalidate_after_emit_and_clear() -> Result<()> {
    let inputs = |values: Vec<i16>| -> Vec<ArrayRef> {
        vec![
            Arc::new(Date32Array::from(vec![-1; values.len()])),
            Arc::new(Int16Array::from(values)),
        ]
    };
    let first = inputs(vec![-1, -1]);
    let schema = schema_of(&first);
    let mut original = GroupValuesColumn::<false>::try_new(schema.clone())?;
    let mut actual = new_group_values(schema, &GroupOrdering::None)?;
    compare(actual.as_mut(), &mut original, &first)?;
    let warm = actual.size();
    assert_eq!(warm, original.size() + 4096);
    compare(actual.as_mut(), &mut original, &inputs(vec![-1; 1025]))?;
    // The original allocates one hash per input row, a hit never grows it.
    assert!(original.size() > warm);
    assert_eq!(actual.size(), warm);
    let next = inputs(vec![-1, i16::MIN, 0, i16::MAX, -1]);
    let ids = compare(actual.as_mut(), &mut original, &next)?;
    emit(actual.as_mut(), &mut original, EmitTo::First(1))?;
    // Only a retained group: an inserted key must not mask a stale hit.
    let shifted = compare(actual.as_mut(), &mut original, &inputs(vec![i16::MIN]))?;
    assert_eq!(shifted[0], ids[1] - 1);
    compare(actual.as_mut(), &mut original, &next)?;
    compare(actual.as_mut(), &mut original, &next)?;
    actual.clear_shrink(0);
    original.clear_shrink(0);
    assert!(actual.is_empty());
    compare(actual.as_mut(), &mut original, &inputs(vec![0, -1]))?;
    emit(actual.as_mut(), &mut original, EmitTo::All)
}

#[test]
fn byte_columns_and_fixed_binary_use_the_original_group_ids() -> Result<()> {
    let text: ArrayRef = Arc::new(StringArray::from(vec!["a", "ab", "a", ""]));
    let binary: ArrayRef = Arc::new(BinaryArray::from(vec![
        Some(&b"bc"[..]),
        Some(&b"c"[..]),
        Some(&b"bc"[..]),
        None,
    ]));
    let fixed: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(
        [b"ab", b"cd", b"ab", b"cd"].into_iter(),
    )?);
    for cols in [
        vec![text.clone(), binary.clone()],
        vec![fixed, text, binary],
    ] {
        let schema = schema_of(&cols);
        let mut actual = new_group_values(schema.clone(), &GroupOrdering::None)?;
        let mut original: Box<dyn GroupValues> = if cols.len() == 2 {
            Box::new(GroupValuesColumn::<false>::try_new(schema)?)
        } else {
            Box::new(GroupValuesRows::try_new(schema)?)
        };
        for _ in 0..3 {
            let ids = compare(actual.as_mut(), original.as_mut(), &cols)?;
            assert_eq!(ids[0], ids[2]);
            assert_ne!(ids[0], ids[1]);
        }
        emit(actual.as_mut(), original.as_mut(), EmitTo::All)?;
    }
    Ok(())
}

#[test]
fn tagged_three_byte_views_hit_in_pairs() -> Result<()> {
    let pairs = |rows: usize| -> Vec<ArrayRef> {
        [1_u8, 2]
            .into_iter()
            .map(|id| {
                let a = [0, id, 0];
                let b = [0, id, 1];
                Arc::new(BinaryViewArray::from_iter_values(
                    (0..rows).map(|i| if i % 2 == 0 { &a[..] } else { &b[..] }),
                )) as ArrayRef
            })
            .collect()
    };
    let cols = pairs(2);
    let schema = schema_of(&cols);
    let mut actual = new_group_values(schema.clone(), &GroupOrdering::None)?;
    let mut original = GroupValuesColumn::<false>::try_new(schema)?;
    let ids = compare(actual.as_mut(), &mut original, &cols)?;
    assert_ne!(ids[0], ids[1]);
    let warm = actual.size();
    compare(actual.as_mut(), &mut original, &pairs(2048))?;
    assert_eq!(actual.size(), warm);
    assert!(original.size() > warm);
    emit(actual.as_mut(), &mut original, EmitTo::All)
}

fn integer_pairs(values: Vec<u32>) -> Vec<ArrayRef> {
    vec![
        Arc::new(UInt32Array::from(vec![0; values.len()])),
        Arc::new(UInt32Array::from(values)),
    ]
}

#[test]
fn colliding_keys_wrap_at_the_last_slot_and_remain_hits() -> Result<()> {
    // Two four-byte components, the first zero: the payload is the second.
    let keys = (0..4096_u32)
        .filter(|&v| short::slot(u64::from(v), 0x44) == 255)
        .take(4)
        .collect::<Vec<_>>();
    assert_eq!(keys.len(), 4);
    let cols = integer_pairs(keys.clone());
    let schema = schema_of(&cols);
    let mut actual = new_group_values(schema.clone(), &GroupOrdering::None)?;
    let mut original = GroupValuesColumn::<false>::try_new(schema)?;
    compare(actual.as_mut(), &mut original, &cols)?;
    let warm = actual.size();
    let repeated = integer_pairs(keys.repeat(512));
    for _ in 0..5 {
        compare(actual.as_mut(), &mut original, &repeated)?;
        assert_eq!(actual.size(), warm);
        assert!(original.size() > warm);
    }
    emit(actual.as_mut(), &mut original, EmitTo::All)
}

#[test]
fn half_full_hits_then_releases_on_group_129() -> Result<()> {
    let keys = (0..128).collect::<Vec<u32>>();
    let cols = integer_pairs(keys.clone());
    let schema = schema_of(&cols);
    let mut actual = new_group_values(schema.clone(), &GroupOrdering::None)?;
    let mut original = GroupValuesColumn::<false>::try_new(schema.clone())?;
    let ids = compare(actual.as_mut(), &mut original, &cols)?;
    let warm = actual.size();
    assert_eq!(warm, original.size() + 4096);
    let mut repeated = Vec::new();
    actual.intern(&integer_pairs(keys.repeat(16)), &mut repeated)?;
    assert_eq!(repeated, ids.repeat(16));
    assert_eq!(actual.size(), warm);
    compare(actual.as_mut(), &mut original, &integer_pairs(vec![128]))?;
    assert_eq!(actual.len(), 129);
    assert_eq!(actual.size(), original.size());
    compare(actual.as_mut(), &mut original, &cols)?;
    emit(actual.as_mut(), &mut original, EmitTo::All)?;

    let mut actual = new_group_values(schema.clone(), &GroupOrdering::None)?;
    let mut original = GroupValuesColumn::<false>::try_new(schema)?;
    compare(
        actual.as_mut(),
        &mut original,
        &integer_pairs((0..1024).collect()),
    )?;
    assert_eq!(actual.size(), original.size());
    actual.clear_shrink(0);
    original.clear_shrink(0);
    compare(actual.as_mut(), &mut original, &integer_pairs(vec![1]))?;
    assert_eq!(actual.size(), original.size());
    emit(actual.as_mut(), &mut original, EmitTo::All)
}

#[test]
fn four_consecutive_misses_still_retire_the_table() -> Result<()> {
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["12345"])),
        Arc::new(StringArray::from(vec!["6789"])),
    ];
    let schema = schema_of(&cols);
    let mut actual = new_group_values(schema.clone(), &GroupOrdering::None)?;
    let mut original = GroupValuesColumn::<false>::try_new(schema)?;
    for _ in 0..3 {
        compare(actual.as_mut(), &mut original, &cols)?;
        assert_eq!(actual.size(), original.size() + 4096);
    }
    let before = actual.size();
    compare(actual.as_mut(), &mut original, &cols)?;
    assert_eq!(actual.size() + 4096, before);
    compare(actual.as_mut(), &mut original, &cols)?;
    assert_eq!(actual.size(), original.size());
    emit(actual.as_mut(), &mut original, EmitTo::All)
}

#[test]
fn ordered_single_and_non_byte_equal_shapes_keep_the_factory() -> Result<()> {
    let field = |ty| Field::new("b", ty, true);
    assert!(!short::supported(&Schema::new(vec![field(
        DataType::Binary
    )])));
    for ty in [
        DataType::Float64,
        DataType::Decimal256(40, 2),
        DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8)),
        DataType::List(Arc::new(field(DataType::Int32))),
    ] {
        assert!(!short::supported(&Schema::new(vec![
            Field::new("a", DataType::Binary, true),
            field(ty)
        ])));
    }
    let cols: Vec<ArrayRef> = vec![
        Arc::new(Int16Array::from(vec![-1, 0, 1])),
        Arc::new(Int16Array::from(vec![1, 2, 3])),
    ];
    let schema = schema_of(&cols);
    let mut ordered = new_group_values(
        schema.clone(),
        &GroupOrdering::Full(GroupOrderingFull::new()),
    )?;
    let mut original = GroupValuesColumn::<true>::try_new(schema)?;
    compare(ordered.as_mut(), &mut original, &cols)?;
    assert_eq!(ordered.size(), original.size());
    emit(ordered.as_mut(), &mut original, EmitTo::All)
}

#[tokio::test]
async fn short_groups_spill_and_merge_with_the_ordered_factory() -> Result<()> {
    use crate::ExecutionPlan;
    use crate::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use crate::common::collect;
    use crate::expressions::col;
    use crate::metrics::MetricValue;
    use crate::test::TestMemoryExec;
    use arrow::datatypes::{Int64Type, UInt32Type};
    use arrow::record_batch::RecordBatch;
    use datafusion_execution::TaskContext;
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::memory_pool::FairSpillPool;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;

    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::UInt32, false),
        Field::new("b", DataType::UInt32, false),
    ]));
    let mut batches = Vec::new();
    // Warm one key, then force a spill. Each key occurs again in a later run.
    for _ in 0..2 {
        batches.push(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![0; 32])),
                Arc::new(UInt32Array::from(vec![0; 32])),
            ],
        )?);
    }
    for _ in 0..2 {
        for i in (0..2048_u32).step_by(32) {
            batches.push(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt32Array::from_iter_values(i..i + 32)),
                    Arc::new(UInt32Array::from_iter_values((i..i + 32).map(|x| x % 7))),
                ],
            )?);
        }
    }
    let input = TestMemoryExec::try_new_exec(&[batches], schema.clone(), None)?;
    let plan = AggregateExec::try_new(
        AggregateMode::Single,
        PhysicalGroupBy::new_single(vec![
            (col("a", &schema)?, "a".to_owned()),
            (col("b", &schema)?, "b".to_owned()),
        ]),
        vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("b", &schema)?])
                .schema(schema.clone())
                .alias("n")
                .build()?,
        )],
        vec![None],
        input,
        schema,
    )?;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(FairSpillPool::new(64 * 1024)))
        .build_arc()?;
    let ctx = TaskContext::default()
        .with_session_config(SessionConfig::new().with_batch_size(32))
        .with_runtime(runtime);
    let output = collect(plan.execute(0, Arc::new(ctx))?).await?;
    assert!(
        plan.metrics()
            .unwrap()
            .iter()
            .any(|m| matches!(m.value(), MetricValue::SpillCount(n) if n.value() > 0))
    );
    let mut seen = [false; 2048];
    for batch in output {
        let a = batch.column(0).as_primitive::<UInt32Type>();
        let b = batch.column(1).as_primitive::<UInt32Type>();
        let counts = batch.column(2).as_primitive::<Int64Type>();
        for row in 0..batch.num_rows() {
            let key = a.value(row);
            assert!(!std::mem::replace(&mut seen[key as usize], true));
            assert_eq!(b.value(row), key % 7);
            assert_eq!(counts.value(row), if key == 0 { 66 } else { 2 });
        }
    }
    assert!(seen.into_iter().all(|x| x));
    Ok(())
}

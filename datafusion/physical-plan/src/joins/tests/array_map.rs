use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array};
use datafusion_common::Result;

use crate::joins::array_map::ArrayMap;

#[test]
fn existence_lookup_skips_duplicates_but_resumes_at_the_next_probe() -> Result<()> {
    let build: ArrayRef = Arc::new(Int32Array::from(vec![1, 1, 1, 2]));
    let probe = [Arc::new(Int32Array::from(vec![None, Some(1), Some(1), Some(3), Some(2)])) as ArrayRef];
    for (existence, expected) in [
        (true, vec![(1, 0), (2, 0), (4, 3)]),
        (false, vec![(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (4, 3)]),
    ] {
        let map = ArrayMap::try_new(&build, 1, 2, existence)?;
        let (mut probes, mut builds) = (vec![], vec![]);
        let mut rows: Vec<(u32, u64)> = vec![];
        let mut offset = Some((0, None));
        while let Some(start) = offset {
            offset = map.get_matched_indices_with_limit_offset(&probe, 1, start, &mut probes, &mut builds)?;
            rows.extend(probes.iter().copied().zip(builds.iter().copied()));
            assert!(rows.len() <= expected.len());
        }
        assert_eq!(rows, expected);
    }
    Ok(())
}

#[test]
fn probe_only_keeps_the_first_build_hit_without_a_duplicate_chain() -> Result<()> {
    let build: ArrayRef = Arc::new(Int32Array::from(vec![None, Some(2), Some(2), Some(3)]));
    let map = ArrayMap::try_new(&build, 2, 3, true)?;
    assert_eq!(map.size(), 2 * size_of::<u32>());
    assert_eq!(map.num_of_distinct_key(), 2);
    let keys: ArrayRef = Arc::new(Int32Array::from(vec![
        Some(3), Some(2), None, Some(3), Some(3), Some(4),
    ]));
    let mut probes = vec![];
    let mut builds = vec![];
    let mut start = Some((0, None));
    let mut hits = vec![];
    while let Some(offset) = start {
        start = map.lookup_indices(&[keys.slice(1, 5)], 2, offset, true, &mut probes, &mut builds)?;
        assert!(builds.is_empty());
        hits.extend_from_slice(&probes);
        assert!(hits.len() <= 3);
    }
    assert_eq!(hits, [0, 2, 3]);
    Ok(())
}

#[tokio::test]
async fn existence_matches_across_batches_with_duplicates_and_nulls() -> Result<()> {
    use crate::joins::{HashJoinExec, PartitionMode};
    use crate::{ExecutionPlan, common, expressions::Column, test::TestMemoryExec};
    use arrow::array::RecordBatch;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::{JoinType, NullEquality};
    use datafusion_execution::{TaskContext, config::SessionConfig};

    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, true)]));
    let batch = |values: Vec<Option<i32>>| {
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(values))])
    };
    let inputs = vec![
        batch(vec![Some(8), Some(1), Some(3), Some(1), Some(2)])?.slice(1, 4),
        batch(vec![])?,
        batch(vec![None, None])?,
        batch(vec![Some(4), Some(2), Some(1)])?,
    ];
    let all = vec![Some(1), Some(3), Some(1), Some(2), None, None, Some(4), Some(2), Some(1)];
    for build in [vec![], vec![None, None], vec![Some(1), Some(1), Some(1), None, Some(2)]] {
        for kind in [JoinType::RightSemi, JoinType::RightAnti] {
            let expected = all.iter().copied().filter(|v| {
                (v.is_some() && build.contains(v)) == (kind == JoinType::RightSemi)
            }).collect::<Vec<_>>();
            for array_map in [true, false] {
                for count_only in [true, false] {
                    let mut config = SessionConfig::default().with_batch_size(2);
                    let exec = &mut config.options_mut().execution;
                    exec.perfect_hash_join_small_build_threshold = if array_map { 100 } else { 0 };
                    exec.perfect_hash_join_min_key_density = if array_map { 0.0 } else { f64::INFINITY };
                    let context = Arc::new(TaskContext::default().with_session_config(config));
                    let left = TestMemoryExec::try_new_exec(&[vec![batch(build.clone())?]], schema.clone(), None)?;
                    let right = TestMemoryExec::try_new_exec(std::slice::from_ref(&inputs), schema.clone(), None)?;
                    let join = HashJoinExec::try_new(
                        left, right, vec![(Arc::new(Column::new("k", 0)), Arc::new(Column::new("k", 0)))],
                        None, &kind, count_only.then(Vec::new), PartitionMode::CollectLeft,
                        NullEquality::NullEqualsNothing, false,
                    )?;
                    let output = common::collect(join.execute(0, context.clone())?).await?;
                    if build.contains(&Some(1)) && !count_only && kind == JoinType::RightSemi {
                        let created = join.metrics().unwrap()
                            .sum_by_name("array_map_created_count").unwrap().as_usize();
                        assert_eq!(created > 0, array_map);
                        // Reusing the existence-only map would lose six matches.
                        let inner = join.builder().with_type(JoinType::Inner).build()?;
                        let pairs = common::collect(inner.execute(0, context)?).await?;
                        assert_eq!(pairs.iter().map(RecordBatch::num_rows).sum::<usize>(), 11);
                    }
                    assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), expected.len());
                    if count_only {
                        assert!(output.iter().all(|batch| batch.num_columns() == 0));
                    } else {
                        let rows = output.iter().flat_map(|batch| {
                            batch.column(0).as_any().downcast_ref::<Int32Array>().unwrap().iter()
                        }).collect::<Vec<_>>();
                        assert_eq!(rows, expected);
                    }
                }
            }
        }
    }
    Ok(())
}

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
use arrow::datatypes::{
    Date32Type, Decimal128Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};

fn check<T: ArrowPrimitiveType>(
    groups: &mut GroupValuesPrimitive<T>,
    reference: &mut GroupValuesPrimitive<T>,
    keys: ArrayRef,
) -> Result<Vec<usize>>
where
    T::Native: HashValue,
{
    let mut actual = vec![usize::MAX; 3];
    let mut expected = Vec::new();
    groups.intern(std::slice::from_ref(&keys), &mut actual)?;
    reference.intern(&[keys], &mut expected)?;
    assert_eq!(actual, expected);
    assert_eq!(groups.len(), reference.len());
    Ok(actual)
}

fn pair<T: ArrowPrimitiveType>() -> (GroupValuesPrimitive<T>, GroupValuesPrimitive<T>) {
    let mut reference = GroupValuesPrimitive::new(T::DATA_TYPE);
    reference.index = Index::Hash(HashTable::with_capacity(INITIAL_GROUPS));
    (GroupValuesPrimitive::new(T::DATA_TYPE), reference)
}

#[test]
fn direct_keys_keep_encounter_order_at_both_limits() -> Result<()> {
    macro_rules! limits {
        ($ty:ty, $native:ty) => {{
            let (mut groups, mut reference) = pair::<$ty>();
            for edge in [<$native>::MIN, <$native>::MAX - 2] {
                let keys: ArrayRef = Arc::new(PrimitiveArray::<$ty>::from(vec![
                    Some(edge + 2), None, Some(edge), Some(edge + 2), Some(edge + 1),
                ]));
                assert_eq!(check(&mut groups, &mut reference, keys)?, [0, 1, 2, 0, 3]);
                assert!(matches!(groups.index, Index::Direct { .. }));
                assert_eq!(groups.emit(EmitTo::All)?[0].to_data(),
                    reference.emit(EmitTo::All)?[0].to_data());
            }
        }};
    }
    limits!(Int8Type, i8);
    limits!(Int16Type, i16);
    limits!(Int32Type, i32);
    limits!(Int64Type, i64);
    limits!(UInt8Type, u8);
    limits!(UInt16Type, u16);
    limits!(UInt32Type, u32);
    limits!(UInt64Type, u64);
    limits!(Date32Type, i32);
    Ok(())
}

#[test]
fn growth_partial_emit_shrink_and_one_way_fallback() -> Result<()> {
    let (mut groups, mut reference) = pair::<Int64Type>();
    let input = |keys: Vec<Option<i64>>| -> ArrayRef {
        Arc::new(PrimitiveArray::<Int64Type>::from(keys))
    };
    let empty_size = groups.size();
    check(&mut groups, &mut reference, input(vec![]))?;
    check(&mut groups, &mut reference, input(vec![None; 67]))?;
    let sliced = input(vec![Some(i64::MIN), Some(2), None, Some(3), Some(i64::MAX)]);
    check(&mut groups, &mut reference, sliced.slice(1, 3))?;
    check(&mut groups, &mut reference, input(vec![Some(-3), Some(5), Some(2)]))?;
    assert!(matches!(groups.index, Index::Direct { .. }));
    assert!(groups.size() >= empty_size + 9 * size_of::<u16>());
    for n in [0, 2] {
        assert_eq!(groups.emit(EmitTo::First(n))?[0].to_data(),
            reference.emit(EmitTo::First(n))?[0].to_data());
    }
    check(&mut groups, &mut reference, input(vec![Some(0), None, Some(2), Some(-3)]))?;
    assert_eq!(groups.emit(EmitTo::First(1))?[0].to_data(),
        reference.emit(EmitTo::First(1))?[0].to_data());
    let mut wide = vec![Some(5); 131];
    wide.extend([Some(i64::MAX), Some(i64::MIN), None, Some(-3), Some(0)]);
    check(&mut groups, &mut reference, input(wide))?;
    assert!(matches!(groups.index, Index::Hash(_)));
    let output = groups.emit(EmitTo::All)?.remove(0);
    assert_eq!(output.to_data(), reference.emit(EmitTo::All)?[0].to_data());
    // Emitted values can be re-interned into a fresh merge table.
    let (mut merge, mut original) = pair::<Int64Type>();
    check(&mut merge, &mut original, Arc::clone(&output))?;
    check(&mut merge, &mut original, output)?;
    check(&mut groups, &mut reference, input(vec![None, Some(1), Some(1)]))?;
    groups.clear_shrink(0);
    reference.clear_shrink(0);
    assert_eq!(check(&mut groups, &mut reference, input(vec![Some(1), None]))?, [0, 1]);
    assert!(matches!(groups.index, Index::Hash(_)));
    Ok(())
}

#[test]
fn null_storage_is_ignored_and_non_integer_types_stay_hashed() -> Result<()> {
    let (mut groups, mut reference) = pair::<Date32Type>();
    let keys = PrimitiveArray::<Date32Type>::new(
        vec![-1, i32::MAX, 0, -1].into(),
        Some(arrow::buffer::NullBuffer::from(vec![true, false, true, true])),
    );
    assert_eq!(check(&mut groups, &mut reference, Arc::new(keys))?, [0, 1, 2, 0]);
    assert!(matches!(groups.index, Index::Direct { .. }));
    groups.clear_shrink(0);
    assert!(groups.is_empty());
    assert_eq!(groups.size(), 0);
    assert!(matches!(pair::<Decimal128Type>().0.index, Index::Hash(_)));
    assert!(matches!(pair::<Float64Type>().0.index, Index::Hash(_)));
    Ok(())
}

#[test]
fn large_first_range_requires_evidence_and_stays_bounded() -> Result<()> {
    let (mut dates, mut reference) = pair::<Date32Type>();
    let data: ArrayRef = Arc::new(PrimitiveArray::<Date32Type>::from_iter_values(
        (0..8192).map(|i| i % 3001 - 1500),
    ));
    check(&mut dates, &mut reference, data)?;
    assert!(matches!(&dates.index, Index::Direct { slots, .. } if slots.len() == 3001));
    assert!(dates.size() <= reference.size());

    let (mut sparse, mut reference) = pair::<Int32Type>();
    let data: ArrayRef = Arc::new(PrimitiveArray::<Int32Type>::from_iter_values(
        (0..8192).map(|i| if i % 2 == 0 { -1500 } else { 1500 }),
    ));
    check(&mut sparse, &mut reference, data)?;
    assert!(matches!(sparse.index, Index::Hash(_)));

    let (mut groups, mut reference) = pair::<UInt64Type>();
    let data: ArrayRef = Arc::new(PrimitiveArray::<UInt64Type>::from_iter_values(
        0..MAX_SLOTS as u64,
    ));
    check(&mut groups, &mut reference, data)?;
    assert!(matches!(groups.index, Index::Direct { .. }));
    let tail = Arc::new(PrimitiveArray::<UInt64Type>::from(vec![
        None, Some(MAX_SLOTS as u64), Some(0),
    ]));
    check(&mut groups, &mut reference, tail)?;
    assert!(matches!(groups.index, Index::Hash(_)));
    Ok(())
}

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

use crate::aggregates::group_values::GroupValues;
use ahash::RandomState;
use arrow::array::types::{IntervalDayTime, IntervalMonthDayNano};
use arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, NullBufferBuilder, PrimitiveArray,
    cast::AsArray,
};
use arrow::datatypes::{ArrowNativeType, DataType, i256};
use datafusion_common::Result;
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::EmitTo;
use half::f16;
use hashbrown::hash_table::HashTable;
use std::mem::size_of;
use std::sync::Arc;

/// A trait to allow hashing of floating point numbers
pub(crate) trait HashValue {
    fn hash(&self, state: &RandomState) -> u64;
}

macro_rules! hash_integer {
    ($($t:ty),+) => {
        $(impl HashValue for $t {
            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(self)
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }
        })+
    };
}
hash_integer!(i8, i16, i32, i64, i128, i256);
hash_integer!(u8, u16, u32, u64);
hash_integer!(IntervalDayTime, IntervalMonthDayNano);

macro_rules! hash_float {
    ($($t:ty),+) => {
        $(impl HashValue for $t {
            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(self.to_bits())
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }
        })+
    };
}

hash_float!(f16, f32, f64);

const INITIAL_GROUPS: usize = 128;
const MAX_SLOTS: usize = (32 * 1024) / size_of::<u16>();
const SLOTS_PER_GROUP: usize = size_of::<(usize, u64)>() / size_of::<u16>();

// Both indexes refer to the same insertion-ordered values. The direct
// index uses zero for a vacant slot, otherwise group_id + 1 (including
// room for a separate null group). A hash index is never converted back.
enum Index {
    Direct { base: usize, slots: Vec<u16> },
    Hash(HashTable<(usize, u64)>),
}

// Bound the vector by the original hash payload budget, even for sparse
// keys. Charge at most 32 KiB, well below the u16 group-id limit.
fn prepare_slots<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
    sign: usize,
    groups: usize,
    base: &mut usize,
    slots: &mut Vec<u16>,
) -> bool {
    let budget = groups.max(INITIAL_GROUPS);
    let limit = budget
        .max(array.len() - array.null_count())
        .saturating_mul(SLOTS_PER_GROUP)
        .min(MAX_SLOTS);
    let (mut lo, mut hi) = if slots.is_empty() {
        (usize::MAX, 0)
    } else {
        (*base, *base + (slots.len() - 1))
    };
    // Bias signed keys into unsigned order before taking differences.
    // Stop on the first wide block, before assigning any group in this batch.
    let mut scan = |values: &[T::Native]| {
        for block in values.chunks(64) {
            for &key in block {
                let k = key.as_usize() ^ sign;
                lo = lo.min(k);
                hi = hi.max(k);
            }
            if hi - lo >= limit {
                return false;
            }
        }
        true
    };
    let values = array.values();
    if let Some(nulls) = array.nulls().filter(|n| n.null_count() != 0) {
        for (start, end) in nulls.valid_slices() {
            if !scan(&values[start..end]) {
                return false;
            }
        }
    } else if !scan(values) {
        return false;
    }
    if lo > hi {
        return true; // no previous keys and no valid inputs
    }
    let len = hi - lo + 1;
    if len > slots.len() {
        // A dense first batch can justify a larger range than the initial
        // hash capacity. Count distinct low bits only when growing beyond
        // the proven budget. Collisions can only underestimate cardinality.
        let needed = len.div_ceil(SLOTS_PER_GROUP);
        if needed > budget {
            let mut seen = [0u64; 32];
            let mut count = 0;
            for key in array.iter().flatten() {
                let k = key.as_usize();
                let word = &mut seen[(k >> 6) & 31];
                let bit = 1u64 << (k & 63);
                count += usize::from(*word & bit == 0);
                *word |= bit;
                if count >= needed {
                    break;
                }
            }
            if count < needed {
                return false;
            }
        }
        let old = slots.len();
        slots.reserve_exact(len - old);
        slots.resize(len, 0);
        if old != 0 && lo < *base {
            let offset = *base - lo;
            slots.copy_within(..old, offset);
            slots[..offset].fill(0);
        }
        *base = lo;
    }
    true
}

/// A [`GroupValues`] storing a single column of primitive values
///
/// This specialization is significantly faster than using the more general
/// purpose `Row`s format
pub struct GroupValuesPrimitive<T: ArrowPrimitiveType> {
    /// The data type of the output array
    data_type: DataType,
    index: Index,
    /// The group index of the null value if any
    null_group: Option<usize>,
    /// The values for each group index
    values: Vec<T::Native>,
    /// The random state used to generate hashes
    random_state: RandomState,
}

impl<T: ArrowPrimitiveType> GroupValuesPrimitive<T> {
    pub fn new(data_type: DataType) -> Self {
        assert!(PrimitiveArray::<T>::is_compatible(&data_type));
        // as_usize must preserve every bit of a candidate key.
        let direct = (data_type.is_integer() || data_type == DataType::Date32)
            && (usize::BITS >= 64 || !matches!(data_type, DataType::Int64 | DataType::UInt64));
        Self {
            data_type,
            index: if direct {
                Index::Direct { base: 0, slots: Vec::new() }
            } else {
                Index::Hash(HashTable::with_capacity(INITIAL_GROUPS))
            },
            values: Vec::with_capacity(INITIAL_GROUPS),
            null_group: None,
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
        }
    }
}

impl<T: ArrowPrimitiveType> GroupValues for GroupValuesPrimitive<T>
where
    T::Native: HashValue,
{
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        assert_eq!(cols.len(), 1);
        groups.clear();

        let array = cols[0].as_primitive::<T>();
        if let Index::Direct { base, slots } = &mut self.index {
            let sign = match self.data_type {
                DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => 0,
                _ => 1usize << (usize::BITS - 1),
            };
            let non_null_groups = self.values.len() - usize::from(self.null_group.is_some());
            if prepare_slots(array, sign, non_null_groups, base, slots) {
                let origin = *base ^ sign;
                let mut lookup = |key: T::Native, values: &mut Vec<T::Native>| {
                    let entry = &mut slots[key.as_usize().wrapping_sub(origin)];
                    if *entry == 0 {
                        values.push(key);
                        *entry = values.len() as u16;
                    }
                    usize::from(*entry - 1)
                };
                if array.null_count() == 0 {
                    groups.extend(array.values().iter().map(|&key| lookup(key, &mut self.values)));
                } else {
                    for value in array {
                        groups.push(match value {
                            Some(key) => lookup(key, &mut self.values),
                            None => *self.null_group.get_or_insert_with(|| {
                                self.values.push(Default::default());
                                self.values.len() - 1
                            }),
                        });
                    }
                }
                return Ok(());
            }

            // Rebuild from emitted-order keys, skipping the null placeholder.
            // No current input row has been consumed yet.
            let mut map = HashTable::with_capacity(non_null_groups.max(INITIAL_GROUPS));
            for (id, key) in self.values.iter().enumerate() {
                if Some(id) != self.null_group {
                    let hash = key.hash(&self.random_state);
                    map.insert_unique(hash, (id, hash), |&(_, h)| h);
                }
            }
            self.index = Index::Hash(map);
        }
        let Index::Hash(map) = &mut self.index else {
            unreachable!()
        };
        for v in array {
            let group_id = match v {
                None => *self.null_group.get_or_insert_with(|| {
                    let group_id = self.values.len();
                    self.values.push(Default::default());
                    group_id
                }),
                Some(key) => {
                    let state = &self.random_state;
                    let hash = key.hash(state);
                    let insert = map.entry(
                        hash,
                        |&(g, h)| unsafe {
                            hash == h && self.values.get_unchecked(g).is_eq(key)
                        },
                        |&(_, h)| h,
                    );

                    match insert {
                        hashbrown::hash_table::Entry::Occupied(o) => o.get().0,
                        hashbrown::hash_table::Entry::Vacant(v) => {
                            let g = self.values.len();
                            v.insert((g, hash));
                            self.values.push(key);
                            g
                        }
                    }
                }
            };
            groups.push(group_id)
        }
        Ok(())
    }

    fn size(&self) -> usize {
        self.values.allocated_size() + match &self.index {
            Index::Direct { slots, .. } => slots.allocated_size(),
            Index::Hash(map) => map.capacity() * size_of::<(usize, u64)>(),
        }
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        fn build_primitive<T: ArrowPrimitiveType>(
            values: Vec<T::Native>,
            null_idx: Option<usize>,
        ) -> PrimitiveArray<T> {
            let nulls = null_idx.map(|null_idx| {
                let mut buffer = NullBufferBuilder::new(values.len());
                buffer.append_n_non_nulls(null_idx);
                buffer.append_null();
                buffer.append_n_non_nulls(values.len() - null_idx - 1);
                // NOTE: The inner builder must be constructed as there is at least one null
                buffer.finish().unwrap()
            });
            PrimitiveArray::<T>::new(values.into(), nulls)
        }

        let array: PrimitiveArray<T> = match emit_to {
            EmitTo::All => {
                match &mut self.index {
                    Index::Direct { slots, .. } => slots.clear(),
                    Index::Hash(map) => map.clear(),
                }
                build_primitive(std::mem::take(&mut self.values), self.null_group.take())
            }
            EmitTo::First(n) => {
                match &mut self.index {
                    Index::Direct { base, slots } => {
                        for id in slots.iter_mut() {
                            *id = id.saturating_sub(n as u16);
                        }
                        if let Some(lo) = slots.iter().position(|&id| id != 0) {
                            let hi = slots.iter().rposition(|&id| id != 0).unwrap();
                            slots.copy_within(lo..=hi, 0);
                            slots.truncate(hi - lo + 1);
                            *base += lo;
                        } else {
                            slots.clear();
                        }
                    }
                    Index::Hash(map) => map.retain(|entry| {
                        if let Some(id) = entry.0.checked_sub(n) {
                            entry.0 = id;
                            true
                        } else {
                            false
                        }
                    }),
                }
                let null_group = match &mut self.null_group {
                    Some(v) if *v >= n => {
                        *v -= n;
                        None
                    }
                    Some(_) => self.null_group.take(),
                    None => None,
                };
                let mut split = self.values.split_off(n);
                std::mem::swap(&mut self.values, &mut split);
                build_primitive(split, null_group)
            }
        };

        Ok(vec![Arc::new(array.with_data_type(self.data_type.clone()))])
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.values.clear();
        self.values.shrink_to(num_rows);
        self.null_group = None;
        match &mut self.index {
            Index::Direct { slots, .. } => {
                slots.clear();
                slots.shrink_to(num_rows);
            }
            Index::Hash(map) => {
                map.clear();
                map.shrink_to(num_rows, |_| 0);
            }
        }
    }
}

#[cfg(test)]
#[path = "tests/primitive.rs"]
mod tests;

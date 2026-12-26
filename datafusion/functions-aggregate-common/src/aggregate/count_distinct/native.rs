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

//! Specialized implementation of `COUNT DISTINCT` for "Native" arrays such as
//! [`Int64Array`] and [`Float64Array`]
//!
//! [`Int64Array`]: arrow::array::Int64Array
//! [`Float64Array`]: arrow::array::Float64Array
use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;
use std::mem::size_of_val;
use std::sync::Arc;

use ahash::RandomState;
use arrow::array::{Array, ArrayRef};
use arrow::array::PrimitiveArray;
use arrow::array::types::ArrowPrimitiveType;
use arrow::datatypes::{ArrowNativeType, DataType};

use datafusion_common::ScalarValue;
use datafusion_common::cast::{as_list_array, as_primitive_array};
use datafusion_common::utils::SingleRowListArrayBuilder;
use datafusion_common::utils::memory::estimate_memory_size;
use datafusion_expr_common::accumulator::Accumulator;

use crate::utils::GenericDistinctBuffer;

#[derive(Debug)]
enum PrimitiveValues<V> {
    Hash(HashSet<V, RandomState>),
    // The first word index and its successors, in sign-biased order.
    Bits { base: usize, words: Vec<u64> },
}

#[derive(Debug)]
pub struct PrimitiveDistinctCountAccumulator<T>
where
    T: ArrowPrimitiveType + Send,
    T::Native: Eq + Hash,
{
    values: PrimitiveValues<T::Native>,
    data_type: DataType,
}

impl<T> PrimitiveDistinctCountAccumulator<T>
where
    T: ArrowPrimitiveType + Send,
    T::Native: Eq + Hash,
{
    pub fn new(data_type: &DataType) -> Self {
        Self {
            values: if usize::BITS >= 64 && (data_type.is_integer() || *data_type == DataType::Date32) {
                PrimitiveValues::Bits { base: 0, words: Vec::new() }
            } else {
                PrimitiveValues::Hash(HashSet::default())
            },
            data_type: data_type.clone(),
        }
    }

    fn sign(data_type: &DataType) -> usize {
        match data_type {
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => 0,
            _ => 1usize << (usize::BITS - 1),
        }
    }

    fn keys(base: usize, words: &[u64], sign: usize) -> impl Iterator<Item = T::Native> + '_ {
        words.iter().copied().enumerate().flat_map(move |(i, mut word)| {
            std::iter::from_fn(move || {
                if word == 0 {
                    return None;
                }
                let key = ((base + i) << 6) | word.trailing_zeros() as usize;
                word &= word - 1;
                Some(T::Native::usize_as(key ^ sign))
            })
        })
    }

    fn len(&self) -> usize {
        match &self.values {
            PrimitiveValues::Hash(set) => set.len(),
            PrimitiveValues::Bits { words, .. } => words.iter().map(|v| v.count_ones() as usize).sum(),
        }
    }

    fn insert(&mut self, arr: &PrimitiveArray<T>) {
        let count = arr.len() - arr.null_count();
        if count == 0 {
            return;
        }
        if let PrimitiveValues::Bits { base, words } = &mut self.values {
            // At most 8 KiB. Avoid a second pass on small initial batches,
            // and test for sparse input once per block, outside the min/max loop.
            let sign = Self::sign(&self.data_type);
            let limit = (words.len() + count.min(1024)).min(1024);
            let (mut lo, mut hi) = if words.is_empty() {
                (usize::MAX, 0)
            } else {
                (*base, *base + words.len() - 1)
            };
            if !words.is_empty() || count >= 64 {
                let key = |v: T::Native| v.as_usize() ^ sign;
                const BLOCK: usize = 64;
                if arr.null_count() == 0 {
                    for block in arr.values().chunks(BLOCK) {
                        for &value in block {
                            let index = key(value) >> 6;
                            lo = lo.min(index);
                            hi = hi.max(index);
                        }
                        if hi - lo >= limit {
                            break;
                        }
                    }
                } else {
                    for (i, block) in arr.values().chunks(BLOCK).enumerate() {
                        for (j, &value) in block.iter().enumerate() {
                            if arr.is_valid(i * BLOCK + j) {
                                let index = key(value) >> 6;
                                lo = lo.min(index);
                                hi = hi.max(index);
                            }
                        }
                        if lo <= hi && hi - lo >= limit {
                            break;
                        }
                    }
                }
                if hi - lo < limit {
                    let len = hi - lo + 1;
                    if len > words.len() {
                        words.reserve_exact(len - words.len());
                        words.resize(len, 0);
                        if lo < *base {
                            words.rotate_right(*base - lo);
                        }
                        *base = lo;
                    }
                    let insert = |value| {
                        let k = key(value);
                        words[(k >> 6) - lo] |= 1u64 << (k & 63);
                    };
                    if arr.null_count() == 0 {
                        arr.values().iter().copied().for_each(insert);
                    } else {
                        arr.iter().flatten().for_each(insert);
                    }
                    return;
                }
            }
            let mut set = HashSet::<T::Native, RandomState>::default();
            set.extend(Self::keys(*base, words, sign));
            self.values = PrimitiveValues::Hash(set);
        }
        if let PrimitiveValues::Hash(set) = &mut self.values {
            let insert = |value| {
                set.insert(value);
            };
            if arr.null_count() == 0 {
                arr.values().iter().copied().for_each(insert);
            } else {
                arr.iter().flatten().for_each(insert);
            }
        }
    }
}

impl<T> Accumulator for PrimitiveDistinctCountAccumulator<T>
where
    T: ArrowPrimitiveType + Send + Debug,
    T::Native: Eq + Hash,
{
    fn state(&mut self) -> datafusion_common::Result<Vec<ScalarValue>> {
        let array = match &self.values {
            PrimitiveValues::Bits { base, words } => {
                let mut values = Vec::<T::Native>::with_capacity(self.len());
                values.extend(Self::keys(*base, words, Self::sign(&self.data_type)));
                PrimitiveArray::<T>::new(values.into(), None)
            }
            PrimitiveValues::Hash(set) => PrimitiveArray::<T>::from_iter_values(set.iter().copied()),
        };
        let arr = Arc::new(array.with_data_type(self.data_type.clone()));
        Ok(vec![
            SingleRowListArrayBuilder::new(arr).build_list_scalar(),
        ])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> datafusion_common::Result<()> {
        if values.is_empty() {
            return Ok(());
        }

        let arr = as_primitive_array::<T>(&values[0])?;
        self.insert(arr);
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> datafusion_common::Result<()> {
        if states.is_empty() {
            return Ok(());
        }
        assert_eq!(
            states.len(),
            1,
            "count_distinct states must be single array"
        );

        let arr = as_list_array(&states[0])?;
        arr.iter().try_for_each(|maybe_list| {
            if let Some(list) = maybe_list {
                let list = as_primitive_array::<T>(&list)?;
                if let PrimitiveValues::Hash(set) = &mut self.values
                    && list.null_count() == 0
                {
                    set.extend(list.values());
                } else {
                    self.insert(list);
                }
            };
            Ok(())
        })
    }

    fn evaluate(&mut self) -> datafusion_common::Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.len() as i64)))
    }

    fn size(&self) -> usize {
        match &self.values {
            PrimitiveValues::Bits { words, .. } => size_of_val(self) + words.capacity() * size_of::<u64>(),
            PrimitiveValues::Hash(set) => {
                estimate_memory_size::<T::Native>(set.len(), size_of_val(self) + size_of_val(set)).unwrap()
            }
        }
    }
}

#[derive(Debug)]
pub struct FloatDistinctCountAccumulator<T: ArrowPrimitiveType> {
    values: GenericDistinctBuffer<T>,
}

impl<T: ArrowPrimitiveType> FloatDistinctCountAccumulator<T> {
    pub fn new() -> Self {
        Self {
            values: GenericDistinctBuffer::new(T::DATA_TYPE),
        }
    }
}

impl<T: ArrowPrimitiveType> Default for FloatDistinctCountAccumulator<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ArrowPrimitiveType + Debug> Accumulator for FloatDistinctCountAccumulator<T> {
    fn state(&mut self) -> datafusion_common::Result<Vec<ScalarValue>> {
        self.values.state()
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> datafusion_common::Result<()> {
        self.values.update_batch(values)
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> datafusion_common::Result<()> {
        self.values.merge_batch(states)
    }

    fn evaluate(&mut self) -> datafusion_common::Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.values.values.len() as i64)))
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.values.size()
    }
}

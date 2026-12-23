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

//! Direct lookup for repeated short tuples. Only the wrapped table owns groups.

use super::GroupValues;
use arrow::array::{ArrayRef, AsArray};
use arrow::datatypes::{
    DataType, Date32Type, Date64Type, Int8Type, Int16Type, Int32Type, Int64Type, Schema,
    UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use datafusion_common::Result;
use datafusion_expr::EmitTo;
use std::mem::size_of;

// One 4 KiB page, with room in L1 for column inputs and the packing tile.
const SLOTS: usize = 256;
const MAX_GROUPS: usize = SLOTS / 2;
const TILE: usize = 256;
// Allow the initial fill and two more batches introducing new groups.
// A fourth consecutive full intern retires the cache for this table.
const MISS_LIMIT: u8 = 4;

#[derive(Clone, Copy, Default)]
struct Entry {
    payload: u64,
    shape: u32,
    // Zero is a vacant slot. Only tables with at most MAX_GROUPS groups are cached.
    id_plus_one: u32,
}

type Slots = [Entry; SLOTS];

#[inline]
pub(super) fn slot(payload: u64, shape: u32) -> usize {
    let key = payload ^ (u64::from(shape) << 32);
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SLOTS.ilog2())) as usize
}

// No individual removals: an empty slot ends the chain. At most one entry
// per original group is resident, so at least half the slots are always empty.
#[inline]
fn probe(slots: &Slots, payload: u64, shape: u32) -> usize {
    let mut index = slot(payload, shape);
    loop {
        let entry = &slots[index];
        if entry.id_plus_one == 0 || (entry.payload == payload && entry.shape == shape) {
            return index;
        }
        index = (index + 1) & (SLOTS - 1);
    }
}

// One nibble per column. Codes 0..=8 are exact lengths, 9 is NULL.
// The schema is fixed for the lifetime of GroupValues.
pub(super) fn supported(schema: &Schema) -> bool {
    if !(2..=8).contains(&schema.fields.len()) {
        return false;
    }
    let mut minimum = 0;
    for field in schema.fields().iter() {
        let width = match field.data_type() {
            DataType::Binary
            | DataType::Utf8
            | DataType::BinaryView
            | DataType::Utf8View => 0,
            DataType::FixedSizeBinary(n) if *n >= 0 => *n as usize,
            DataType::Int8 | DataType::UInt8 => 1,
            DataType::Int16 | DataType::UInt16 => 2,
            DataType::Int32 | DataType::UInt32 | DataType::Date32 => 4,
            DataType::Int64 | DataType::UInt64 | DataType::Date64 => 8,
            _ => return false,
        };
        if !field.is_nullable() {
            minimum += width;
            if minimum > 8 {
                return false;
            }
        }
    }
    true
}

pub(super) fn wrap<G: GroupValues + 'static>(
    inner: G,
    enabled: bool,
) -> Box<dyn GroupValues> {
    if enabled {
        Box::new(ShortGroups {
            inner,
            slots: None,
            misses: 0,
        })
    } else {
        Box::new(inner)
    }
}

struct ShortGroups<G> {
    inner: G,
    slots: Option<Box<Slots>>,
    misses: u8,
}

impl<G: GroupValues> GroupValues for ShortGroups<G> {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        if self.misses == MISS_LIMIT {
            return self.inner.intern(cols, groups);
        }
        let rows = cols[0].len();
        if rows == 0 {
            return self.inner.intern(cols, groups);
        }
        if let Some(slots) = &self.slots {
            groups.clear();
            groups.reserve(rows);
            if visit(cols, |_, payload, shape, fits| {
                if !fits {
                    return false;
                }
                let id = slots[probe(slots, payload, shape)].id_plus_one;
                if id == 0 {
                    return false;
                }
                groups.push((id - 1) as usize);
                true
            }) {
                self.misses = 0;
                return Ok(());
            }
        }

        // Both original implementations replace the entire output. Never feed
        // just the missing keys to intern: doing so could change group order.
        self.inner.intern(cols, groups)?;
        self.misses += 1;
        if self.inner.len() > MAX_GROUPS || self.misses == MISS_LIMIT {
            // In particular, a high-cardinality first batch incurs no
            // allocation, packing or probing and goes straight here.
            self.misses = MISS_LIMIT;
            self.slots = None;
            return Ok(());
        }
        let slots = self
            .slots
            .get_or_insert_with(|| Box::new([Entry::default(); SLOTS]));
        visit(cols, |row, payload, shape, fits| {
            if fits {
                let index = probe(slots, payload, shape);
                if slots[index].id_plus_one == 0 {
                    slots[index] = Entry {
                        payload,
                        shape,
                        id_plus_one: groups[row] as u32 + 1,
                    };
                }
            }
            true
        });
        Ok(())
    }

    fn size(&self) -> usize {
        self.inner.size() + self.slots.as_ref().map_or(0, |_| size_of::<Slots>())
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        self.slots = None;
        self.inner.emit(emit_to)
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.slots = None;
        self.inner.clear_shrink(num_rows);
    }
}

// Fixed stack scratch, independent of batch size. Keep packing column-wise;
// no type dispatch or Arrow value access in the lookup loop.
fn visit(cols: &[ArrayRef], mut f: impl FnMut(usize, u64, u32, bool) -> bool) -> bool {
    let rows = cols[0].len();
    for start in (0..rows).step_by(TILE) {
        let n = (rows - start).min(TILE);
        let mut tile = Packed {
            payload: [0; TILE],
            shape: [0; TILE],
            used: [0; TILE],
        };
        for col in cols {
            tile.append(col, start, n);
        }
        for i in 0..n {
            if !f(start + i, tile.payload[i], tile.shape[i], tile.used[i] <= 8) {
                return false;
            }
        }
    }
    true
}

struct Packed {
    payload: [u64; TILE],
    shape: [u32; TILE],
    used: [u8; TILE],
}

impl Packed {
    fn append(&mut self, col: &ArrayRef, start: usize, n: usize) {
        macro_rules! primitive {
            ($t:ty, $unsigned:ty) => {{
                let values = &col.as_primitive::<$t>().values()[start..start + n];
                self.pack(col, start, n, |i| {
                    (
                        u64::from(values[i] as $unsigned),
                        size_of::<$unsigned>() as u8,
                    )
                });
            }};
        }
        match col.data_type() {
            DataType::Int8 => primitive!(Int8Type, u8),
            DataType::Int16 => primitive!(Int16Type, u16),
            DataType::Int32 => primitive!(Int32Type, u32),
            DataType::Int64 => primitive!(Int64Type, u64),
            DataType::UInt8 => primitive!(UInt8Type, u8),
            DataType::UInt16 => primitive!(UInt16Type, u16),
            DataType::UInt32 => primitive!(UInt32Type, u32),
            DataType::UInt64 => primitive!(UInt64Type, u64),
            DataType::Date32 => primitive!(Date32Type, u32),
            DataType::Date64 => primitive!(Date64Type, u64),
            DataType::BinaryView | DataType::Utf8View => {
                let views = match col.data_type() {
                    DataType::BinaryView => col.as_binary_view().views(),
                    _ => col.as_string_view().views(),
                };
                let views = &views[start..start + n];
                self.pack(col, start, n, |i| {
                    // Arrow inline views are zero-padded after the low
                    // length word. Indirect views always exceed eight bytes.
                    let view = views[i];
                    ((view >> 32) as u64, (view as u32).min(9) as u8)
                });
            }
            DataType::Binary => {
                let values = col.as_binary::<i32>();
                self.pack(col, start, n, |i| bytes(values.value(start + i)));
            }
            DataType::Utf8 => {
                let values = col.as_string::<i32>();
                self.pack(col, start, n, |i| bytes(values.value(start + i).as_bytes()));
            }
            DataType::FixedSizeBinary(_) => {
                let values = col.as_fixed_size_binary();
                self.pack(col, start, n, |i| bytes(values.value(start + i)));
            }
            _ => unreachable!("short group schema checked by factory"),
        }
    }

    #[inline]
    fn pack(
        &mut self,
        col: &ArrayRef,
        start: usize,
        n: usize,
        read: impl Fn(usize) -> (u64, u8),
    ) {
        if col.null_count() == 0 {
            for i in 0..n {
                let (value, width) = read(i);
                self.push(i, value, width);
            }
        } else {
            for i in 0..n {
                if col.is_null(start + i) {
                    self.shape[i] = (self.shape[i] << 4) | 9;
                } else {
                    let (value, width) = read(i);
                    self.push(i, value, width);
                }
            }
        }
    }

    #[inline]
    fn push(&mut self, i: usize, value: u64, width: u8) {
        // Width is capped at nine. Overflowing tuples are never looked up
        // or inserted. A full eight-byte shift on a valid tuple shifts zero.
        self.payload[i] = self.payload[i].wrapping_shl(u32::from(width) * 8) | value;
        self.shape[i] = (self.shape[i] << 4) | u32::from(width);
        self.used[i] += width;
    }
}

#[inline]
fn bytes(value: &[u8]) -> (u64, u8) {
    if value.len() > 8 {
        return (0, 9);
    }
    let mut word = [0; 8];
    word[..value.len()].copy_from_slice(value);
    (u64::from_le_bytes(word), value.len() as u8)
}

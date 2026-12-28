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
use arrow::array::Int64Array;

#[test]
fn null_group_uses_one_rank_in_either_direction() -> Result<()> {
    for input in [[1, 2], [2, 1]] {
        let keys = Arc::new(Int64Array::from(input.to_vec())) as ArrayRef;
        for (limit, first, expected) in [
            (1, true, vec![None]),
            (2, true, vec![None, Some(input[0])]),
            (2, false, vec![Some(input[0]), Some(input[1])]),
            (3, false, vec![Some(input[0]), Some(input[1]), None]),
        ] {
            assert_eq!(
                include_null(&keys, limit, first)?.as_ref(),
                &Int64Array::from(expected)
            );
        }
        assert_eq!(include_null(&keys.slice(0, 0), 1, false)?.null_count(), 1);
    }
    Ok(())
}

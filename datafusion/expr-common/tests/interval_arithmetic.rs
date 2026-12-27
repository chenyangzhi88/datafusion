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

use datafusion_common::{Result, ScalarValue};
use datafusion_expr_common::interval_arithmetic::{Interval, cardinality_ratio};

#[test]
fn full_integer_domain_does_not_wrap_cardinality() -> Result<()> {
    for (min, max) in [
        (
            ScalarValue::UInt64(Some(0)),
            ScalarValue::UInt64(Some(u64::MAX)),
        ),
        (
            ScalarValue::Int64(Some(i64::MIN)),
            ScalarValue::Int64(Some(i64::MAX)),
        ),
    ] {
        let full = Interval::try_new(min.clone(), max.clone())?;
        assert_eq!(full.cardinality(), None);
        for edge in [min, max] {
            let point = Interval::try_new(edge.clone(), edge)?;
            assert_eq!(point.cardinality(), Some(1));
            assert_eq!(cardinality_ratio(&full, &point), 1.0);
        }
    }
    Ok(())
}

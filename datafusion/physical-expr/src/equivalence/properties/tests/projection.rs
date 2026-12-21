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

use super::super::dependency::{Dependencies, DependencyMap};
use super::super::projection::{ProjectionProperties, orderings};
use crate::equivalence::ProjectionMapping;
use crate::expressions::{Column, Literal};
use crate::{PhysicalExpr, PhysicalSortExpr};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::sort_properties::{ExprProperties, SortProperties};

fn schema(child: DataType) -> SchemaRef {
    let row = DataType::Struct(vec![Field::new("v", child, true)].into());
    Arc::new(Schema::new(vec![
        Field::new("a", row.clone(), false),
        Field::new("b", row, true),
        Field::new("n", DataType::Int64, true),
    ]))
}

fn column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, index))
}

fn shares_array(a: &ExprProperties, b: &ExprProperties) -> bool {
    let (ScalarValue::Struct(a), ScalarValue::Struct(b)) =
        (a.range.lower(), b.range.lower())
    else {
        panic!("expected Struct bounds");
    };
    Arc::ptr_eq(a, b)
}

#[test]
fn struct_range_is_shared_but_order_uses_current_dependencies() -> Result<()> {
    let input = schema(DataType::Int64);
    let mut properties = ProjectionProperties::new(&input);
    let a = column("a", 0);
    let plain = properties.for_expr(&a, &Dependencies::default())?;
    assert_eq!(plain.sort_properties, SortProperties::Unordered);
    assert!(plain.range.is_unbounded());
    for dependency in [
        PhysicalSortExpr::new_default(Arc::clone(&a))
            .desc()
            .nulls_last(),
        PhysicalSortExpr::new_default(Arc::clone(&a))
            .asc()
            .nulls_first(),
    ] {
        let expected = SortProperties::Ordered(dependency.options);
        let ordered = properties.for_expr(&a, &Dependencies::new([dependency]))?;
        assert_eq!(ordered.sort_properties, expected);
        assert!(shares_array(&plain, &ordered));
    }
    Ok(())
}

#[test]
fn only_the_last_struct_column_in_this_projection_is_retained() -> Result<()> {
    let input = schema(DataType::Utf8);
    let mut properties = ProjectionProperties::new(&input);
    let deps = Dependencies::default();
    let a = column("a", 0);
    let first = properties.for_expr(&a, &deps)?;
    let scalar = properties.for_expr(&column("n", 2), &deps)?;
    assert_eq!(scalar.range.data_type(), DataType::Int64);
    assert!(shares_array(&first, &properties.for_expr(&a, &deps)?));
    let second = properties.for_expr(&column("b", 1), &deps)?;
    assert!(!shares_array(&first, &second));
    let again = properties.for_expr(&a, &deps)?;
    assert!(!shares_array(&first, &again));
    let fresh = ProjectionProperties::new(&input).for_expr(&a, &deps)?;
    assert!(!shares_array(&again, &fresh));
    let other = schema(DataType::Boolean);
    let changed = ProjectionProperties::new(&other).for_expr(&a, &deps)?;
    assert_eq!(&changed.range.data_type(), other.field(0).data_type());
    assert!(properties.for_expr(&column("invalid", 3), &deps).is_err());
    Ok(())
}

#[test]
fn literal_properties_and_projected_sort_options_are_preserved() -> Result<()> {
    let input = schema(DataType::Int64);
    let literal: Arc<dyn PhysicalExpr> =
        Arc::new(Literal::new(ScalarValue::Int64(Some(7))));
    let props =
        ProjectionProperties::new(&input).for_expr(&literal, &Dependencies::default())?;
    assert_eq!(props.sort_properties, SortProperties::Singleton);
    assert_eq!(props.range.lower(), &ScalarValue::Int64(Some(7)));
    let mapping = ProjectionMapping::from_indices(&[0], &input)?;
    let sort = PhysicalSortExpr::new_default(column("a", 0))
        .desc()
        .nulls_last();
    let mut dependencies = DependencyMap::default();
    dependencies.insert(sort.clone(), Some(sort.clone()), None);
    let projected = orderings(&mapping, &dependencies, &input);
    assert!(!projected.is_empty());
    assert!(projected.iter().all(|order| order.first() == &sort));
    Ok(())
}

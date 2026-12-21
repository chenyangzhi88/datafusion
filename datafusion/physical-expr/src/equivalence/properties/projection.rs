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

use super::dependency::{
    Dependencies, DependencyMap, construct_prefix_orderings,
    generate_dependency_orderings, referred_dependencies,
};
use crate::equivalence::ProjectionMapping;
use crate::expressions::{Column, Literal};
use crate::{LexOrdering, PhysicalExpr, PhysicalSortExpr};

use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::Result;
use datafusion_expr::interval_arithmetic::Interval;
use datafusion_expr::sort_properties::{ExprProperties, SortProperties};

pub(super) fn orderings(
    mapping: &ProjectionMapping,
    dependency_map: &DependencyMap,
    schema: &SchemaRef,
) -> Vec<LexOrdering> {
    let mut properties = ProjectionProperties::new(schema);
    let mut orderings = Vec::new();
    for (source, targets) in mapping.iter() {
        for deps in referred_dependencies(dependency_map, source) {
            let Ok(ExprProperties {
                sort_properties: SortProperties::Ordered(options),
                ..
            }) = properties.for_expr(source, &deps)
            else {
                continue;
            };
            let prefixes = generate_dependency_orderings(&deps, dependency_map);
            for (target, _) in targets.iter() {
                let sort_expr = PhysicalSortExpr::new(Arc::clone(target), options);
                if prefixes.is_empty() {
                    orderings.push([sort_expr].into());
                } else {
                    for prefix in &prefixes {
                        let mut ordering = prefix.clone();
                        ordering.push(sort_expr.clone());
                        orderings.push(ordering);
                    }
                }
            }
        }
    }

    // Add valid projected orderings. For example, if existing ordering is
    // `a + b` and projection is `[a -> a_new, b -> b_new]`, we need to
    // preserve `a_new + b_new` as ordered. Please note that `a_new` and
    // `b_new` themselves need not be ordered. Such dependencies cannot be
    // deduced via the pass above.
    let projected_orderings = dependency_map.iter().flat_map(|(sort_expr, node)| {
        let mut prefixes = construct_prefix_orderings(sort_expr, dependency_map);
        if prefixes.is_empty() {
            // If prefix is empty, there is no dependency. Insert
            // empty ordering:
            if let Some(target) = &node.target {
                prefixes.push([target.clone()].into());
            }
        } else {
            // Append current ordering on top its dependencies:
            for ordering in prefixes.iter_mut() {
                if let Some(target) = &node.target {
                    ordering.push(target.clone());
                }
            }
        }
        prefixes
    });

    orderings.extend(projected_orderings);
    orderings
}

/// All expressions in one projection refer to the same immutable input schema.
pub(super) struct ProjectionProperties<'a> {
    schema: &'a SchemaRef,
    last_struct: Option<(usize, Interval)>,
}

impl<'a> ProjectionProperties<'a> {
    pub(super) fn new(schema: &'a SchemaRef) -> Self {
        Self {
            schema,
            last_struct: None,
        }
    }

    fn column_range(&mut self, column: &Column) -> Result<Interval> {
        if let Some((index, range)) = &self.last_struct
            && column.index() == *index
        {
            return Ok(range.clone());
        }
        let data_type = column.data_type(self.schema)?;
        let range = Interval::make_unbounded(&data_type)?;
        // Sibling field projections revisit the same Struct column. Its typed
        // null owns an array for every child, shared by cloning the interval.
        if matches!(data_type, DataType::Struct(_)) {
            self.last_struct = Some((column.index(), range.clone()));
        }
        Ok(range)
    }

    pub(super) fn for_expr(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        dependencies: &Dependencies,
    ) -> Result<ExprProperties> {
        // Ordering depends on this set of dependencies even on a range hit.
        let order = dependencies.iter().find(|&order| expr.eq(&order.expr));
        let column = expr.as_any().downcast_ref::<Column>();
        if order.is_some() || column.is_some() {
            let range = match column {
                Some(column) => self.column_range(column)?,
                None => Interval::make_unbounded(&expr.data_type(self.schema)?)?,
            };
            Ok(ExprProperties {
                sort_properties: order.map_or(SortProperties::Unordered, |order| {
                    SortProperties::Ordered(order.options)
                }),
                range,
                preserves_lex_ordering: false,
            })
        } else if let Some(literal) = expr.as_any().downcast_ref::<Literal>() {
            Ok(ExprProperties {
                sort_properties: SortProperties::Singleton,
                range: literal.value().into(),
                preserves_lex_ordering: true,
            })
        } else {
            let children = expr
                .children()
                .iter()
                .map(|child| self.for_expr(child, dependencies))
                .collect::<Result<Vec<_>>>()?;
            expr.get_properties(&children)
        }
    }
}

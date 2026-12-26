use super::TopK;
use arrow::array::{Array, ArrayRef, BooleanArray, make_comparator};
use arrow::datatypes::DataType;
use datafusion_common::Result;
use datafusion_physical_expr::expressions::Column;

impl TopK {
    /// Only a unary kernel on a materialized value may opt in. Other
    /// sort keys must be columns: filtering cannot suppress diagnostics.
    pub(super) fn binary_candidates(
        &self, batch: &arrow::record_batch::RecordBatch,
    ) -> Result<Option<(arrow::record_batch::RecordBatch, super::MemoryReservation)>> {
        use datafusion_expr::ScalarExecutionRole;
        use datafusion_physical_expr::ScalarFunctionExpr;
        let first = &self.expr[0];
        let Some(call) = first.expr.as_any().downcast_ref::<ScalarFunctionExpr>() else {
            return Ok(None);
        };
        if call.return_type() != &DataType::Binary
            || self.expr.iter().skip(1).any(|key| !key.expr.as_any().is::<Column>())
        {
            return Ok(None);
        }
        // The shared bound can tighten while we scan. The previous
        // snapshot is still a necessary condition. Never hold the lock
        // across evaluation, allocation or cancellation checks.
        let Some(literal) = self.filter.read().first_binary.clone() else { return Ok(None) };
        let super::ScalarValue::Binary(threshold) = literal.value() else { return Ok(None) };
        let [arg] = call.args() else { return Ok(None) };
        let source = if let Some(identity) = arg.as_any().downcast_ref::<ScalarFunctionExpr>() {
            let [child] = identity.args() else { return Ok(None) };
            if identity.fun().inner().execution_role(1) != ScalarExecutionRole::ValuePassthrough {
                return Ok(None);
            }
            child
        } else {
            arg
        };
        let Some(column) = source.as_any().downcast_ref::<Column>() else { return Ok(None) };
        let Some(input) = batch.columns().get(column.index()) else { return Ok(None) };
        let field = arg.return_field(batch.schema_ref())?;
        if input.data_type() != field.data_type() {
            return Ok(None);
        }
        let scratch = self.reservation.new_empty();
        let rows = batch.num_rows();
        if scratch.try_grow(rows.div_ceil(8).saturating_add(64)).is_err() {
            return Ok(None);
        }
        let Some(mask) = call.fun().inner().topk_candidates(
            input, &field, threshold.as_deref(), first.options, call.config_options(),
        )? else { return Ok(None) };
        if mask.len() != rows || mask.null_count() != 0 {
            return datafusion_common::internal_err!("Invalid TopK candidate mask");
        }
        let count = mask.true_count();
        if count == rows {
            return Ok(None);
        }
        if count == 0 {
            return Ok(Some((batch.slice(0, 0), scratch)));
        }
        // Charge the filtered payload and selection indices until the
        // ordinary heap takes ownership. No budget means ordinary TopK.
        let bound = super::get_record_batch_memory_size(batch)
            .saturating_add(rows.saturating_mul(size_of::<usize>()));
        if scratch.try_grow(bound).is_err() {
            return Ok(None);
        }
        let selected = arrow::compute::filter_record_batch(batch, &mask)?;
        Ok(Some((selected, scratch)))
    }

    // Only physical keys already in the comparison domain. In particular,
    // never substitute source text for a collated binary weight.
    pub(super) fn direct_text_key(&self, keys: &[ArrayRef], rows: usize) -> Option<usize> {
        if self.heap.k == 0 || self.heap.k > rows / 8 {
            return None;
        }
        let text = |key: &ArrayRef| matches!(key.data_type(), DataType::Utf8 | DataType::LargeUtf8
            | DataType::Binary | DataType::LargeBinary | DataType::Utf8View | DataType::BinaryView);
        match keys {
            [key] if text(key) => {}
            // Only the initial batch lacks the normal lexicographic bound.
            // A direct, fixed first key can reject rows before text encoding.
            [first, rest @ ..] if !rest.is_empty() && self.heap.inner.is_empty()
                && matches!(first.data_type(),
                    DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
                    | DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64
                    | DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _))
                && rest.iter().all(text)
                && self.expr.iter().skip(1).all(|key| key.expr.as_any().is::<Column>()) => {}
            _ => return None,
        }
        self.expr[0].expr.as_any().downcast_ref::<Column>().map(Column::index)
    }

    // Bound the additional mask, selection indices and filtered keys.
    // If the pool declines, encode the original batch.
    pub(super) fn reserve_prefix_filter(
        &self, keys: &[ArrayRef], rows: usize,
    ) -> Option<super::MemoryReservation> {
        let scratch = self.reservation.new_empty();
        let bytes = rows.saturating_mul(size_of::<usize>())
            .saturating_add(rows.div_ceil(8)).saturating_add(64);
        let bound = keys.iter().fold(bytes, |n, key| {
            n.saturating_add(key.get_array_memory_size())
        });
        scratch.try_grow(bound).ok()?;
        Some(scratch)
    }

    // Before the first shared threshold exists, the worst of the first K
    // rows is a conservative bound. Ties can still win on a later key.
    // A single-key tie keeps the original first occurrence.
    pub(super) fn initial_text_candidates(&self, key: &ArrayRef) -> Result<BooleanArray> {
        let compare = make_comparator(key.as_ref(), key.as_ref(), self.expr[0].options)?;
        let k = self.heap.k;
        let worst = (0..k).max_by(|&a, &b| compare(a, b)).unwrap();
        Ok(BooleanArray::from_iter((0..key.len()).map(|i| {
            Some(i < k || match compare(i, worst) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => self.expr.len() > 1,
                std::cmp::Ordering::Greater => false,
            })
        })))
    }
}

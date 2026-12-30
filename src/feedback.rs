use crate::{
    index::{Index, prepare_keys, prepare_vector},
    model::*,
};
use ahash::{AHashMap, AHashSet};

impl Index {
    /// Rocchio-style vector adjustment with an optional shared-clue expansion.
    /// Resolving only the caller-provided example IDs keeps the work independent
    /// of corpus size. No other requests or prior users contribute to this query.
    pub(crate) fn apply_feedback(&self, q: &mut Query) -> Result<Option<FeedbackInfo>> {
        let Some(mut examples) = q.feedback.take() else {
            return Ok(None);
        };
        let supplied = examples
            .positive
            .len()
            .saturating_add(examples.negative.len());
        if !(1..=64).contains(&supplied) {
            return invalid("feedback requires between 1 and 64 example IDs");
        }
        prepare_keys(&mut examples.positive, false)?;
        prepare_keys(&mut examples.negative, false)?;
        if examples.positive.len() + examples.negative.len() != supplied {
            return invalid("duplicate feedback example ID");
        }
        if examples
            .negative
            .iter()
            .any(|id| examples.positive.binary_search(id).is_ok())
        {
            return invalid("an example cannot be both positive and negative");
        }
        if [examples.positive_weight, examples.negative_weight]
            .iter()
            .any(|w| !(0.0..=8.0).contains(w))
        {
            return invalid("feedback weights must be finite and in 0..=8");
        }
        let hard = crate::filter::Hard::new(self, &q.filter);
        let mut counts = AHashMap::<u32, usize>::new();
        let mut blocked = AHashSet::<u32>::new();
        let mut info = FeedbackInfo::default();
        let mut adjusted = q.vector.take();
        let infer = examples.infer_clues && q.clues.is_empty();
        for (positive, ids, weight) in [
            (true, &examples.positive, examples.positive_weight),
            (false, &examples.negative, -examples.negative_weight),
        ] {
            let mut vectors = Vec::new();
            for key in ids {
                let Some(&row) = self.live.get(key.as_str()) else {
                    return invalid(format!("unknown feedback example: {key}"));
                };
                if !hard.accepts(self.rows[row as usize].as_ref().unwrap()) {
                    return invalid(format!("feedback example outside requested filter: {key}"));
                }
                if infer {
                    for &t in &self.rows[row as usize].as_ref().unwrap().clues {
                        if positive {
                            *counts.entry(t).or_default() += 1
                        } else {
                            blocked.insert(t);
                        }
                    }
                }
                if let Some(v) = self.vectors.get(row) {
                    vectors.push(v)
                }
            }
            if vectors.is_empty() || weight == 0.0 {
                continue;
            }
            if positive {
                info.positive_vectors = vectors.len()
            } else {
                if adjusted.is_none() {
                    return invalid("negative vectors require a query or positive vector");
                }
                info.negative_vectors = vectors.len();
            }
            let scale = weight / vectors.len() as f32;
            let target = adjusted.get_or_insert_with(|| vec![0.0; self.dim]);
            for v in vectors {
                for (a, &b) in target.iter_mut().zip(v) {
                    *a += b * scale
                }
            }
        }
        if examples.exclude_examples {
            // The caller's exclusions already passed Filter::prepare. The
            // separate feedback allowance must not consume that input budget.
            q.filter
                .exclude_ids
                .extend(examples.positive.iter().chain(&examples.negative).cloned());
            q.filter.exclude_ids.sort_unstable();
            q.filter.exclude_ids.dedup();
        }
        if infer {
            let threshold = examples.positive.len().div_ceil(2);
            let mut candidates: Vec<_> = counts
                .into_iter()
                .filter(|(id, n)| *n >= threshold && !blocked.contains(id))
                .collect();
            candidates.sort_unstable_by_key(|&(id, n)| {
                (std::cmp::Reverse(n), self.clues.posting(id).len(), id)
            });
            info.inferred_clues = candidates
                .into_iter()
                .take(8)
                .map(|(id, _)| self.clues.name(id).to_owned())
                .collect();
            q.clues.clone_from(&info.inferred_clues);
        }
        if info.positive_vectors + info.negative_vectors > 0 {
            prepare_vector(adjusted.as_mut().unwrap(), self.dim)?;
        } else if info.inferred_clues.is_empty() {
            return invalid("examples yield no usable vectors or clues");
        }
        q.vector = adjusted;
        Ok(Some(info))
    }
}

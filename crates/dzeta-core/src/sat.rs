//! Query→SAT projection and walk statistics (reference `src/sat.h`).
//!
//! Unused by `Field`, but part of the public core and exercised by the
//! reference tests, so it is ported as-is.

use crate::hash::{splitmix64, stable_hash};
use crate::rng::Mt19937_64;
use crate::tokens::tokenize_query;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SatClause {
    pub literals: Vec<i32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SatProblem {
    pub variable_count: usize,
    pub clauses: Vec<SatClause>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComplexitySpectrum {
    pub walk_times: Vec<usize>,
    pub mean_unsatisfied: f64,
    pub temperature_hint: f64,
}

impl Default for ComplexitySpectrum {
    fn default() -> Self {
        ComplexitySpectrum {
            walk_times: Vec::new(),
            mean_unsatisfied: 0.0,
            temperature_hint: 0.05,
        }
    }
}

/// Deterministic clause set derived from the query tokens.
pub fn sat_from_query(query: &str) -> SatProblem {
    let tokens = tokenize_query(query);
    let mut problem = SatProblem {
        variable_count: (tokens.len() * 2).clamp(1, 64),
        clauses: Vec::with_capacity(tokens.len() * 2),
    };

    for (i, token) in tokens.iter().enumerate() {
        let mut seed = stable_hash(token) ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut clause = SatClause {
            literals: Vec::with_capacity(3),
        };
        let literal_count = 2 + (splitmix64(&mut seed) % 2) as usize;
        for _ in 0..literal_count {
            let raw = splitmix64(&mut seed);
            let variable = ((raw % problem.variable_count as u64) + 1) as i32;
            let negated = ((raw >> 9) & 1) != 0;
            clause.literals.push(if negated { -variable } else { variable });
        }
        problem.clauses.push(clause);
    }

    for pair in tokens.windows(2) {
        let left = ((stable_hash(&pair[0]) % problem.variable_count as u64) + 1) as i32;
        let right = ((stable_hash(&pair[1]) % problem.variable_count as u64) + 1) as i32;
        problem.clauses.push(SatClause {
            literals: vec![left, -right],
        });
    }
    problem
}

pub fn clause_satisfied(clause: &SatClause, assignment: &[bool]) -> bool {
    for &literal in &clause.literals {
        let variable = (literal.unsigned_abs() as usize).saturating_sub(1);
        let value = variable < assignment.len() && assignment[variable];
        if (literal > 0 && value) || (literal < 0 && !value) {
            return true;
        }
    }
    false
}

pub fn unsatisfied_count(problem: &SatProblem, assignment: &[bool]) -> usize {
    problem
        .clauses
        .iter()
        .filter(|clause| !clause_satisfied(clause, assignment))
        .count()
}

/// Random-walk complexity probe (WalkSAT-flavoured, exactly as the reference).
pub fn complexity_spectrum(
    problem: &SatProblem,
    walkers: usize,
    max_steps: usize,
    seed: u64,
) -> ComplexitySpectrum {
    let mut spectrum = ComplexitySpectrum {
        walk_times: Vec::with_capacity(walkers),
        ..ComplexitySpectrum::default()
    };
    let mut rng = Mt19937_64::new(seed);
    let mut total_unsatisfied = 0.0f64;

    for _ in 0..walkers {
        let mut assignment = vec![false; problem.variable_count];
        for bit in assignment.iter_mut() {
            *bit = (rng.next_u64() & 1) != 0;
        }
        let mut best = unsatisfied_count(problem, &assignment);
        let mut elapsed = 0usize;
        while elapsed < max_steps && best != 0 {
            let variable = (rng.next_u64() % problem.variable_count.max(1) as u64) as usize;
            assignment[variable] = !assignment[variable];
            let candidate = unsatisfied_count(problem, &assignment);
            if candidate <= best || rng.next_u64() % 7 == 0 {
                best = candidate;
            } else {
                assignment[variable] = !assignment[variable];
            }
            elapsed += 1;
        }
        spectrum.walk_times.push(elapsed);
        total_unsatisfied += best as f64;
    }

    spectrum.mean_unsatisfied = if walkers == 0 {
        0.0
    } else {
        total_unsatisfied / walkers as f64
    };
    let clause_scale = if problem.clauses.is_empty() {
        0.0
    } else {
        spectrum.mean_unsatisfied / problem.clauses.len() as f64
    };
    spectrum.temperature_hint =
        0.02 + 0.30 * clause_scale + 0.002 * problem.variable_count as f64;
    spectrum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sat_problem_is_deterministic() {
        let a = sat_from_query("red apple grows");
        let b = sat_from_query("red apple grows");
        assert_eq!(a, b);
        assert_eq!(a.variable_count, 6);
        assert_eq!(a.clauses.len(), 3 + 2);
    }

    #[test]
    fn all_true_assignment_satisfies_positive_literals() {
        let clause = SatClause {
            literals: vec![1, -2],
        };
        assert!(clause_satisfied(&clause, &[true, false]));
        assert!(!clause_satisfied(&clause, &[false, true]));
    }

    #[test]
    fn spectrum_is_reproducible() {
        let problem = sat_from_query("silver robot learns safe local tools");
        let a = complexity_spectrum(&problem, 4, 64, 42);
        let b = complexity_spectrum(&problem, 4, 64, 42);
        assert_eq!(a, b);
    }
}

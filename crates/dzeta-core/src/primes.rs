//! Prime helpers (reference `src/dzeta/primes.h`).

/// Trial-division primality test, identical to the reference.
pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value == 2 || value == 3 {
        return true;
    }
    if value % 2 == 0 || value % 3 == 0 {
        return false;
    }
    let mut divisor: u64 = 5;
    while divisor * divisor <= value {
        if value % divisor == 0 || value % (divisor + 2) == 0 {
            return false;
        }
        divisor += 6;
    }
    true
}

/// Upper bound for the n-th prime used by the sieve.
pub fn nth_prime_upper_bound(count: usize) -> usize {
    if count < 6 {
        return 16;
    }
    let n = count as f64;
    let estimate = n * (n.ln() + n.ln().ln());
    (estimate + 32.0) as usize
}

/// First `count` primes in ascending order (sieve of Eratosthenes).
pub fn generate_first_primes(count: usize) -> Vec<u32> {
    if count == 0 {
        return Vec::new();
    }
    let mut limit = nth_prime_upper_bound(count);
    loop {
        let mut composite = vec![false; limit + 1];
        let mut p = 2usize;
        while p * p <= limit {
            if !composite[p] {
                let mut multiple = p * p;
                while multiple <= limit {
                    composite[multiple] = true;
                    multiple += p;
                }
            }
            p += 1;
        }
        let mut primes = Vec::with_capacity(count);
        for value in 2..=limit {
            if !composite[value] {
                primes.push(value as u32);
                if primes.len() == count {
                    return primes;
                }
            }
        }
        limit *= 2;
    }
}

pub fn twin_prime_of(prime: u32) -> u32 {
    let candidate = u64::from(prime) + 2;
    if candidate <= u64::from(u32::MAX) && is_prime(candidate) {
        candidate as u32
    } else {
        0
    }
}

pub fn has_twin_prime(prime: u32) -> bool {
    twin_prime_of(prime) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_primes_match() {
        assert_eq!(
            generate_first_primes(10),
            vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        );
        assert_eq!(generate_first_primes(64).len(), 64);
        assert_eq!(*generate_first_primes(64).last().unwrap(), 311);
    }

    #[test]
    fn twin_primes() {
        assert_eq!(twin_prime_of(3), 5);
        assert_eq!(twin_prime_of(5), 7);
        assert_eq!(twin_prime_of(2), 0);
    }
}

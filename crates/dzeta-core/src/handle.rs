//! Oscillator handle (reference `src/dzeta/handle.h`).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handle {
    pub prime: u32,
    pub twin_prime: u32,
    pub state: f64,
    pub resistance: f64,
    pub activation: f64,
    pub energy: f64,
    pub theta: f64,
    pub phase: f64,
    pub blocked: bool,
    pub tuned: bool,
}

impl Default for Handle {
    fn default() -> Self {
        Handle {
            prime: 2,
            twin_prime: 0,
            state: 0.0,
            resistance: 0.5,
            activation: 0.0,
            energy: 0.0,
            theta: 0.0,
            phase: 0.0,
            blocked: false,
            tuned: false,
        }
    }
}

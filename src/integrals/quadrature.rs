/// Gauss-Legendre nodes and weights mapped from `[-1,1]` onto `(0,1)`.
///
/// Nodes come from Newton iteration on the Legendre polynomial, which is
/// standard and converges in a handful of steps for the orders used here.
pub fn gauss_legendre_unit_interval(count: usize) -> Vec<(f64, f64)> {
    let mut nodes = Vec::with_capacity(count);
    let n = count as f64;
    for index in 0..count {
        // Chebyshev starting guess for the (index+1)-th root on [-1, 1].
        let mut x = (std::f64::consts::PI * (index as f64 + 0.75) / (n + 0.5)).cos();
        for _ in 0..100 {
            let (value, derivative) = legendre_and_derivative(count, x);
            let step = value / derivative;
            x -= step;
            if step.abs() < 1.0e-15 {
                break;
            }
        }
        let (_, derivative) = legendre_and_derivative(count, x);
        let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        // Map [-1,1] onto (0,1).
        nodes.push(((1.0 - x) * 0.5, weight * 0.5));
    }
    nodes.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite nodes"));
    nodes
}

/// Legendre polynomial `P_n(x)` and its derivative, by upward recurrence.
fn legendre_and_derivative(order: usize, x: f64) -> (f64, f64) {
    let mut previous = 1.0_f64;
    let mut current = x;
    if order == 0 {
        return (1.0, 0.0);
    }
    for step in 2..=order {
        let k = step as f64;
        let next = ((2.0 * k - 1.0) * x * current - (k - 1.0) * previous) / k;
        previous = current;
        current = next;
    }
    let derivative = order as f64 * (x * current - previous) / (x * x - 1.0);
    (current, derivative)
}

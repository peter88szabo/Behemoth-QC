/// A more efficient way to evaluate n_over_k
pub fn n_over_k(n: isize, k: isize) -> isize {
    if n < k {
        panic!("Wrong values in n_over_k routine");
    }

    let mut ndum = 1;
    for i in 1..=k {
        ndum = ndum * (n + 1 - i) / i;
    }

    ndum
}

/* Evaluates n choose k
fn n_over_k(n: usize, k: usize) -> usize {
    if n < k {
        panic!("Wrong values in n_over_k routine");
    }

    nfac(n) / (nfac(k) * nfac(n - k))
}
*/

/// Evaluates the factorial of n
pub fn nfac(n: isize) -> isize {
    if n <= 0 {
        1
    } else {
        (1..=n).product()
    }
}

/// Evaluates the semifactorial of n
pub fn nsemifac(n: isize) -> isize {
    if n <= 0 {
        return 1;
    }

    let mut nf = 1;

    if n % 2 == 0 {
        // Even part
        for i in 1..=n / 2 {
            nf *= 2 * i;
        }
    } else {
        // Odd part
        for i in 1..=(n + 1) / 2 {
            nf *= 2 * i - 1;
        }
    }

    nf
}

/*
fn main() {
    // Test the functions
    println!("n_over_k(5, 2) = {}", n_over_k(5, 2));
    println!("nfac(5) = {}", nfac(5));
    println!("nsemifac(5) = {}", nsemifac(5));
}
*/

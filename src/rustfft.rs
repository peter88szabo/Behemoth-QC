use std::marker::PhantomData;

pub mod num_complex {
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Complex<T> {
        pub re: T,
        pub im: T,
    }

    impl Complex<f64> {
        pub fn new(re: f64, im: f64) -> Self {
            Self { re, im }
        }

        pub fn norm_sqr(&self) -> f64 {
            self.re * self.re + self.im * self.im
        }
    }
}

pub struct RealFftPlanner<T> {
    _marker: PhantomData<T>,
}

impl<T> RealFftPlanner<T> {
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }

    pub fn plan_fft_forward(&self, n: usize) -> RealToComplex {
        RealToComplex { n }
    }
}

pub struct RealToComplex {
    n: usize,
}

impl RealToComplex {
    pub fn make_input_vec(&self) -> Vec<f64> {
        vec![0.0; self.n]
    }

    pub fn make_output_vec(&self) -> Vec<num_complex::Complex<f64>> {
        vec![num_complex::Complex::default(); self.n / 2 + 1]
    }

    pub fn process(&self, input: &mut [f64], output: &mut [num_complex::Complex<f64>]) {
        assert_eq!(input.len(), self.n);
        assert_eq!(output.len(), self.n / 2 + 1);
        let two_pi = 2.0 * std::f64::consts::PI;
        for k in 0..output.len() {
            let mut acc = num_complex::Complex::default();
            for (n, &val) in input.iter().enumerate() {
                let angle = two_pi * (k as f64) * (n as f64) / (self.n as f64);
                acc.re += val * angle.cos();
                acc.im -= val * angle.sin();
            }
            output[k] = acc;
        }
    }
}

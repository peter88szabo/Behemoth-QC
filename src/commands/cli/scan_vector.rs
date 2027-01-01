//! Small double-precision vectors for rigid scan rotations; no rendering dependency.
#[derive(Clone, Copy)]
pub(super) struct Vector(pub [f64; 3]);
impl Vector {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self([x, y, z])
    }
    pub fn to_array(self) -> [f64; 3] {
        self.0
    }
    pub fn dot(self, b: Self) -> f64 {
        self.0.iter().zip(b.0).map(|(a, b)| a * b).sum()
    }
    pub fn cross(self, b: Self) -> Self {
        let [x, y, z] = self.0;
        let [a, b, c] = b.0;
        Self([y * c - z * b, z * a - x * c, x * b - y * a])
    }
    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn normalize(self) -> Self {
        self * (1. / self.length())
    }
    pub fn distance(self, b: Self) -> f64 {
        (self - b).length()
    }
}
impl std::ops::Add for Vector {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + b.0[i]))
    }
}
impl std::ops::Sub for Vector {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - b.0[i]))
    }
}
impl std::ops::Mul<f64> for Vector {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Self(self.0.map(|a| a * b))
    }
}
#[derive(Clone, Copy)]
pub(super) struct Rotation {
    axis: Vector,
    angle: f64,
}
impl Rotation {
    pub fn from_axis_angle(axis: Vector, angle: f64) -> Self {
        Self { axis, angle }
    }
}
impl std::ops::Mul<Vector> for Rotation {
    type Output = Vector;
    fn mul(self, v: Vector) -> Vector {
        v * self.angle.cos()
            + self.axis.cross(v) * self.angle.sin()
            + self.axis * (self.axis.dot(v) * (1. - self.angle.cos()))
    }
}

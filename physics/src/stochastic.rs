use super::*;
use wishbone::random::{
    Draw, Excluded, Included, Normal, Random, RandomStream, StandardDeviation, Uniform,
};

/// A velocity relaxation bath specified by friction rate and thermal energy.
#[derive(Debug, Clone, Copy)]
pub struct Bath<T: Precision> {
    /// Inverse relaxation time.
    pub rate: FrictionRate<T>,
    /// Target thermal energy.
    pub energy: ThermalEnergy<T>,
}
/// Prepared coefficients for one exact Ornstein–Uhlenbeck velocity update.
#[derive(Debug, Clone, Copy)]
pub struct BathStep<T: Precision> {
    /// Deterministic velocity multiplier.
    pub decay: Quantity<T>,
    /// Standard deviation of the added velocity.
    pub deviation: Quantity<T>,
}
impl<T: Precision> Bath<T> {
    /// Resolve a given mass and interval. Reject positive damping that rounds to zero loss.
    pub fn velocity_step(self, mass: Mass<T>, dt: TimeStep<T>) -> Result<BathStep<T>> {
        let x = mul(self.rate.0, dt.0)?;
        let decay = finite((&neg(x)?).result_in(NEW_OBJ).exponential()?.finish())?;
        require(
            self.rate.0 == zero() || decay.numeric_order(&one())?.is_lt(),
            "positive bath damping is below the chosen dtype resolution",
        )?;
        let deviation = if self.rate.0 == zero() || self.energy.0 == zero() {
            zero()
        } else {
            // Match the actual recurrence. Computing expm1(-2x) independently
            // makes weak noise inconsistent with the rounded multiplier.
            let fraction = mul(sub(one(), decay)?, add(one(), decay)?)?;
            let amplitude = div(mul(sqrt(self.energy.0)?, sqrt(fraction)?)?, sqrt(mass.0)?)?;
            require(positive(amplitude)?, "unrepresentable velocity deviation")?;
            amplitude
        };
        Ok(BathStep { decay, deviation })
    }
}
impl<T: Precision> BathStep<T> {
    /// Evaluate using one externally supplied standard normal variate.
    pub fn velocity(self, old: Quantity<T>, normal: Quantity<T>) -> Result<Quantity<T>> {
        add(mul(self.decay, old)?, mul(self.deviation, normal)?)
    }
}
/// Distribution of initial velocity components.
#[derive(Clone, Copy, Debug)]
pub enum VelocityLaw<T: Precision, const N: usize> {
    /// Independent uniforms on a half-open interval.
    Uniform(Quantity<T>, Quantity<T>),
    /// Gaussian means and nonnegative deviations by Cartesian component.
    Gaussian(Point<T, N>, Point<T, N>),
    /// Isotropic Maxwell–Boltzmann velocity with the particle's own mass.
    MaxwellBoltzmann(ThermalEnergy<T>),
}
fn normals<T: Precision, const N: usize>(
    stream: &RandomStream,
    name: &str,
    event: u64,
    n: usize,
) -> Result<Matrix<Real, T>> {
    let source = stream.branch(name)?;
    Matrix::new(
        Axis::new(n, None),
        Axis::new(N, None),
        Random(
            &source,
            Draw::at(event),
            Normal(zero::<T>(), StandardDeviation(one::<T>())),
        ),
        Property::GENERAL,
    )
}
impl<T: Precision, const N: usize> Motion<T, N> {
    /// Prepare velocities after one bath interval, using the state's event index.
    /// Does not increment the clock. A complete BAOAB step increments it once.
    pub fn thermalized(
        &self,
        bath: Bath<T>,
        dt: TimeStep<T>,
        stream: &RandomStream,
    ) -> Result<Self> {
        let noise = normals::<T, N>(stream, "bath", self.step, self.particles.len())?;
        let mut out = self.clone();
        for (i, p) in out.particles.iter_mut().enumerate() {
            if p.status != Status::Mobile {
                continue;
            }
            let coefficients = bath.velocity_step(p.mass, dt)?;
            for (k, v) in p.velocity.iter_mut().enumerate() {
                *v = coefficients.velocity(*v, noise.read_component(Canonical([i + 1, k + 1]))?)?;
            }
        }
        Ok(out)
    }
    /// Sample an axis-aligned position box and/or velocities at explicit event addresses.
    /// Selection does not renumber draws. A repeated request replays the same values.
    pub fn initialized(
        &self,
        selection: Population,
        positions: Option<[(Quantity<T>, Quantity<T>); N]>,
        velocity: Option<VelocityLaw<T, N>>,
        stream: &RandomStream,
        event: u64,
    ) -> Result<Self> {
        let mut out = self.clone();
        let n = out.particles.len();
        let uniforms =
            |label: &str, k: usize, lo: Quantity<T>, hi: Quantity<T>| -> Result<Vector<Real, T>> {
                require(
                    finite(lo)?.numeric_order(&finite(hi)?)?.is_lt(),
                    "invalid uniform interval",
                )?;
                let branch = stream.branch(label)?.branch(&k.to_string())?;
                Vector::new(
                    Axis::new(n, None),
                    Random(
                        &branch,
                        Draw::at(event),
                        Uniform(Included(lo), Excluded(hi)),
                    ),
                )
            };
        if let Some(bounds) = positions {
            for (k, (lo, hi)) in bounds.into_iter().enumerate() {
                let values = uniforms("position", k, lo, hi)?;
                for (i, p) in out.particles.iter_mut().enumerate() {
                    if selection.includes(p.status) {
                        p.position[k] = values.read_component(Flat(i + 1))?
                    }
                }
            }
        }
        if let Some(law) = velocity {
            if let VelocityLaw::Uniform(lo, hi) = law {
                for k in 0..N {
                    let values = uniforms("velocity", k, lo, hi)?;
                    for (i, p) in out.particles.iter_mut().enumerate() {
                        if selection.includes(p.status) {
                            p.velocity[k] = values.read_component(Flat(i + 1))?
                        }
                    }
                }
            } else {
                if let VelocityLaw::Gaussian(mean, dev) = law {
                    for k in 0..N {
                        finite(mean[k])?;
                        require(nonnegative(dev[k])?, "invalid velocity deviation")?;
                    }
                }
                let noise = normals::<T, N>(stream, "velocity", event, n)?;
                for (i, p) in out.particles.iter_mut().enumerate() {
                    if !selection.includes(p.status) {
                        continue;
                    }
                    for k in 0..N {
                        let (mean, sd) = match law {
                            VelocityLaw::Gaussian(mu, sigma) => (mu[k], sigma[k]),
                            VelocityLaw::MaxwellBoltzmann(energy) => {
                                (zero(), div(sqrt(energy.0)?, sqrt(p.mass.0)?)?)
                            }
                            VelocityLaw::Uniform(..) => unreachable!(),
                        };
                        p.velocity[k] = add(
                            mean,
                            mul(sd, noise.read_component(Canonical([i + 1, k + 1]))?)?,
                        )?;
                    }
                }
            }
        }
        Ok(out)
    }
}

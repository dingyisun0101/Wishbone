//! Homogeneous chains as whole fields. Stencils and array arithmetic obey
//! the requested placement, while the clock and coefficients live on the host.
pub use super::radial::SpringChain;
use super::*;
use wishbone::{
    discrete::Boundary as Edge,
    random::{Draw, Normal, Random, RandomStream, StandardDeviation},
    runtime::Execution,
};
type Field<T> = Tensor<Real, T, 1>;

/// A homogeneous chain in a common Cartesian component. The logical axis
/// orders sites, with a single mass and independent displacement and velocity fields.
pub struct ChainState<T: Precision> {
    position: Field<T>,
    velocity: Field<T>,
    mass: Mass<T>,
    time: Quantity<T>,
    step: u64,
}
impl<T: Precision> State for ChainState<T> {
    fn validate_successor(&self, other: &Self) -> Result<()> {
        require(
            self.position.describe().axes == other.position.describe().axes
                && self.mass == other.mass,
            "changed chain definition",
        )
    }
}
impl<T: Precision> ChainState<T> {
    /// Bind fields on identical nonempty site axes.
    pub fn new(
        position: Field<T>,
        velocity: Field<T>,
        mass: Mass<T>,
        time: Quantity<T>,
        step: u64,
    ) -> Result<Self> {
        let desc = position.describe();
        require(
            desc.shape[0] > 0 && desc.axes == velocity.describe().axes,
            "chain axis mismatch",
        )?;
        require(
            position.is_finite()? && velocity.is_finite()?,
            "nonfinite chain field",
        )?;
        finite(time)?;
        Ok(Self {
            position,
            velocity,
            mass,
            time,
            step,
        })
    }
    /// Borrow displacement and velocity in site order.
    pub fn fields(&self) -> (&Field<T>, &Field<T>) {
        (&self.position, &self.velocity)
    }
    /// Physical time and next indexed draw.
    pub fn clock(&self) -> (Quantity<T>, u64) {
        (self.time, self.step)
    }
    /// Advance the complete chain. Open ends use the local displacement as
    /// their missing neighbor. All forces read one complete stage.
    pub fn advance(
        &self,
        chain: SpringChain<T>,
        dt: TimeStep<T>,
        rule: Integrator<'_, T>,
        placement: Execution,
    ) -> Result<Self> {
        let axis = self.position.describe().axes;
        require(
            !chain.periodic || axis[0].describe().extent >= 3,
            "periodic chain needs at least three sites",
        )?;
        let h = dt.0;
        let end = add(self.time, h)?;
        require(end != self.time, "timestep below clock resolution")?;
        let step = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("step overflow"))?;
        let edge = if chain.periodic {
            Edge::PERIODIC
        } else {
            Edge::CLAMP
        };
        let c = chain.coupling.0;
        let k = chain.tether.0;
        let m = self.mass.0;
        let acceleration = |x: &Field<T>| -> Result<Field<T>> {
            Ok(x.result_in(NEW_OBJ)
                .execute_on(placement)
                .stencil([edge], |p| {
                    p.offset([-1])
                        .scalar_subtraction(p.offset([0]))
                        .scalar_multiplication(&c)
                        .scalar_subtraction(p.offset([0]).scalar_multiplication(&k))
                        .scalar_addition(
                            p.offset([1])
                                .scalar_subtraction(p.offset([0]))
                                .scalar_multiplication(&c),
                        )
                        .scalar_division(&m)
                })?
                .finish())
        };
        let advance = |x: &Field<T>, y: &Field<T>, amount: Quantity<T>| -> Result<Field<T>> {
            Ok(y.result_in(NEW_OBJ)
                .execute_on(placement)
                .scalar_multiplication(&amount)?
                .execute_on(placement)
                .componentwise_addition(x, Pairing::ALIGNED)?
                .finish())
        };
        let x = &self.position;
        let v = &self.velocity;
        let a = acceleration(x)?;
        let (position, velocity) = match rule {
            Integrator::ExplicitEuler => (advance(x, v, h)?, advance(v, &a, h)?),
            Integrator::SemiImplicitEuler => {
                let u = advance(v, &a, h)?;
                (advance(x, &u, h)?, u)
            }
            Integrator::VelocityVerlet | Integrator::Baoab(..) => {
                let b = half(h)?;
                require(positive(b)?, "unrepresentable half step")?;
                let mut u = advance(v, &a, b)?;
                let y = if let Integrator::Baoab(bath, stream) = rule {
                    let y = advance(x, &u, b)?;
                    u = self.bath(&u, bath.velocity_step(self.mass, dt)?, stream, placement)?;
                    advance(&y, &u, b)?
                } else {
                    advance(x, &u, h)?
                };
                let final_v = advance(&u, &acceleration(&y)?, b)?;
                (y, final_v)
            }
            Integrator::RungeKutta4 => {
                let b = half(h)?;
                require(positive(b)?, "unrepresentable half step")?;
                let v2 = advance(v, &a, b)?;
                let a2 = acceleration(&advance(x, v, b)?)?;
                let v3 = advance(v, &a2, b)?;
                let a3 = acceleration(&advance(x, &v2, b)?)?;
                let v4 = advance(v, &a3, h)?;
                let a4 = acceleration(&advance(x, &v3, h)?)?;
                let sixth = div(h, count(6)?)?;
                let combine = |start: &Field<T>,
                               k1: &Field<T>,
                               k2: &Field<T>,
                               k3: &Field<T>,
                               k4: &Field<T>| {
                    let first = advance(k1, k2, two()?)?;
                    let second = advance(&first, k3, two()?)?;
                    let total = (&second)
                        .result_in(NEW_OBJ)
                        .execute_on(placement)
                        .componentwise_addition(k4, Pairing::ALIGNED)?
                        .finish();
                    advance(start, &total, sixth)
                };
                (
                    combine(x, v, &v2, &v3, &v4)?,
                    combine(v, &a, &a2, &a3, &a4)?,
                )
            }
        };
        Self::new(position, velocity, self.mass, end, step)
    }
    fn bath(
        &self,
        u: &Field<T>,
        bath: BathStep<T>,
        stream: &RandomStream,
        placement: Execution,
    ) -> Result<Field<T>> {
        let n = u.describe().shape[0];
        let branch = stream.branch("bath")?;
        let noise = Matrix::<Real, T>::new(
            Axis::new(n, None),
            Axis::new(1, None),
            Random(
                &branch,
                Draw::at(self.step),
                Normal(zero::<T>(), StandardDeviation(one::<T>())),
            ),
            Property::GENERAL,
        )?;
        let field = Tensor::new(
            u.describe().axes,
            Values(
                (1..=n)
                    .map(|i| noise.read_component(Flat(i)))
                    .collect::<Result<Vec<_>>>()?,
            ),
        )?;
        let random = (&field)
            .result_in(NEW_OBJ)
            .execute_on(placement)
            .scalar_multiplication(&bath.deviation)?
            .finish();
        Ok(u.result_in(NEW_OBJ)
            .execute_on(placement)
            .scalar_multiplication(&bath.decay)?
            .execute_on(placement)
            .componentwise_addition(&random, Pairing::ALIGNED)?
            .finish())
    }
}

impl<T: Precision> ChainState<T> {
    /// Instantaneous energy. Count each bond once, then sum in the fixed
    /// groups of 256 used for ensemble observations. This observation runs on CPU.
    pub fn energy(&self, chain: SpringChain<T>) -> Result<Quantity<T>> {
        use wishbone::analysis::Estimate;
        let n = self.position.describe().shape[0];
        require(
            !chain.periodic || n >= 3,
            "periodic chain needs at least three sites",
        )?;
        let mut sites = Vec::with_capacity(n);
        for site in 1..=n {
            let q = self.position.read_component(Flat(site))?;
            let v = self.velocity.read_component(Flat(site))?;
            let right = if site < n {
                self.position.read_component(Flat(site + 1))?
            } else if chain.periodic {
                self.position.read_component(Flat(1))?
            } else {
                q
            };
            let dx = sub(right, q)?;
            let quadratic = |k, x| mul(k, mul(x, x)?);
            sites.push(half(add(
                add(quadratic(self.mass.0, v)?, quadratic(chain.tether.0, q)?)?,
                quadratic(chain.coupling.0, dx)?,
            )?)?);
        }
        let e = Vector::<Real, T>::new(self.position.describe().axes[0].clone(), Values(sites))?;
        finite(
            (&e).result_in(NEW_OBJ)
                .estimate(Estimate::TreeSum)?
                .finish(),
        )
    }
    /// Apply a site-wise momentum impulse without advancing either clock.
    pub fn impulses(&self, momenta: &Field<T>, placement: Execution) -> Result<Self> {
        require(
            self.position.describe().axes == momenta.describe().axes,
            "impulse axis mismatch",
        )?;
        let velocity = momenta
            .result_in(NEW_OBJ)
            .execute_on(placement)
            .scalar_division(&self.mass.0)?
            .execute_on(placement)
            .componentwise_addition(&self.velocity, Pairing::ALIGNED)?
            .finish();
        Self::new(
            (&self.position).result_in(NEW_OBJ).copy()?.finish(),
            velocity,
            self.mass,
            self.time,
            self.step,
        )
    }
    /// Save both fields, mass, clock and stream in one verified snapshot.
    /// Store the force law and integrator in the accompanying experiment record.
    pub fn checkpoint(&self, stream: &RandomStream) -> Result<wishbone::serialization::Snapshot> {
        use wishbone::serialization::*;
        Dataset::new(
            [
                ("position", &self.position),
                ("velocity", &self.velocity),
                ("mass", &self.mass.0),
                ("time", &self.time),
                ("stream", stream),
            ],
            Metadata::from([("chain-0.0.1".into(), self.step.to_string())]),
        )?
        .serialize(Purpose::CHECKPOINT)
    }
    /// Restore the complete chain and random stream. The next event uses
    /// the recorded step independently of the execution device.
    pub fn restore(snapshot: &wishbone::serialization::Snapshot) -> Result<(Self, RandomStream)> {
        use wishbone::serialization::*;
        let mut values = snapshot.deserialize(Roots::ALL, Restore::WORKING)?;
        let header = snapshot.describe();
        require(
            header.purpose == Purpose::CHECKPOINT,
            "expected chain checkpoint",
        )?;
        let step = header
            .metadata
            .get("chain-0.0.1")
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| invalid("invalid chain clock"))?;
        Ok((
            Self::new(
                values.take("position")?,
                values.take("velocity")?,
                Mass::new(values.take("mass")?)?,
                values.take("time")?,
                step,
            )?,
            values.take("stream")?,
        ))
    }
}

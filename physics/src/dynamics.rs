use super::*;
use wishbone::random::RandomStream;

/// Participation in a particle model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Receives forces and moves.
    Mobile,
    /// Participates in interactions but stays fixed.
    Rigid,
    /// Neither interacts nor moves.
    Inactive,
}
/// Select a population for measurements or initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Population {
    /// All entries, including inactive particles.
    All,
    /// Mobile and rigid particles.
    Alive,
    /// Only mobile particles.
    Mobile,
}
impl Population {
    pub(crate) fn includes(self, status: Status) -> bool {
        match self {
            Self::All => true,
            Self::Alive => status != Status::Inactive,
            Self::Mobile => status == Status::Mobile,
        }
    }
}
/// One massive particle in a fixed number of dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle<T: Precision, const N: usize> {
    /// Absolute coordinate or displacement in the model basis.
    pub position: Point<T, N>,
    /// Time derivative of the position.
    pub velocity: Point<T, N>,
    /// Inertial mass.
    pub mass: Mass<T>,
    /// Participation and mobility.
    pub status: Status,
}
/// Signed momentum increment on one particle.
#[derive(Clone, Copy, Debug)]
pub struct Impulse<T: Precision, const N: usize> {
    /// One-based particle position.
    pub particle: usize,
    /// Momentum increment in the model basis.
    pub momentum: Point<T, N>,
}
/// A boundary condition along one Cartesian axis.
#[derive(Clone, Copy, Debug)]
pub enum Boundary<T: Precision> {
    /// Leave the coordinate unchanged.
    Open,
    /// Identify the endpoints and return the lower representative.
    Periodic(Quantity<T>, Quantity<T>),
    /// Specular reflection, including repeated crossings.
    Reflecting(Quantity<T>, Quantity<T>),
}
/// Integration rule for a complete mechanical timestep.
#[derive(Clone, Copy)]
pub enum Integrator<'a, T: Precision> {
    /// Drift and kick both use the old state.
    ExplicitEuler,
    /// Kick before drifting.
    SemiImplicitEuler,
    /// Symmetric kick, drift and kick for position-dependent forces.
    VelocityVerlet,
    /// Classical fourth-order Runge–Kutta on the coupled first-order system.
    RungeKutta4,
    /// Symmetric kick, drift, Ornstein–Uhlenbeck, drift and kick.
    Baoab(Bath<T>, &'a RandomStream),
}
/// Mechanical observations in consistent energy units.
#[derive(Debug, Clone, Copy)]
pub struct Kinetic<T: Precision, const N: usize> {
    /// Sum of m v²/2.
    pub energy: Quantity<T>,
    /// Twice the kinetic energy per selected Cartesian degree of freedom. Zero for an empty selection.
    pub thermal_energy: Quantity<T>,
    /// Total momentum.
    pub momentum: Point<T, N>,
    /// Number of particles included.
    pub particles: usize,
}
/// A simultaneous state with stable one-based particle positions.
#[derive(Clone, Debug, PartialEq)]
pub struct Motion<T: Precision, const N: usize> {
    pub(crate) particles: Vec<Particle<T, N>>,
    pub(crate) time: Quantity<T>,
    pub(crate) step: u64,
}
impl<T: Precision, const N: usize> State for Motion<T, N> {
    fn validate_successor(&self, next: &Self) -> Result<()> {
        require(
            self.particles.len() == next.particles.len(),
            "particle count changed during a transition",
        )?;
        next.validate()
    }
}
impl<T: Precision, const N: usize> Motion<T, N> {
    /// Bind a complete state and the next stochastic event index.
    pub fn new(particles: Vec<Particle<T, N>>, time: Quantity<T>, step: u64) -> Result<Self> {
        let state = Self {
            particles,
            time,
            step,
        };
        state.validate()?;
        Ok(state)
    }
    fn validate(&self) -> Result<()> {
        require(N > 0 && !self.particles.is_empty(), "empty motion")?;
        finite(self.time)?;
        for p in &self.particles {
            for &x in p.position.iter().chain(&p.velocity) {
                finite(x)?;
            }
        }
        Ok(())
    }
    /// Ordered particles. Slice offsets are zero-based, physical endpoint positions start at one.
    pub fn particles(&self) -> &[Particle<T, N>] {
        &self.particles
    }
    /// Physical time and next event index.
    pub fn clock(&self) -> (Quantity<T>, u64) {
        (self.time, self.step)
    }
    /// Prepare a validated particle replacement without moving the clock.
    pub fn replacement(&self, i: usize, particle: Particle<T, N>) -> Result<Self> {
        let mut out = self.clone();
        out.particles[position(i, self.particles.len())?] = particle;
        out.validate()?;
        Ok(out)
    }
    /// Compute kinetic observables in particle order.
    pub fn kinetic(&self, selection: Population) -> Result<Kinetic<T, N>> {
        let mut total = zero();
        let mut particles = 0usize;
        let mut momentum = [zero(); N];
        for p in self
            .particles
            .iter()
            .filter(|p| selection.includes(p.status))
        {
            particles += 1;
            total = add(total, mul(p.mass.0, sum_squares(p.velocity)?)?)?;
            for (component, v) in momentum.iter_mut().zip(p.velocity) {
                *component = add(*component, mul(p.mass.0, v)?)?
            }
        }
        let thermal_energy = if particles == 0 {
            zero()
        } else {
            div(
                total,
                count(
                    particles
                        .checked_mul(N)
                        .ok_or_else(|| invalid("degree count overflow"))?,
                )?,
            )?
        };
        Ok(Kinetic {
            energy: half(total)?,
            thermal_energy,
            momentum,
            particles,
        })
    }
    /// Prepare momentum jumps in the supplied order. Rigid and inactive receivers stay fixed.
    pub fn impulses(&self, events: &[Impulse<T, N>]) -> Result<Self> {
        let mut next = self.clone();
        for e in events {
            let p = &mut next.particles[position(e.particle, self.particles.len())?];
            for (v, j) in p.velocity.iter_mut().zip(e.momentum) {
                finite(j)?;
                if p.status == Status::Mobile {
                    *v = add(*v, div(j, p.mass.0)?)?
                }
            }
        }
        Ok(next)
    }
    /// Prepare wrapping or specular reflection of all mobile particles.
    pub fn bounded(&self, boundaries: [Boundary<T>; N]) -> Result<Self> {
        let mut next = self.clone();
        for (k, rule) in boundaries.into_iter().enumerate() {
            let (lo, hi) = match rule {
                Boundary::Open => continue,
                Boundary::Reflecting(a, b) | Boundary::Periodic(a, b) => (a, b),
            };
            require(
                finite(lo)?.numeric_order(&finite(hi)?)?.is_lt(),
                "invalid boundary interval",
            )?;
            for p in next
                .particles
                .iter_mut()
                .filter(|p| p.status == Status::Mobile)
            {
                let x = p.position[k];
                p.position[k] = if matches!(rule, Boundary::Reflecting(..)) {
                    if x.has_odd_reflection_count(&lo, &hi)? {
                        p.velocity[k] = neg(p.velocity[k])?
                    }
                    (&x).result_in(NEW_OBJ)
                        .reflection_into_interval(&lo, &hi)?
                        .finish()
                } else {
                    (&x).result_in(NEW_OBJ)
                        .periodic_representative(&lo, &hi)?
                        .finish()
                };
            }
        }
        Ok(next)
    }
    /// Prepare a signed kick at fixed positions, with no clock change.
    pub fn kick(&self, duration: Quantity<T>, acceleration: &[Point<T, N>]) -> Result<Self> {
        finite(duration)?;
        require(
            acceleration.len() == self.particles.len(),
            "acceleration count",
        )?;
        let mut out = self.clone();
        for (p, a) in out.particles.iter_mut().zip(acceleration) {
            if p.status == Status::Mobile {
                for (v, &x) in p.velocity.iter_mut().zip(a) {
                    *v = add(*v, mul(duration, x)?)?
                }
            }
        }
        Ok(out)
    }
    /// Prepare a signed drift at fixed velocities, with no clock change.
    pub fn drift(&self, duration: Quantity<T>) -> Result<Self> {
        finite(duration)?;
        let mut out = self.clone();
        for p in out
            .particles
            .iter_mut()
            .filter(|p| p.status == Status::Mobile)
        {
            for (x, v) in p.position.iter_mut().zip(p.velocity) {
                *x = add(*x, mul(duration, v)?)?
            }
        }
        Ok(out)
    }
    /// Construct a complete successor. The acceleration law receives the appropriate
    /// stage positions, velocities and time. It must return one vector per particle.
    /// Use inside `result_in(...).transition(...)` to commit atomically.
    pub fn advance(
        &self,
        dt: TimeStep<T>,
        method: Integrator<'_, T>,
        mut acceleration: impl FnMut(&Self) -> Result<Vec<Point<T, N>>>,
    ) -> Result<Self> {
        let h = dt.0;
        let end = add(self.time, h)?;
        require(end != self.time, "timestep below clock resolution")?;
        let step = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("step overflow"))?;
        let mut next = match method {
            Integrator::ExplicitEuler => self.drift(h)?.kick(h, &acceleration(self)?)?,
            Integrator::SemiImplicitEuler => self.kick(h, &acceleration(self)?)?.drift(h)?,
            Integrator::VelocityVerlet | Integrator::Baoab(..) => {
                let b = half(h)?;
                require(positive(b)?, "unrepresentable half step")?;
                let mut trial = self.kick(b, &acceleration(self)?)?;
                if let Integrator::Baoab(bath, stream) = method {
                    trial = trial.drift(b)?.thermalized(bath, dt, stream)?.drift(b)?;
                } else {
                    trial = trial.drift(h)?;
                }
                trial.time = end;
                trial.kick(b, &acceleration(&trial)?)?
            }
            Integrator::RungeKutta4 => {
                let b = half(h)?;
                require(positive(b)?, "unrepresentable half step")?;
                let mut stage =
                    |s: &Self, duration: Quantity<T>| -> Result<(Self, Vec<Point<T, N>>)> {
                        let a = acceleration(s)?;
                        let mut out = self.kick(duration, &a)?;
                        out.time = add(self.time, duration)?;
                        for (p, source) in out.particles.iter_mut().zip(&s.particles) {
                            if p.status == Status::Mobile {
                                for (x, v) in p.position.iter_mut().zip(source.velocity) {
                                    *x = add(*x, mul(duration, v)?)?
                                }
                            }
                        }
                        Ok((out, a))
                    };
                let (s2, a1) = stage(self, b)?;
                let (s3, a2) = stage(&s2, b)?;
                let (s4, a3) = stage(&s3, h)?;
                let a4 = acceleration(&s4)?;
                require(a4.len() == self.particles.len(), "acceleration count")?;
                let weight = div(h, count(6)?)?;
                let update = |initial, a, b, c, d| {
                    add(
                        initial,
                        mul(
                            weight,
                            add(add(add(a, mul(two()?, b)?)?, mul(two()?, c)?)?, d)?,
                        )?,
                    )
                };
                let mut out = self.clone();
                for (i, p) in out.particles.iter_mut().enumerate() {
                    if p.status != Status::Mobile {
                        continue;
                    }
                    for k in 0..N {
                        p.position[k] = update(
                            p.position[k],
                            p.velocity[k],
                            s2.particles[i].velocity[k],
                            s3.particles[i].velocity[k],
                            s4.particles[i].velocity[k],
                        )?;
                        p.velocity[k] =
                            update(p.velocity[k], a1[i][k], a2[i][k], a3[i][k], a4[i][k])?;
                    }
                }
                out
            }
        };
        next.step = step;
        next.time = end;
        next.validate()?;
        Ok(next)
    }
}

use super::*;
use wishbone::spatial::{PairMode, Search};

/// Inclusive distance interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window<T: Precision> {
    pub(crate) lower: Quantity<T>,
    pub(crate) upper: Quantity<T>,
}
impl<T: Precision> Window<T> {
    /// Finite, nonnegative bounds in ascending order.
    pub fn new(lower: Quantity<T>, upper: Quantity<T>) -> Result<Self> {
        require(
            nonnegative(lower)? && finite(upper)?.numeric_order(&lower)?.is_ge(),
            "invalid distance window",
        )?;
        Ok(Self { lower, upper })
    }
    /// Test a finite, nonnegative separation.
    pub fn contains(self, r: Quantity<T>) -> Result<bool> {
        require(nonnegative(r)?, "negative separation")?;
        Ok(r.numeric_order(&self.lower)?.is_ge() && r.numeric_order(&self.upper)?.is_le())
    }
}
/// Energy and negative radial derivative at a given distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairValue<T: Precision> {
    /// Potential energy.
    pub potential: Quantity<T>,
    /// Signed force, positive for repulsion.
    pub outward: Quantity<T>,
}
impl<T: Precision> PairValue<T> {
    /// Subtract the tangent of the potential at the cutoff.
    pub fn force_shifted(self, r: Quantity<T>, cutoff: Quantity<T>, edge: Self) -> Result<Self> {
        require(
            nonnegative(r)? && positive(cutoff)?,
            "invalid cutoff or separation",
        )?;
        if r.numeric_order(&cutoff)?.is_ge() {
            return Ok(Self {
                potential: zero(),
                outward: zero(),
            });
        }
        Ok(Self {
            potential: add(
                sub(self.potential, edge.potential)?,
                mul(sub(r, cutoff)?, edge.outward)?,
            )?,
            outward: sub(self.outward, edge.outward)?,
        })
    }
}
/// Central interaction law. The force acts along the line between the particles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RadialLaw<T: Precision> {
    /// Hooke's law with a nonnegative rest length.
    Spring(Stiffness<T>, Quantity<T>),
    /// Signed outward force k r^α, with a logarithmic potential for α = −1.
    Power(Quantity<T>, Quantity<T>),
}
impl<T: Precision> RadialLaw<T> {
    pub(crate) fn validate(self) -> Result<()> {
        match self {
            Self::Spring(_, l) => require(nonnegative(l)?, "negative rest length"),
            Self::Power(k, a) => {
                finite(k)?;
                finite(a)?;
                Ok(())
            }
        }
    }
    /// Evaluate both potential and outward force at a strictly positive distance.
    pub fn evaluate(self, r: Quantity<T>) -> Result<PairValue<T>> {
        self.validate()?;
        require(positive(r)?, "a central force requires positive separation")?;
        match self {
            Self::Spring(k, length) => {
                let extension = sub(r, length)?;
                let tension = mul(k.0, extension)?;
                Ok(PairValue {
                    potential: half(mul(tension, extension)?)?,
                    outward: neg(tension)?,
                })
            }
            Self::Power(k, alpha) => {
                let outward = mul(k, pow(r, alpha)?)?;
                let e = add(alpha, one())?;
                let potential = if e == zero() {
                    neg(mul(
                        k,
                        (&r).result_in(NEW_OBJ).natural_logarithm()?.finish(),
                    )?)?
                } else {
                    neg(div(mul(outward, r)?, e)?)?
                };
                Ok(PairValue { potential, outward })
            }
        }
    }
}
pub(crate) fn accumulate<T: Precision, const N: usize>(
    motion: &Motion<T, N>,
    out: &mut [Point<T, N>],
    pair: (usize, usize),
    delta: Point<T, N>,
    radius: Quantity<T>,
    force: Quantity<T>,
) -> Result<()> {
    let factor = div(neg(force)?, radius)?;
    for (i, sign) in [(pair.0, true), (pair.1, false)] {
        let p = motion.particles[i];
        if p.status != Status::Mobile {
            continue;
        }
        let inverse = div(one(), p.mass.0)?;
        for (a, d) in out[i].iter_mut().zip(delta) {
            let x = mul(mul(factor, d)?, inverse)?;
            *a = if sign { add(*a, x)? } else { sub(*a, x)? };
        }
    }
    Ok(())
}
impl<T: Precision, const N: usize> Motion<T, N> {
    /// Evaluate each active unordered pair once. The supplied law may omit a pair.
    /// Explicit squared-distance exclusion handles coincident sites before division.
    /// Return acceleration vectors and the total potential energy.
    pub fn radial_totals(
        &self,
        space: &Cartesian<T, N>,
        window: Window<T>,
        minimum_squared: Quantity<T>,
        search: Search,
        mut law: impl FnMut([usize; 2], Quantity<T>) -> Result<Option<PairValue<T>>>,
    ) -> Result<(Vec<Point<T, N>>, Quantity<T>)> {
        require(
            nonnegative(minimum_squared)?,
            "invalid squared-distance exclusion",
        )?;
        let positions: Vec<_> = self.particles.iter().map(|x| x.position).collect();
        let mut out = vec![[zero(); N]; positions.len()];
        let mut potential = zero();
        space.visit_neighbors(
            &positions,
            window.upper,
            PairMode::Unordered,
            search,
            |hit| {
                let pair = endpoints(hit.endpoints, positions.len())?;
                if self.particles[pair.0].status == Status::Inactive
                    || self.particles[pair.1].status == Status::Inactive
                    || !window.contains(hit.distance)?
                {
                    return Ok(());
                }
                if hit.distance == zero()
                    || minimum_squared != zero()
                        && sum_squares(hit.displacement)?
                            .numeric_order(&minimum_squared)?
                            .is_le()
                {
                    return Ok(());
                }
                if let Some(value) = law(hit.endpoints, hit.distance)? {
                    accumulate(
                        self,
                        &mut out,
                        pair,
                        hit.displacement,
                        hit.distance,
                        value.outward,
                    )?;
                    potential = add(potential, value.potential)?;
                }
                Ok(())
            },
        )?;
        Ok((out, potential))
    }
}
/// Linear chain of displacements with individual inertial masses, onsite
/// tethers and nearest-neighbor springs. Open ends have no outside neighbor.
#[derive(Clone, Copy, Debug)]
pub struct SpringChain<T: Precision> {
    /// Onsite stiffness.
    pub tether: Stiffness<T>,
    /// Stiffness between adjacent sites.
    pub coupling: Stiffness<T>,
    /// Include the closing bond. A periodic chain requires at least three sites.
    pub periodic: bool,
}
impl<T: Precision> SpringChain<T> {
    /// Return acceleration and potential energy. An inactive site cuts both adjacent bonds.
    pub fn totals(&self, state: &Motion<T, 1>) -> Result<(Vec<Point<T, 1>>, Quantity<T>)> {
        let sites = &state.particles;
        require(
            !self.periodic || sites.len() >= 3,
            "periodic chain needs three sites",
        )?;
        let mut potential = zero();
        let mut forces = vec![[zero()]; sites.len()];
        for (i, p) in sites.iter().enumerate() {
            if p.status == Status::Inactive {
                continue;
            }
            let x = p.position[0];
            let tether = mul(self.tether.0, x)?;
            forces[i][0] = sub(forces[i][0], tether)?;
            potential = add(potential, half(mul(x, tether)?)?)?;
            if i + 1 < sites.len() || self.periodic {
                let j = (i + 1) % sites.len();
                if sites[j].status == Status::Inactive {
                    continue;
                }
                let d = sub(sites[j].position[0], x)?;
                let tension = mul(self.coupling.0, d)?;
                forces[i][0] = add(forces[i][0], tension)?;
                forces[j][0] = sub(forces[j][0], tension)?;
                potential = add(potential, half(mul(d, tension)?)?)?;
            }
        }
        for (a, p) in forces.iter_mut().zip(sites) {
            a[0] = if p.status == Status::Mobile {
                div(a[0], p.mass.0)?
            } else {
                zero()
            }
        }
        Ok((forces, potential))
    }
}

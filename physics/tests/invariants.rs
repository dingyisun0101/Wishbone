//! Harmonic-oscillator convergence and a weak-bath ensemble independent of catalog fixtures.
use wishbone::{
    Result,
    random::{RandomStream, Seed},
};
use wishbone_physics::{fields::*, mechanics::*, prelude::*, thermal::*};

fn q(x: f64) -> Quantity<F64> {
    scalar!(Real, F64, x)
}
fn single(x: f32) -> Quantity<F32> {
    scalar!(Real, F32, x)
}

fn oscillator(method: Integrator<'_, F64>, h: f64, steps: usize) -> Result<Quantity<F64>> {
    let mut s = Motion::new(
        vec![Particle {
            position: [q(1.)],
            velocity: [q(0.)],
            mass: Mass::new(q(1.))?,
            status: Status::Mobile,
        }],
        q(0.),
        0,
    )?;
    let chain = SpringChain {
        tether: Stiffness::new(q(1.))?,
        coupling: Stiffness::new(q(0.))?,
        periodic: false,
    };
    let dt = TimeStep::new(q(h))?;
    for _ in 0..steps {
        s = s.advance(dt, method, |p| Ok(chain.totals(p)?.0))?;
        if matches!(method, Integrator::VelocityVerlet) {
            let energy = (&s.kinetic(Population::Alive)?.energy)
                .result_in(NEW_OBJ)
                .scalar_addition(&chain.totals(&s)?.1)?
                .finish();
            // The velocity Verlet energy oscillation is bounded by h²/8.
            assert!(energy.within_tolerance(&q(0.5), q(h * h / 8. + 1e-12), q(0.))?);
        }
    }
    Ok(s.particles()[0].position[0])
}

fn weak_bath() -> Result<()> {
    let mass = Mass::new(single(1.))?;
    let dt = TimeStep::new(single(1.))?;
    let bath = |rate| -> Result<_> {
        Ok(Bath {
            rate: FrictionRate::new(single(rate))?,
            energy: ThermalEnergy::new(single(1.))?,
        })
    };
    let none = bath(0.)?.velocity_step(mass, dt)?;
    assert_eq!(none.decay, single(1.));
    assert_eq!(none.deviation, single(0.));
    assert!(bath(1e-8)?.velocity_step(mass, dt).is_err());
    let weak = bath(1e-7)?;
    let step = weak.velocity_step(mass, dt)?;
    let a = (-1e-7f32).exp();
    let variance = (1. - a) * (1. + a);
    assert_eq!(step.decay, single(a));
    assert!(
        step.deviation
            .within_tolerance(&single(variance.sqrt()), single(0.), single(2e-6))?
    );
    let p = Particle {
        position: [single(0.)],
        velocity: [single(0.)],
        mass,
        status: Status::Mobile,
    };
    let initial = Motion::new(vec![p; 8192], single(0.), 0)?;
    let stream = RandomStream::new(Seed::fixed(1729))?;
    let sample = initial
        .thermalized(weak, dt, &stream)?
        .kinetic(Population::Alive)?;
    // A zero-start ensemble has E[v²] = 1 - a². Relative standard error is sqrt(2/N).
    assert!(sample.thermal_energy.within_tolerance(
        &single(variance),
        single(variance * 0.08),
        single(0.)
    )?);
    Ok(())
}

#[test]
fn scientific_invariants() -> Result<()> {
    Runtime::DEFAULT.start()?;
    for (method, lower, upper) in [
        (Integrator::RungeKutta4, 14., 18.),
        (Integrator::VelocityVerlet, 3.8, 4.2),
    ] {
        let error = |dt, n| -> Result<_> {
            let x = oscillator(method, dt, n)?;
            Ok((&x)
                .result_in(NEW_OBJ)
                .scalar_subtraction(&q(1f64.cos()))?
                .finish())
        };
        let ratio = (&error(0.1, 10)?)
            .result_in(NEW_OBJ)
            .scalar_division(&error(0.05, 20)?)?
            .finish();
        assert!(
            ratio.numeric_order(&q(lower))?.is_gt() && ratio.numeric_order(&q(upper))?.is_lt(),
            "{ratio:?}"
        );
    }
    oscillator(Integrator::VelocityVerlet, 0.05, 4096)?;
    weak_bath()
}

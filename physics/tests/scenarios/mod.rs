use wishbone::{
    Result,
    random::{RandomStream, Seed},
    spatial::{Cartesian, DegreeLimits, MatchingRule, PairMode, Search},
    statistics::Assignments,
};
use wishbone_physics::{
    discrete::{self, *},
    fields::*,
    interactions::*,
    mechanics::*,
    network::*,
    prelude::*,
    thermal::*,
};

macro_rules! q {
    ($v:literal) => {
        scalar!(Real, F64, $v)
    };
}
type Q = Quantity<F64>;
fn close(value: Q, expected: Q) {
    assert!(
        value
            .within_tolerance(&expected, q!(1e-12), q!(1e-12))
            .unwrap(),
        "{value:?} != {expected:?}"
    );
}
fn particle(x: Q, v: Q, m: Q) -> Result<Particle<F64, 1>> {
    Ok(Particle {
        position: [x],
        velocity: [v],
        mass: Mass::new(m)?,
        status: Status::Mobile,
    })
}
fn pair() -> Result<Motion<F64, 1>> {
    Motion::new(
        vec![
            particle(q!(0.), q!(0.), q!(2.))?,
            particle(q!(2.), q!(0.), q!(1.))?,
        ],
        q!(0.),
        0,
    )
}
fn spring() -> Result<RadialLaw<F64>> {
    Ok(RadialLaw::Spring(Stiffness::new(q!(2.))?, q!(1.)))
}
fn bond() -> Result<Bond<1>> {
    Ok(Bond {
        id: 1,
        pairing_key: Some(77),
        endpoints: [1, 2],
        mode: PairMode::Unordered,
        image: ImageRule::Nearest,
        law: spring()?,
        window: Some(Window::new(q!(2.), q!(2.))?),
    })
}
pub fn mechanical() -> Result<()> {
    let s = pair()?;
    let space = Cartesian::new(None)?;
    let bond = bond()?;
    let net = Network::new(2, vec![bond])?;
    let epsilon = q!(2.220446049250313e-16);
    let (a, e) = net.totals(
        &s,
        &space,
        Separation::SquaredExclusion(epsilon),
        wishbone::runtime::Execution::Cpu,
    )?;
    assert_eq!(a, [[q!(1.)], [q!(-2.)]]);
    close(e, q!(1.));
    let window = bond.window.unwrap();
    assert!(window.contains(q!(2.))?);
    let result = s.radial_totals(&space, window, epsilon, Search::Indexed, |_, r| {
        Ok(Some(bond.law.evaluate(r)?))
    })?;
    assert_eq!(result, (a.clone(), e));
    let mut p = s.particles()[0];
    p.status = Status::Rigid;
    let rigid = s.replacement(1, p)?;
    assert_eq!(
        net.totals(
            &rigid,
            &space,
            Separation::SquaredExclusion(epsilon),
            wishbone::runtime::Execution::Cpu
        )?
        .0,
        [[q!(0.)], [q!(-2.)]]
    );
    p.status = Status::Inactive;
    assert_eq!(
        net.totals(
            &s.replacement(1, p)?,
            &space,
            Separation::SquaredExclusion(epsilon),
            wishbone::runtime::Execution::Cpu
        )?
        .0,
        [[q!(0.)], [q!(0.)]]
    );
    let moved = s.kick(q!(1.), &a)?.drift(q!(1.))?;
    let obs = moved.kinetic(Population::Mobile)?;
    close(obs.energy, q!(3.));
    close(obs.thermal_energy, q!(3.));
    close(obs.momentum[0], q!(0.));
    assert_eq!(obs.particles, 2);
    let wrapped = moved.bounded([Boundary::Periodic(q!(0.), q!(1.))])?;
    close(wrapped.particles()[0].position[0], q!(0.));
    let reflected = moved.bounded([Boundary::Reflecting(q!(0.), q!(0.75))])?;
    assert_eq!(reflected.particles()[0].velocity, [q!(-1.)]);
    let law = RadialLaw::Power(q!(2.), q!(-1.));
    let at = law.evaluate(q!(1.))?;
    close(at.outward, q!(2.));
    close(at.potential, q!(0.));
    close(
        at.force_shifted(q!(1.), q!(2.), law.evaluate(q!(2.))?)?
            .outward,
        q!(1.),
    );
    assert!(law.evaluate(q!(0.)).is_err());
    assert!(Mass::new(q!(0.)).is_err());
    assert!(TimeStep::new(q!(-1.)).is_err());
    Ok(())
}
pub fn integrators() -> Result<()> {
    let mut s = Motion::new(vec![particle(q!(1.), q!(0.), q!(1.))?], q!(0.), 0)?;
    let chain = SpringChain {
        tether: Stiffness::new(q!(1.))?,
        coupling: Stiffness::new(q!(0.))?,
        periodic: false,
    };
    let dt = TimeStep::new(q!(1.))?;
    close(dt.value(), q!(1.));
    close(chain.tether.value(), q!(1.));
    close(s.particles()[0].mass.value(), q!(1.));
    for (method, x, v) in [
        (Integrator::ExplicitEuler, q!(1.), q!(-1.)),
        (Integrator::SemiImplicitEuler, q!(0.), q!(-1.)),
        (Integrator::VelocityVerlet, q!(0.5), q!(-0.75)),
        (
            Integrator::RungeKutta4,
            q!(0.5416666666666666),
            q!(-0.8333333333333334),
        ),
    ] {
        let next = (&s)
            .result_in(NEW_OBJ)
            .transition(|old| old.advance(dt, method, |p| Ok(chain.totals(p)?.0)))?
            .finish();
        close(next.particles()[0].position[0], x);
        close(next.particles()[0].velocity[0], v);
        assert_eq!(next.clock(), (q!(1.), 1));
    }
    let mut calls = 0;
    let failed = (&mut s).result_in(SAME_OBJ).transition(|old| {
        old.advance(dt, Integrator::RungeKutta4, |state| {
            calls += 1;
            if calls == 4 {
                Ok(vec![])
            } else {
                Ok(chain.totals(state)?.0)
            }
        })
    });
    assert!(failed.is_err());
    assert_eq!(calls, 4);
    assert_eq!(s.clock(), (q!(0.), 0));
    (&mut s)
        .result_in(SAME_OBJ)
        .transition(|old| old.advance(dt, Integrator::ExplicitEuler, |p| Ok(chain.totals(p)?.0)))?
        .finish();
    assert_eq!(s.clock(), (q!(1.), 1));
    let f = scalar!(Real, F32, 1.);
    let x = Motion::new(
        vec![Particle {
            mass: Mass::new(f)?,
            position: [f],
            velocity: [f],
            status: Status::Mobile,
        }],
        f,
        0,
    )?;
    assert_eq!(
        x.drift(f)?.particles()[0].position[0],
        scalar!(Real, F32, 2.)
    );
    Ok(())
}
pub fn stochastic() -> Result<()> {
    let stream = RandomStream::new(Seed::fixed(218))?;
    let bath = Bath {
        rate: FrictionRate::new(q!(0.5))?,
        energy: ThermalEnergy::new(q!(2.))?,
    };
    close(bath.rate.value(), q!(0.5));
    close(bath.energy.value(), q!(2.));
    let dt = TimeStep::new(q!(0.1))?;
    let step = bath.velocity_step(Mass::new(q!(2.))?, dt)?;
    close(step.velocity(q!(1.), q!(0.))?, q!(0.951229424500714));
    let weak = Bath {
        rate: FrictionRate::new(q!(1e-20))?,
        ..bath
    };
    assert!(weak.velocity_step(Mass::new(q!(1.))?, dt).is_err());
    let initial = pair()?;
    for law in [
        VelocityLaw::MaxwellBoltzmann(bath.energy),
        VelocityLaw::Gaussian([q!(1.)], [q!(2.)]),
        VelocityLaw::Uniform(q!(0.), q!(1.)),
    ] {
        let init = || {
            initial.initialized(
                Population::Alive,
                Some([(q!(0.), q!(1.))]),
                Some(law),
                &stream,
                3,
            )
        };
        assert_eq!(init()?, init()?);
    }
    let update = |s: &Motion<F64, 1>, rng: &RandomStream| {
        s.advance(dt, Integrator::Baoab(bath, rng), |_| Ok(vec![[q!(0.)]; 2]))
    };
    let s1 = update(&initial, &stream)?;
    let snapshot = s1.checkpoint(&stream)?;
    let (restored, fresh) = Motion::<F64, 1>::restore(&snapshot)?;
    assert_eq!(s1, restored);
    assert_eq!(update(&s1, &stream)?, update(&restored, &fresh)?);
    assert!(Motion::<F64, 2>::restore(&snapshot).is_err());
    assert!(Motion::<F32, 1>::restore(&snapshot).is_err());
    assert_ne!(initial.thermalized(bath, dt, &stream)?, initial);
    Ok(())
}
pub fn network() -> Result<()> {
    let stream = RandomStream::new(Seed::fixed(3))?;
    let mut b = bond()?;
    let z = scalar!(Real, I64, 0);
    let o = scalar!(Real, I64, 1);
    b.image = ImageRule::Continuous([z]);
    assert!(Network::trial(&stream, 0, &b, true, q!(1.))?);
    assert!(!Network::trial(&stream, 0, &b, false, q!(0.))?);
    let n = Network::new(2, vec![b])?;
    let n2 = n.after_crossings(&Cartesian::new(Some([q!(4.)]))?, &[[z], [o]])?;
    assert_eq!(n2.bonds()[0].image, ImageRule::Continuous([o]));
    let limits = [DegreeLimits::incident(1); 2];
    let formation = Formation {
        bond: Bond { id: 2, ..b },
        priority: 1,
    };
    let (next, changes) = n.resolve(
        &[1],
        &[formation],
        &limits,
        MatchingRule::MaximumCardinality,
    )?;
    let archive = next.checkpoint()?;
    assert!(Network::<2>::restore(&archive).is_err());
    let restored = Network::<1>::restore(&archive)?;
    assert_eq!(next, restored);
    let empty = Network::<1>::new(2, vec![])?;
    assert_eq!(Network::restore(&empty.checkpoint()?)?, empty);
    let next = restored;
    assert_eq!(changes.broken, [b]);
    assert_eq!(changes.formed, [formation.bond]);
    assert!(
        next.resolve(
            &[2],
            &[Formation {
                bond: b,
                priority: 0
            }],
            &limits,
            MatchingRule::Priority
        )
        .is_err()
    );
    let mut aggregate = (pair()?, n.clone());
    let rollback = (&mut aggregate)
        .result_in(SAME_OBJ)
        .transition(|(motion, _)| Ok((motion.drift(q!(1.))?, Network::new(3, vec![])?)));
    assert!(rollback.is_err());
    assert_eq!(aggregate, (pair()?, n.clone()));
    (&mut aggregate)
        .result_in(SAME_OBJ)
        .transition(|(motion, network)| {
            let (net, accepted) = network.resolve(
                &[1],
                &[formation],
                &limits,
                MatchingRule::MaximumCardinality,
            )?;
            let motion = accepted.impulses(motion, |_, _| Ok([[q!(1.)], [q!(-1.)]]))?;
            Ok((motion, net))
        })?
        .finish();
    assert_eq!(aggregate.1, next);
    assert_eq!(aggregate.0.particles()[0].velocity, [q!(1.)]);
    let kicked = changes.impulses(&pair()?, |_, _| Ok([[q!(1.)], [q!(-1.)]]))?;
    assert_eq!(kicked.particles()[0].velocity, [q!(1.)]);
    close(kicked.kinetic(Population::All)?.momentum[0], q!(0.));
    let impulse = Impulse {
        particle: 1,
        momentum: [q!(3.)],
    };
    close(
        kicked.impulses(&[impulse])?.particles()[0].velocity[0],
        q!(2.5),
    );
    Ok(())
}
pub fn discrete() -> Result<()> {
    let mut t = Threshold::new(
        vec![true, false],
        vec![q!(0.); 2],
        vec![([1, 2], q!(1.))],
        discrete::Reduction::DegreeMean,
    )?;
    (&mut t)
        .result_in(SAME_OBJ)
        .transition(Threshold::advance)?
        .finish();
    assert_eq!(t.fields().0, [false, true]);
    assert_eq!(t.fields().1, [q!(1.), q!(0.)]);
    let restored = Threshold::<F64>::restore(&t.checkpoint()?)?;
    assert_eq!(t.advance()?.fields(), restored.advance()?.fields());
    let labels = IndexSet::new(["x", "y"])?;
    let classes = Axis::new(&labels, None);
    let f = Family::<Index, 1>::new(
        Axis::new(2, None),
        [],
        Assignments(&classes, Values([labels.index("x")?, labels.index("y")?])),
    )?;
    let mut c = Categorical::new(f, 0)?;
    let mut events = [
        Change::Copy {
            source: 2,
            destination: 1,
        },
        Change::Assign {
            site: 2,
            label: labels.index("y")?,
        },
    ]
    .into_iter();
    let next = (&c)
        .result_in(NEW_OBJ)
        .sweep(|_, _| Ok(events.next()))?
        .finish();
    assert_eq!(next.clock(), (1, 1));
    assert_eq!(c.clock(), (0, 0));
    let mut edits = [
        Change::Copy {
            source: 2,
            destination: 1,
        },
        Change::Copy {
            source: 3,
            destination: 1,
        },
    ]
    .into_iter();
    assert!(
        (&mut c)
            .result_in(SAME_OBJ)
            .sweep(|_, _| Ok(edits.next()))
            .is_err()
    );
    assert_eq!(c.clock(), (0, 0));
    assert_eq!(
        c.population().assignments().borrow_member(Flat(1))?,
        &labels.index("x")?
    );
    assert_eq!(
        c.population()
            .borrow_histogram()
            .read_component(Canonical([1]))?,
        scalar!(Real, U64, 1)
    );
    let mut edit = Some(Change::Copy {
        source: 2,
        destination: 1,
    });
    (&mut c)
        .result_in(SAME_OBJ)
        .sweep(|_, _| Ok(edit.take()))?
        .finish();
    assert_eq!(c.clock(), next.clock());
    let next = Categorical::restore(&next.checkpoint()?)?;
    assert_eq!(next.clock(), (1, 1));
    assert_eq!(
        next.population()
            .borrow_histogram()
            .read_component(Canonical([2]))?,
        scalar!(Real, U64, 2)
    );
    Ok(())
}

pub fn fields() -> Result<()> {
    chain_on(wishbone::runtime::Execution::Cpu)
}
pub fn chain_on(placement: wishbone::runtime::Execution) -> Result<()> {
    let system = pair()?;
    let model = Network::new(2, vec![bond()?])?;
    let (a, e) = model.totals(
        &system,
        &Cartesian::new(None)?,
        Separation::Cartesian,
        placement,
    )?;
    assert_eq!(a, [[q!(1.)], [q!(-2.)]]);
    close(e, q!(1.));
    let x = [q!(0.), q!(1.), q!(-1.), q!(3.)];
    let v = [q!(1.), q!(0.), q!(2.), q!(-2.)];
    let mass = Mass::new(q!(2.))?;
    let initial = Motion::new(
        (0..4)
            .map(|i| particle(x[i], v[i], mass.value()))
            .collect::<Result<Vec<_>>>()?,
        q!(0.),
        0,
    )?;
    let make = |values| Tensor::<Real, F64, 1>::new([Axis::new(4, None)], Values(values));
    let state = ChainState::new(make(x)?, make(v)?, mass, q!(0.), 0)?;
    let stream = RandomStream::new(Seed::fixed(73))?;
    let h = TimeStep::new(q!(0.1))?;
    let kicked = state.impulses(&make([q!(2.); 4])?, placement)?;
    assert_eq!(kicked.fields().1.read_component(Flat(2))?, q!(1.));
    assert_eq!(kicked.clock(), state.clock());
    let archive = state.checkpoint(&stream)?;
    assert!(ChainState::<F32>::restore(&archive).is_err());
    let (saved, fresh) = ChainState::<F64>::restore(&archive)?;
    let bath = Bath {
        rate: FrictionRate::new(q!(0.25))?,
        energy: ThermalEnergy::new(q!(2.))?,
    };
    for periodic in [false, true] {
        let law = SpringChain {
            coupling: Stiffness::new(q!(3.))?,
            tether: Stiffness::new(q!(2.))?,
            periodic,
        };
        close(
            state.energy(law)?,
            if periodic { q!(65.) } else { q!(51.5) },
        );
        let u = saved.advance(law, h, Integrator::Baoab(bath, &fresh), placement)?;
        let v = state.advance(law, h, Integrator::Baoab(bath, &stream), placement)?;
        for i in 1..=4 {
            assert_eq!(
                u.fields().0.read_component(Flat(i))?,
                v.fields().0.read_component(Flat(i))?
            );
            assert_eq!(
                u.fields().1.read_component(Flat(i))?,
                v.fields().1.read_component(Flat(i))?
            );
        }
        for method in [
            Integrator::ExplicitEuler,
            Integrator::SemiImplicitEuler,
            Integrator::VelocityVerlet,
            Integrator::RungeKutta4,
            Integrator::Baoab(bath, &stream),
        ] {
            let reference = initial.advance(h, method, |s| Ok(law.totals(s)?.0))?;
            let actual = (&state)
                .result_in(NEW_OBJ)
                .transition(|s| s.advance(law, h, method, placement))?
                .finish();
            assert_eq!(reference.clock(), actual.clock());
            let (positions, velocities) = actual.fields();
            for (i, p) in reference.particles().iter().enumerate() {
                close(positions.read_component(Flat(i + 1))?, p.position[0]);
                close(velocities.read_component(Flat(i + 1))?, p.velocity[0]);
            }
        }
    }
    Ok(())
}

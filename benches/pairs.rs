//! Compare a complete pair search with exact integer enumeration and a
//! simple sorted sweep on the same host. Include construction of each result.
use std::{hint::black_box, ops::Bound::Excluded, time::Instant};
use wishbone::{Result, geometry::*, prelude::*, runtime::*};
type Point = [i32; 2];
type Pair = [usize; 2];

// Positions are integers in [0,4096). Differences and sums of squares
// fit i32. The direct control uses only this bounded input range.
fn direct(data: &[Point], sort: bool) -> Vec<Pair> {
    let mut order = (0..data.len()).collect::<Vec<_>>();
    if sort {
        order.sort_unstable_by_key(|&i| data[i][0]);
    }
    let mut result = Vec::new();
    for (k, &i) in order.iter().enumerate() {
        for &j in &order[k + 1..] {
            let x = data[i][0] - data[j][0];
            if sort && x * x >= 100 {
                break;
            }
            let y = data[i][1] - data[j][1];
            let d = x * x + y * y;
            if (1..100).contains(&d) {
                result.push([i.min(j) + 1, i.max(j) + 1]);
            }
        }
    }
    if sort {
        result.sort_unstable();
    }
    result
}
fn main() -> Result<()> {
    let reverse = std::env::args().nth(1).as_deref() == Some("reverse");
    let rt = Runtime::DEFAULT
        .execute_on(CPU)
        .limit(CPU, threads(1))
        .limit(RAM, gib(2))
        .start()?;
    let zero = scalar!(Real, I32, 0)?;
    let one = scalar!(Real, I32, 1)?;
    let ten = scalar!(Real, I32, 10)?;
    let mut values = vec![zero];
    for i in 0..4095 {
        values.push(
            (&values[i])
                .result_in(NEW_OBJ)
                .scalar_addition(&one)?
                .finish(),
        );
    }
    let moving = std::env::args().nth(2).as_deref() == Some("moving");
    if moving {
        println!("reverse,n,operation,step,ns,items");
        scalar_checks(reverse)?;
    }
    for n in [256usize, 4096] {
        let mut data = (0..n)
            .map(|i| [((i * 173) % n) as i32, ((i * 11) % 13) as i32])
            .collect::<Vec<_>>();
        let entries = data
            .iter()
            .flatten()
            .map(|&i| values[i as usize])
            .collect::<Vec<_>>();
        let mut points: Family<Vector<Real, I32>> = Family::new(
            Axis::new(n, None, None)?,
            Axis::new(2, None, None)?,
            Values(entries),
        )?;
        let expected = direct(&data, false);
        assert_eq!(expected, direct(&data, true));
        assert!(!expected.is_empty());
        let mut methods = ["wishbone", "direct", "sorted"];
        if reverse {
            methods.reverse();
        }
        for step in 0..=11 {
            if moving {
                let edits = (0..n / 8)
                    .map(|i| ((i * 173 + step) % n, (i * 31 + step * 5) % n))
                    .collect::<Vec<_>>();
                let start = Instant::now();
                for &(i, x) in &edits {
                    points.write_component(Canonical([i + 1, 1]), values[x])?;
                }
                println!(
                    "{reverse},{n},write_component,{step},{},{}",
                    start.elapsed().as_nanos(),
                    edits.len()
                );
                let start = Instant::now();
                for &(i, x) in &edits {
                    data[i][0] = i32::try_from(x).unwrap();
                }
                println!(
                    "{reverse},{n},write_direct,{step},{},{}",
                    start.elapsed().as_nanos(),
                    edits.len()
                );
            }
            let reference;
            let expected = if moving {
                reference = direct(&data, false);
                &reference
            } else {
                &expected
            };
            for method in methods {
                let elapsed = if method == "wishbone" {
                    let start = Instant::now();
                    let pairs = black_box(&points)
                        .result_in(NEW_OBJ)
                        .unordered_pairs_by_distance(
                            Distance::EUCLIDEAN,
                            Excluded(&zero),
                            Excluded(&ten),
                        )?
                        .finish();
                    let ns = start.elapsed().as_nanos();
                    let iter = (&pairs).into_iter().map(|pair| match pair {
                        (Position(i), Position(j)) => [i, j],
                        _ => unreachable!(),
                    });
                    assert!(iter.eq(expected.iter().copied()));
                    ns
                } else {
                    let start = Instant::now();
                    let pairs = direct(black_box(&data), method == "sorted");
                    let ns = start.elapsed().as_nanos();
                    assert_eq!(&pairs, expected);
                    ns
                };
                println!("{reverse},{n},{method},{step},{elapsed},{}", expected.len());
            }
        }
    }
    if moving {
        eprintln!("memory={:?}", rt.memory_usage());
    }
    Ok(())
}

fn scalar_checks(reverse: bool) -> Result<()> {
    let n = 8193;
    let axis = Axis::new(n, None, None)?;
    let real = |x| Scalar::<Real, F64>::__literal([x]).unwrap();
    let raw = (0..n)
        .map(|i| f64::from(i32::try_from(i).unwrap() - 4096) / 8.)
        .collect::<Vec<_>>();
    let v = Tensor::new(
        [axis.clone()],
        Values(raw.iter().copied().map(real).collect::<Vec<_>>()),
    )?;
    let zero = real(0.);
    let high = real(13.);
    let mut order = [
        "formula",
        "periodic",
        "reflection",
        "direct_formula",
        "direct_periodic",
        "direct_reflection",
    ];
    if reverse {
        order.reverse();
    }
    for step in 0..=11 {
        for method in order {
            let reference = |i: usize, x: f64| match method {
                "formula" | "direct_formula" => {
                    if i == 4096 {
                        13.
                    } else {
                        0.
                    }
                }
                "periodic" | "direct_periodic" => x.rem_euclid(13.),
                _ => 13. - (x.rem_euclid(26.) - 13.).abs(),
            };
            let ns = if method.starts_with("direct") {
                let start = Instant::now();
                let out: Vec<_> = black_box(&raw)
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| reference(i, v))
                    .collect();
                black_box(&out);
                start.elapsed().as_nanos()
            } else {
                let start = Instant::now();
                let out: Tensor<Real, F64, 1> = match method {
                    "formula" => Tensor::new(
                        [axis.clone()],
                        Formula(|[i]| i.equal(&Position(4097)).choose(&high, &zero)),
                    )?,
                    "periodic" => (&v)
                        .result_in(NEW_OBJ)
                        .map(|x| x.periodic_representative(&zero, &high))?
                        .finish(),
                    _ => (&v)
                        .result_in(NEW_OBJ)
                        .map(|x| x.reflection_into_interval(&zero, &high))?
                        .finish(),
                };
                let elapsed = start.elapsed().as_nanos();
                for (i, &v) in raw.iter().enumerate() {
                    assert_eq!(out.read_component(Flat(i + 1))?, real(reference(i, v)));
                }
                elapsed
            };
            println!("{reverse},{n},{method},{step},{ns},{n}");
        }
    }
    Ok(())
}

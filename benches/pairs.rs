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
    Runtime::DEFAULT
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
    for n in [256usize, 4096] {
        let data = (0..n)
            .map(|i| [((i * 173) % n) as i32, ((i * 11) % 13) as i32])
            .collect::<Vec<_>>();
        let entries = data
            .iter()
            .flatten()
            .map(|&i| values[i as usize])
            .collect::<Vec<_>>();
        let points: Family<Vector<Real, I32>> = Family::new(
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
        for method in methods {
            for step in 0..=11 {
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
                    assert_eq!(pairs, expected);
                    ns
                };
                println!("{reverse},{n},{method},{step},{elapsed},{}", expected.len());
            }
        }
    }
    Ok(())
}

//! Coordinate replay, admission and ordinary shape checks on one stream.
use wishbone::{Result, prelude::*, random::*};

#[test]
fn indexed_blocks_and_irregular_draws_share_one_root() -> Result<()> {
    let host = Runtime::DEFAULT.start_managed()?;
    let scope = host.grant(Runtime::DEFAULT.log_from(wishbone::runtime::NORMAL), ())?;
    let make =
        || RandomStream::new(generator::Generator::INDEXED_SPLITMIX64.seeded(Seed::fixed(17)));
    let root = scope.run(make)?;
    assert!(root.indexed(2, 3).is_err());
    let indexed = scope.run(|| root.indexed(2, 3))?;
    assert!(indexed.word(Component(0, 0, 0)).is_err());
    assert!(indexed.with_words(|_| Ok(())).is_err());
    let mut untouched = [7; 3];
    assert!(indexed.fill(Items(4, 2), &mut untouched).is_err());
    scope.run(|| {
        assert!(RandomStream::new(Seed::fixed(17))?.indexed(2, 3).is_err());
        assert!(root.branch("child")?.indexed(2, 3).is_err());
        let named = root.indexed(2, "hello")?;
        assert!(root.indexed(2, 0xa430d84680aabd0b).is_err());
        let initial = scope.statistics();
        let words = named.with_words(|reader| {
            Ok((0..64)
                .map(|i| reader.word(Component(i, 0, 0)))
                .collect::<Vec<_>>())
        })?;
        let interval = scope.statistics().since(&initial)?;
        assert_eq!(
            interval
                .operations()
                .map(|(_, _, _, r)| r.calls)
                .sum::<u64>(),
            1
        );
        let mut block = [0; 64];
        named.fill(Items(0, 1), &mut block)?;
        assert_eq!(words, block);
        let typed = |address| {
            Scalar::<Real, U64>::new(Random(
                &root,
                Draw::at(2).coordinates("hello", address),
                Word,
            ))
        };
        for address in [Component(u64::MAX, u64::MAX, u64::MAX), Component(0, 0, 0)] {
            assert_eq!(named.word(address)?, typed(address)?.native());
            assert_eq!(
                named.with_words(|lane| Ok(lane.word(address)))?,
                named.word(address)?
            );
        }
        assert!(indexed.fill(Items(4, 0), &mut untouched).is_err());
        assert!(indexed.fill(Items(u64::MAX, 2), &mut untouched).is_err());
        assert_eq!(untouched, [7; 3]);
        indexed.fill(Items(u64::MAX, 1), &mut [])?;
        let cursor = root.describe().cursor;
        let mut words = vec![0; 65_539];
        indexed.fill(Items(4, 2), &mut words)?;
        assert_eq!(
            words[..4],
            [
                0xb5f3_91bf_1161_d3e6,
                0xc0be_bbe8_d76a_4e70,
                0xd429_5f23_90fd_9953,
                0xc9f5_62aa_849d_ec15
            ]
        );
        let block: Vector<Real, U64> = Vector::new(
            Axis::new(words.len(), None),
            Random(&root, Draw::at(2).coordinates(3, Items(4, 2)), Word),
        )?;
        for i in [65_538, 0, 12, 1, 2, 65_535, 12] {
            let n = i as u64;
            assert_eq!(words[i], block.read_component(Flat(i + 1))?.native());
            assert_eq!(words[i], indexed.word(Component(4 + n / 2, n % 2, 0))?);
        }
        assert!(typed(Component(4, 1, 1)).is_err());
        assert_eq!(indexed.word(Component(4, 1, 1))?, 0x7c0c_4acd_2135_f99e);
        assert_eq!(indexed.word(Component(4, 5, 6))?, 0x995b_eef1_54ed_1885);
        assert_eq!(root.describe().cursor, cursor);
        Ok(())
    })
}

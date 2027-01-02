//! Exercise setup, state identity, host I/O and repeated work together.
use super::*;
use wishbone::{discrete::Boundary, realtime::*};

pub(super) fn check() {
    case!(
        "PrepareRealtime.prepare_realtime Preparation.map Prepared.read_component Prepared.write_component Prepared.execute Prepared.statistics Prepared.finish StepError.Position",
        {
            let source = tensor();
            let mut step = (&source)
                .result_in(NEW_OBJ)
                .prepare_realtime()?
                .map(|x| x.scalar_addition(&real!(1.)))?;
            let at = Canonical([1, 2]);
            assert_eq!(
                step.read_component(Canonical([0, 1])),
                Err(StepError::Position([0, 1]))
            );
            step.write_component(at, real!(4.)).unwrap();
            step.execute().unwrap();
            step.execute().unwrap();
            assert_eq!(step.read_component(at), Ok(real!(6.)));
            assert_eq!(step.statistics().completed, 2);
            assert_eq!(step.finish().read_component(at)?, real!(6.));
            assert_eq!(source.read_component(at)?, real!(2.));
        }
    );
    case!("Preparation.stencil", {
        let mut field = tensor();
        let id = field.describe().storage.id;
        let mut step = (&mut field)
            .result_in(SAME_OBJ)
            .prepare_realtime()?
            .stencil([Boundary::ZERO; 2], |x| {
                x.offset([-1, 0]).scalar_addition(x.offset([1, 0]))
            })?;
        step.execute().unwrap();
        step.finish();
        assert_eq!(field.describe().storage.id, id);
        assert_eq!(field.read_component(Canonical([2, 1]))?, real!(4.));
        assert_eq!(field.read_component(Canonical([1, 1]))?, real!(2.));
    });
    case!("Preparation.convolution", {
        let field = tensor();
        let kernel = Tensor::new([axis()], Values([real!(1.), real!(2.), real!(0.)]))?;
        let mut step = (&field)
            .result_in(NEW_OBJ)
            .prepare_realtime()?
            .convolution(&kernel, [(2, Boundary::ZERO)])?;
        step.execute().unwrap();
        assert_eq!(step.read_component(Canonical([1, 2])), Ok(real!(6.)));
        assert_eq!(step.read_component(Canonical([1, 3])), Ok(real!(4.)));
    });
    #[cfg(feature = "cuda")]
    if std::env::args().any(|a| a == "--device") {
        case!("Prepared.submit Prepared.try_complete", {
            let source = tensor();
            let mut step = (&source)
                .result_in(NEW_OBJ)
                .execute_on(GPU)
                .prepare_realtime()?
                .map(|x| x.scalar_addition(&real!(1.)))?;
            step.submit().unwrap();
            while step.try_complete().unwrap() == Pending {
                std::thread::yield_now();
            }
            assert_eq!(step.finish().read_component(Canonical([1, 2]))?, real!(3.));
        });
        case!(
            concat!(
                "Prepared.observe_components Observed.execute Observed.finish Observed.read_component ",
                "Observed.statistics Observed.submit Observed.try_complete Observed.write_component StepError.Unobserved"
            ),
            {
                let mut source = tensor();
                let at = Canonical([1, 2]);
                let mut step = (&mut source)
                    .result_in(SAME_OBJ)
                    .execute_on(GPU)
                    .prepare_realtime()?
                    .map(|x| x.scalar_addition(&real!(1.)))?
                    .observe_components([at])?;
                step.write_component(at, real!(4.)).unwrap();
                step.execute().unwrap();
                step.submit().unwrap();
                while step.try_complete().unwrap() == Pending {
                    std::thread::yield_now();
                }
                assert_eq!(step.statistics().completed, 2);
                assert_eq!(step.read_component(at), Ok(real!(6.)));
                assert_eq!(
                    step.read_component(Canonical([1, 1])),
                    Err(StepError::Unobserved([1, 1]))
                );
                step.finish().unwrap();
                assert_eq!(source.read_component(at)?, real!(6.));
            }
        );
    }
}

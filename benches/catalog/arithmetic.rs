use super::*;
use wishbone::{discrete::*, random::*};

// Construct each backing explicitly. In particular, &ViewMut and &mut ViewMut
// have different method sets. A fresh input makes repeated mutations comparable.
macro_rules! fixture {
    ($x:ident, Vector, read) => {
        let owner = vector();
        let $x = Vector::borrow(owner.as_tensor(), [Role::COMPONENT])?;
    };
    ($x:ident, Matrix, read) => {
        let owner = matrix();
        let $x = Matrix::borrow(owner.as_tensor(), ROLES, Property::GENERAL)?;
    };
    ($x:ident, Family, read) => {
        let owner = family();
        let $x = F::borrow(owner.as_tensor(), MEMBERS)?;
    };
    ($x:ident, Vector, writable) => {
        let mut owner = vector().into_tensor();
        let $x = Vector::borrow((&mut owner).permute([1], Access::WRITE)?, [Role::COMPONENT])?;
    };
    ($x:ident, Matrix, writable) => {
        let mut owner = tensor();
        let $x = Matrix::borrow(
            (&mut owner).permute([1, 2], Access::WRITE)?,
            ROLES,
            Property::GENERAL,
        )?;
    };
    ($x:ident, Family, writable) => {
        let mut owner = tensor();
        let $x = F::borrow((&mut owner).permute([1, 2], Access::WRITE)?, MEMBERS)?;
    };
    ($x:ident, $receiver:ident, write) => {
        fixture!($x, $receiver, writable);
    };
    ($x:ident, View, $_mode:ident) => {
        let owner = tensor();
        let $x = owner.as_view();
    };
    ($x:ident, ViewMut, $_mode:ident) => {
        let mut owner = tensor();
        let $x = (&mut owner).permute([1, 2], Access::WRITE)?;
    };
    ($x:ident, Vector, $_mode:ident) => {
        let $x = vector();
    };
    ($x:ident, Matrix, $_mode:ident) => {
        let $x = matrix();
    };
    ($x:ident, Family, $_mode:ident) => {
        let $x = family();
    };
    ($x:ident, Tensor, $_mode:ident) => {
        let $x = tensor();
    };
}

macro_rules! result {
    ($x:ident,transfer,$op:ident($($a:expr),*)) => {
        $x.result_in(SAME_OBJ).$op($($a),*).unwrap().finish()
    };
    ($x:ident,write,$op:ident($($a:expr),*)) => {{
        let mut y=$x;
        (&mut y).result_in(SAME_OBJ).$op($($a),*)?.finish();
        y
    }};
    ($x:ident,mutate,$op:ident($($a:expr),*)) => {result!($x,write,$op($($a),*))};
    ($x:ident,$_mode:ident,$op:ident($($a:expr),*)) => {
        (&$x).result_in(NEW_OBJ).$op($($a),*)?.finish()
    };
}

macro_rules! component {
    ($r:ident,$mode:ident,$op:ident($($a:expr),*),$value:expr) => {
        case!(concat!(stringify!($r),".",stringify!($mode),".",stringify!($op)), {
            fixture!(x,$r,$mode);
            let out=black_box(result!(x,$mode,$op($($a),*)));
            assert_eq!(out.read_component(Flat(1))?, $value);
        });
    };
}

macro_rules! entries {
    ($r:ident,$mode:ident,$other:expr) => {{
        let other = $other;
        component!($r, $mode, additive_inverse(), real!(-2.));
        component!($r, $mode, complex_conjugate(), real!(2.));
        component!($r, $mode, componentwise_addition(&other, P), real!(4.));
        component!($r, $mode, componentwise_division(&other, P), real!(1.));
        component!(
            $r,
            $mode,
            componentwise_multiplication(&other, P),
            real!(4.)
        );
        component!($r, $mode, componentwise_subtraction(&other, P), real!(0.));
        component!($r, $mode, scalar_division(&real!(2.)), real!(1.));
        component!($r, $mode, scalar_multiplication(&real!(2.)), real!(4.));
    }};
}

macro_rules! local {
    ($r:ident,$mode:ident,$rank:literal) => {{
        let kernel = Tensor::new([axis()], Fill(real!(2.))).unwrap();
        component!(
            $r,
            $mode,
            convolution(&kernel, [(1, Boundary::PERIODIC)]),
            real!(12.)
        );
        component!(
            $r,
            $mode,
            stencil([Boundary::CLAMP; $rank], |v| v.offset([1; $rank])),
            real!(2.)
        );
        component!($r, $mode, map(|v| v.scalar_addition(&real!(1.))), real!(3.));
    }};
}

macro_rules! owned {
    ($r:ident,$n:literal,$other:expr) => {
        entries!($r, slot, $other);
        entries!($r, transfer, $other);
        local!($r, slot, $n);
        component!($r, new, convert(F32), scalar!(Real, F32, 2.)?);
        component!($r, transfer, convert(F32), scalar!(Real, F32, 2.)?);
        component!($r, new, copy(), real!(2.));
    };
}

macro_rules! wrappers {
    ($r:ident,$n:literal,$other:expr) => {
        owned!($r, $n, $other);
        entries!($r, read, $other);
        entries!($r, writable, $other);
        entries!($r, write, $other);
        local!($r, read, $n);
        local!($r, writable, $n);
        local!($r, write, $n);
    };
}

macro_rules! product {
    ($r:ident) => {
        component!($r, slot, matrix_vector_product(&matrix(), P), real!(12.));
        component!($r, read, matrix_vector_product(&matrix(), P), real!(12.));
        component!(
            $r,
            writable,
            matrix_vector_product(&matrix(), P),
            real!(12.)
        );
        component!($r, write, matrix_vector_product(&matrix(), P), real!(12.));
    };
}

fn vectors() {
    wrappers!(Vector, 1, vector());
    product!(Vector);
    component!(Vector, read, copy(), real!(2.));
    component!(Vector, writable, copy(), real!(2.));
    component!(Vector, new, cross_product(&vector(), P), real!(0.));
    component!(Vector, mutate, cross_product(&vector(), P), real!(0.));
    component!(
        Vector,
        new,
        outer_product(&vector(), Conjugation::NEITHER),
        real!(4.)
    );
    component!(Vector, new, extract_slice(2..=3), real!(2.));
    case!("Vector.new.inner_product", {
        assert_eq!(
            (&vector())
                .result_in(NEW_OBJ)
                .inner_product(&vector(), P, InnerProduct::EUCLIDEAN)?
                .finish(),
            real!(12.)
        );
    });
    case!(
        "Vector.new.euclidean_norm Vector.new.euclidean_normalization Vector.mutate.euclidean_normalization",
        {
            let mut v = Vector::new(axis(), Values([real!(3.), real!(4.), real!(0.)]))?;
            assert_eq!(
                (&v).result_in(NEW_OBJ).euclidean_norm()?.finish(),
                real!(5.)
            );
            let normalized = (&v).result_in(NEW_OBJ).euclidean_normalization()?.finish();
            (&mut v)
                .result_in(SAME_OBJ)
                .euclidean_normalization()?
                .finish();
            assert_eq!(normalized.read_component(Flat(2))?, real!(0.8));
            assert_eq!(v.read_component(Flat(2))?, real!(0.8));
        }
    );
}

fn matrices() {
    wrappers!(Matrix, 2, matrix());
    component!(Matrix, read, copy(), real!(2.));
    component!(Matrix, writable, copy(), real!(2.));
    component!(Matrix, new, matrix_multiplication(&matrix(), P), real!(12.));
    component!(
        Matrix,
        mutate,
        matrix_multiplication(&matrix(), P),
        real!(12.)
    );
    component!(
        Matrix,
        write,
        matrix_multiplication(&matrix(), P),
        real!(12.)
    );
    component!(Matrix, new, diagonal(P), real!(2.));
    component!(Matrix, new, transpose(Transpose::PLAIN), real!(2.));
    component!(Matrix, new, extract_slice(Block(1..=2, 1..=2)), real!(2.));
    case!("Matrix.new.trace", {
        assert_eq!((&matrix()).result_in(NEW_OBJ).trace(P)?.finish(), real!(6.));
    });
    case!("Matrix.new.determinant", {
        assert_eq!(
            (&matrix()).result_in(NEW_OBJ).determinant()?.finish(),
            real!(0.)
        );
    });
    case!("Matrix.new.frobenius_norm", {
        assert_eq!(
            (&matrix()).result_in(NEW_OBJ).frobenius_norm()?.finish(),
            real!(6.)
        );
    });
    component!(
        Matrix,
        new,
        frobenius_normalization(),
        real!(0.3333333333333333)
    );
    component!(
        Matrix,
        mutate,
        frobenius_normalization(),
        real!(0.3333333333333333)
    );
}

fn families() {
    wrappers!(Family, 2, family());
    product!(Family);
    component!(Family, new, cross_product(&family(), P), real!(0.));
    component!(Family, mutate, cross_product(&family(), P), real!(0.));
    component!(
        Family,
        new,
        extract_slice(Selection([AxisSelection::ALL, AxisSelection::ALL])),
        real!(2.)
    );
    case!("Family.new.reduce", {
        let v: V = (&family())
            .result_in(NEW_OBJ)
            .reduce(Reduction::SUM, [1])?
            .finish();
        assert_eq!(v.read_component(Flat(2))?, real!(6.));
    });
    case!("Family.new.inner_product Family.new.outer_product", {
        let f = family();
        let i = (&f)
            .result_in(NEW_OBJ)
            .inner_product::<2, 1>(&f, P, InnerProduct::EUCLIDEAN)?
            .finish();
        let o = (&f)
            .result_in(NEW_OBJ)
            .outer_product::<2, 3>(&f, Conjugation::NEITHER)?
            .finish();
        assert_eq!(i.read_component(Flat(2))?, real!(12.));
        assert_eq!(o.read_component(Flat(2))?, real!(4.));
    });
    case!(
        concat!(
            "Family.new.memberwise_l2_norm Family.new.memberwise_l2_normalization ",
            "Family.mutate.memberwise_l2_normalization",
        ),
        {
            let mut f = F::new(
                axis(),
                axis(),
                Values([real!(3.), real!(4.), real!(0.)].repeat(3)),
            )?;
            let lens = (&f).result_in(NEW_OBJ).memberwise_l2_norm::<1>()?.finish();
            assert_eq!(lens.read_component(Flat(2))?, real!(5.));
            let normalized = (&f)
                .result_in(NEW_OBJ)
                .memberwise_l2_normalization()?
                .finish();
            (&mut f)
                .result_in(SAME_OBJ)
                .memberwise_l2_normalization()?
                .finish();
            assert_eq!(normalized.read_component(Flat(2))?, real!(0.8));
            assert_eq!(f.read_component(Flat(2))?, real!(0.8));
        }
    );
    case!(
        "Family.new.matrix_multiplication Family.mutate.matrix_multiplication Family.write.matrix_multiplication",
        {
            let mut f = batch();
            let product = (&f)
                .result_in(NEW_OBJ)
                .matrix_multiplication::<_, 3, 3>(&f, P)?
                .finish();
            (&mut f)
                .result_in(SAME_OBJ)
                .matrix_multiplication(&batch(), P)?
                .finish();
            assert_eq!(product.read_component(Flat(2))?, real!(12.));
            assert_eq!(f.read_component(Flat(2))?, real!(12.));
            let mut view: Family<M, 3, ViewMut<_, _, 3>> =
                (&mut f).borrow_members(Selection([AxisSelection::ALL]), Access::WRITE)?;
            (&mut view)
                .result_in(SAME_OBJ)
                .matrix_multiplication(&batch(), P)?
                .finish();
            assert_eq!(view.read_component(Flat(2))?, real!(72.));
        }
    );
    case!(
        "Family.new.trace Family.new.determinant Family.new.diagonal Family.new.transpose",
        {
            let f = batch();
            assert_eq!(
                (&f).result_in(NEW_OBJ)
                    .trace::<1>(P)?
                    .finish()
                    .read_component(Flat(2))?,
                real!(6.)
            );
            assert_eq!(
                (&f).result_in(NEW_OBJ)
                    .determinant::<1>()?
                    .finish()
                    .read_component(Flat(2))?,
                real!(0.)
            );
            assert_eq!(
                (&f).result_in(NEW_OBJ)
                    .diagonal::<2>(P)?
                    .finish()
                    .read_component(Flat(2))?,
                real!(2.)
            );
            assert_eq!(
                (&f).result_in(NEW_OBJ)
                    .transpose(Transpose::PLAIN)?
                    .finish()
                    .read_component(Flat(2))?,
                real!(2.)
            );
        }
    );
}

macro_rules! transformations {
    ($r:ident) => {
        component!(
            $r,
            new,
            broadcast([axis(), axis(), axis()], [1, 2]),
            real!(2.)
        );
        component!($r, new, permute([2, 1]), real!(2.));
        component!($r, new, reshape([axis(), axis()]), real!(2.));
        component!($r, new, flatten(), real!(2.));
        component!(
            $r,
            new,
            frobenius_normalization(),
            real!(0.3333333333333333)
        );
        case!(concat!(stringify!($r), ".new.frobenius_norm"), {
            fixture!(x, $r, new);
            assert_eq!(
                (&x).result_in(NEW_OBJ).frobenius_norm()?.finish(),
                real!(6.)
            );
        });
        case!(concat!(stringify!($r), ".new.extract_slice"), {
            fixture!(x, $r, new);
            let s: T = (&x)
                .result_in(NEW_OBJ)
                .extract_slice(Block(1..=2, 2..=3))?
                .finish();
            assert_eq!(s.read_component(Flat(2))?, real!(2.));
            assert_eq!(s.describe().shape, [2, 2]);
        });
        case!(concat!(stringify!($r), ".new.reduce"), {
            fixture!(x, $r, new);
            let s: Tensor<_, _, 1> = (&x)
                .result_in(NEW_OBJ)
                .reduce(Reduction::SUM, [2])?
                .finish();
            assert_eq!(s.read_component(Flat(2))?, real!(6.));
        });
        case!(concat!(stringify!($r), ".new.tensor_contraction"), {
            fixture!(x, $r, new);
            let s: T = (&x)
                .result_in(NEW_OBJ)
                .tensor_contraction(&tensor(), [(2, 1)])?
                .finish();
            assert_eq!(s.read_component(Flat(2))?, real!(12.));
        });
        case!(concat!(stringify!($r), ".new.tensor_product"), {
            fixture!(x, $r, new);
            let s: Tensor<_, _, 4> = (&x).result_in(NEW_OBJ).tensor_product(&tensor())?.finish();
            assert_eq!(s.read_component(Flat(2))?, real!(4.));
        });
        case!(concat!(stringify!($r), ".new.trace"), {
            fixture!(x, $r, new);
            let s: S = (&x).result_in(NEW_OBJ).trace((1, 2), P)?.finish();
            assert_eq!(s, real!(6.));
        });
    };
}

fn tensors() {
    owned!(Tensor, 2, tensor());
    local!(Tensor, transfer, 2);
    transformations!(Tensor);
    component!(
        Tensor,
        mutate,
        tensor_contraction(&tensor(), [(2, 1)]),
        real!(12.)
    );
    component!(
        Tensor,
        mutate,
        frobenius_normalization(),
        real!(0.3333333333333333)
    );
    case!("Tensor.owned.tensor_contraction", {
        let s: T = (&tensor())
            .result_in(NEW_OBJ)
            .copy()?
            .tensor_contraction(&tensor(), [(2, 1)])?
            .finish();
        assert_eq!(s.read_component(Flat(2))?, real!(12.));
    });
    case!("Tensor.owned.tensor_product", {
        let s: Tensor<_, _, 4> = (&tensor())
            .result_in(NEW_OBJ)
            .copy()?
            .tensor_product(&tensor())?
            .finish();
        assert_eq!(s.read_component(Flat(2))?, real!(4.));
    });
    case!("Tensor.owned.trace", {
        let s: S = (&tensor())
            .result_in(NEW_OBJ)
            .copy()?
            .trace((1, 2), P)?
            .finish();
        assert_eq!(s, real!(6.));
    });
}

fn views() {
    entries!(View, new, tensor());
    local!(View, new, 2);
    transformations!(View);
    component!(View, new, copy(), real!(2.));
    component!(View, new, convert(F32), scalar!(Real, F32, 2.)?);
    entries!(ViewMut, new, tensor());
    entries!(ViewMut, mutate, tensor());
    local!(ViewMut, new, 2);
    local!(ViewMut, mutate, 2);
    transformations!(ViewMut);
    component!(ViewMut, new, copy(), real!(2.));
    component!(ViewMut, new, convert(F32), scalar!(Real, F32, 2.)?);
    component!(
        ViewMut,
        mutate,
        frobenius_normalization(),
        real!(0.3333333333333333)
    );
    component!(
        ViewMut,
        mutate,
        tensor_contraction(&tensor(), [(2, 1)]),
        real!(12.)
    );
}

fn samples() {
    let root = RandomStream::new(Seed::fixed(427)).unwrap();
    let vector_stream = root.branch("vector").unwrap();
    let matrix_stream = root.branch("matrix").unwrap();
    let family_stream = root.branch("family").unwrap();
    let tensor_stream = root.branch("tensor").unwrap();
    let law = Normal(real!(0.), StandardDeviation(real!(1.)));
    let v = || Random(&vector_stream, Draw::at(0), law);
    let m = || Random(&matrix_stream, Draw::at(0), law);
    let f = || Random(&family_stream, Draw::at(0), law);
    let t = || Random(&tensor_stream, Draw::at(0), law);
    let vector_expected = V::new(axis(), v()).unwrap();
    let matrix_expected = M::new(axis(), axis(), m(), Property::GENERAL).unwrap();
    let family_expected = F::new(axis(), axis(), f()).unwrap();
    let tensor_expected = T::new([axis(), axis()], t()).unwrap();
    component!(
        Vector,
        slot,
        sample_from(v()),
        vector_expected.read_component(Flat(1))?
    );
    component!(
        Matrix,
        slot,
        sample_from(m()),
        matrix_expected.read_component(Flat(1))?
    );
    component!(
        Family,
        slot,
        sample_from(f()),
        family_expected.read_component(Flat(1))?
    );
    component!(
        Tensor,
        slot,
        sample_from(t()),
        tensor_expected.read_component(Flat(1))?
    );
    component!(
        ViewMut,
        mutate,
        sample_from(t()),
        tensor_expected.read_component(Flat(1))?
    );
}

pub fn check() {
    vectors();
    matrices();
    families();
    tensors();
    views();
    samples();
}

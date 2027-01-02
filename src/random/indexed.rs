//! Explicit raw addresses have no implicit axis tuple or mutable cursor.
use super::{
    Component, Items, Namespace, RandomStream, engine::SplitPrefix, generator::Generator, invalid,
};
use crate::{
    Result, Runtime,
    accelerator::{self, Route},
    policy,
};

/// Reusable explicit SplitMix64 coordinates on a root stream.
/// Read words in any order, including repeated or rejected samples.
pub struct IndexedWords<'a> {
    _root: &'a RandomStream,
    prefix: SplitPrefix,
}

impl RandomStream {
    /// Prepare the seed, step and namespace once for raw word access.
    /// This leaves the stream's ordinary sampling axes and cursor unchanged.
    pub fn indexed(&self, step: u64, domain: impl Into<Namespace>) -> Result<IndexedWords<'_>> {
        Runtime::active()?;
        if self.info.generator != Generator::SplitMix64 || !self.info.path.is_empty() {
            return Err(invalid(
                "explicit coordinates require a positional SplitMix64 root",
            ));
        }
        Ok(IndexedWords {
            _root: self,
            prefix: SplitPrefix::new(self.info.seed, step, domain.into().resolve()?),
        })
    }
}

impl Items {
    pub(super) fn validate(&self, len: usize) -> Result<()> {
        let Items(first, count) = *self;
        if count == 0
            || first
                .checked_add(len.saturating_sub(1) as u64 / count)
                .is_none()
        {
            return Err(invalid("invalid direct coordinates"));
        }
        Ok(())
    }
}

fn enter() -> Result<policy::Scope> {
    Runtime::active()?;
    accelerator::enter(policy::selection(), Route::Host("indexed_words"))
}

/// Borrowed CPU word access within one admitted calculation. The reference
/// cannot escape its callback or be moved onto an unadmitted thread.
pub struct PreparedWords<'a> {
    prefix: &'a SplitPrefix,
    local: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl PreparedWords<'_> {
    /// Read the addressed word without repeating runtime admission.
    #[inline]
    pub fn word(&self, address: Component) -> u64 {
        self.prefix.word(address)
    }
}

impl IndexedWords<'_> {
    /// Admit a sequence of irregular word reads once under the current CPU grant.
    pub fn with_words<A>(&self, read: impl FnOnce(&PreparedWords<'_>) -> Result<A>) -> Result<A> {
        let _scope = enter()?;
        crate::runtime::run("indexed_words", None, "u64", 1, || {
            read(&PreparedWords {
                prefix: &self.prefix,
                local: std::marker::PhantomData,
            })
        })
    }

    /// Return one raw word at a zero-based item, component and local word index.
    #[inline]
    pub fn word(&self, address: Component) -> Result<u64> {
        self.with_words(|words| Ok(words.word(address)))
    }

    /// Fill a caller's buffer in item-major order from local word zero.
    /// No tensor is allocated. A partial final item is permitted.
    pub fn fill(&self, items: Items, output: &mut [u64]) -> Result<()> {
        let _scope = enter()?;
        crate::runtime::run("indexed_words", None, "u64", output.len(), || {
            items.validate(output.len())?;
            let Items(first, count) = items;
            crate::cpu::blocks(output, crate::cpu::GRAIN, 32, |start, block| {
                for (offset, word) in block.iter_mut().enumerate() {
                    let index = (start + offset) as u64;
                    *word = self
                        .prefix
                        .word(Component(first + index / count, index % count, 0));
                }
                Ok(())
            })
        })
    }
}

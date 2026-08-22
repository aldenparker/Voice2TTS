//! The channels between stages, with their policy in the type.
//!
//! # Two kinds of link, and the difference matters
//!
//! **A stage link** — [`link`] — is bounded at two and blocking. It carries
//! whole sentences somebody said out loud, and there is no depth at which
//! dropping one is right: a person who said something and heard nothing will
//! say it again, which is worse than waiting.
//!
//! Bounded matters as much as blocking. An unbounded queue in front of a slow
//! stage does not prevent the backlog, it hides it — 0.7 had one, and a machine
//! that fell behind accumulated minutes of speech that then all came out.
//!
//! **A news link** — [`news`] — is bounded much deeper and never blocks. It
//! carries observations, and an interface that has stopped reading must not be
//! able to wedge the audio path by not looking.
//!
//! Its depth was measured rather than picked. At two, a stage that failed five
//! times filled the link with "restarting" and the "has stopped" that followed
//! them — the one thing a user actually needs told — was the one that got
//! dropped. A test caught that; nothing in 0.7 would have.
//!
//! # Closing is a message, not a failure
//!
//! A stage stops when its input closes. That is how the whole graph shuts down:
//! drop the first sender and each stage in turn finishes what it has, sees an
//! empty closed channel, and returns. Nothing has to be told to stop, and there
//! is no order to get wrong.

use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::time::Duration;

/// How many items a link holds before its sender waits.
///
/// Two. One being worked on and one waiting is enough to keep the next stage
/// busy; more would only build a backlog that has to come out of somebody's
/// mouth eventually.
const DEPTH: usize = 2;

/// The sending end of a link between stages.
///
/// Sending blocks when the far stage is behind, which is the point.
#[derive(Debug)]
#[non_exhaustive]
pub struct Sender<T> {
    inner: SyncSender<T>,
}

/// The receiving end of a link between stages.
#[derive(Debug)]
#[non_exhaustive]
pub struct Inbox<T> {
    inner: Receiver<T>,
}

/// How many observations a news link holds.
///
/// Deep enough that a stage which fails its full run of retries can report
/// every one of them *and* the give-up that follows, with an interface polling
/// only a few times a second. See the module documentation for what a shallow
/// one lost.
const NEWS_DEPTH: usize = 256;

/// Make a link between two stages: bounded at two, and blocking.
#[must_use]
pub fn link<T>() -> (Sender<T>, Inbox<T>) {
    let (inner, receiving) = std::sync::mpsc::sync_channel(DEPTH);
    (Sender { inner }, Inbox { inner: receiving })
}

/// Make a link for observations: deep, and never blocking.
#[must_use]
pub fn news<T>() -> (Sender<T>, Inbox<T>) {
    let (inner, receiving) = std::sync::mpsc::sync_channel(NEWS_DEPTH);
    (Sender { inner }, Inbox { inner: receiving })
}

impl<T> Clone for Sender<T> {
    /// Several stages may feed one. The typed-to-speak box and the recogniser
    /// both produce text to say, and they are different threads.
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

/// What happened to something a stage tried to hand on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handed {
    /// The next stage took it.
    On,
    /// The next stage has stopped, so there is nobody to take it.
    ///
    /// Not a failure to report as one: it is what every stage sees while the
    /// app is shutting down.
    NobodyLeft,
}

impl<T> Sender<T> {
    /// Hand something on, waiting if the next stage is behind.
    ///
    /// Waiting is the design. See the module documentation.
    pub fn hand_on(&self, item: T) -> Handed {
        match self.inner.send(item) {
            Ok(()) => Handed::On,
            Err(_gone) => Handed::NobodyLeft,
        }
    }

    /// Hand something on only if it fits right now.
    ///
    /// For the one caller that must not block: an interface thread offering
    /// typed text should give the user an answer, not freeze while a sentence
    /// is being synthesised.
    ///
    /// # Errors
    ///
    /// The item back, so the caller can say "busy, try again" with the text
    /// still in hand rather than having lost it.
    pub fn offer(&self, item: T) -> Result<(), T> {
        match self.try_hand_on(item) {
            Offered::Taken => Ok(()),
            Offered::Full(back) | Offered::NobodyLeft(back) => Err(back),
        }
    }

    /// Hand something on only if it fits right now, and say why not if not.
    ///
    /// For a stage that must not wait and must not mistake a full link for a
    /// closed one: the streaming stage keeps its own outbox, tries again on
    /// the next lap when the link is merely full, and finishes when nobody is
    /// left to take anything.
    pub fn try_hand_on(&self, item: T) -> Offered<T> {
        match self.inner.try_send(item) {
            Ok(()) => Offered::Taken,
            Err(TrySendError::Full(back)) => Offered::Full(back),
            Err(TrySendError::Disconnected(back)) => Offered::NobodyLeft(back),
        }
    }
}

/// What became of an item offered without waiting.
///
/// The item comes back in the two cases it was not taken, so the caller still
/// has it: a full link is "later", a closed one is "never".
#[derive(Debug)]
pub enum Offered<T> {
    /// The next stage has it.
    Taken,
    /// The link is full; the item is back with the caller to try again.
    Full(T),
    /// Every receiver has gone; the item is back, and there will be no later.
    NobodyLeft(T),
}

impl<T> Inbox<T> {
    /// Wait for the next item.
    ///
    /// `None` means every sender has gone, which is how a stage learns to
    /// finish. It is not an error and is not logged as one.
    pub fn next(&self) -> Option<T> {
        self.inner.recv().ok()
    }

    /// Wait for the next item, but not for ever.
    ///
    /// Used by a stage that also has to do something periodically — check
    /// whether its device is still there, for instance. `Waited::Nothing` is
    /// the ordinary case and means "go round again".
    pub fn next_within(&self, patience: Duration) -> Waited<T> {
        use std::sync::mpsc::RecvTimeoutError;
        match self.inner.recv_timeout(patience) {
            Ok(item) => Waited::Got(item),
            Err(RecvTimeoutError::Timeout) => Waited::Nothing,
            Err(RecvTimeoutError::Disconnected) => Waited::Closed,
        }
    }

    /// Take anything waiting without blocking at all.
    pub fn take_ready(&self) -> Vec<T> {
        self.inner.try_iter().collect()
    }
}

/// What a bounded wait produced.
///
/// Three outcomes, not `Option<Option<T>>`. The difference between "nothing
/// yet" and "nothing ever again" decides whether a stage loops or returns, and
/// getting it backwards is a thread that never stops or one that stops early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waited<T> {
    /// Something arrived.
    Got(T),
    /// Nothing arrived in time. Go round again.
    Nothing,
    /// Every sender has gone. Finish.
    Closed,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_goes_in_comes_out() {
        let (sending, inbox) = link::<u8>();
        assert_eq!(sending.hand_on(7), Handed::On);
        assert_eq!(inbox.next(), Some(7));
    }

    /// The shutdown mechanism. Dropping the sender is how a stage is told to
    /// finish, and it has to be distinguishable from "nothing yet".
    #[test]
    fn a_closed_link_ends_rather_than_waiting() {
        let (sending, inbox) = link::<u8>();
        drop(sending);
        assert_eq!(inbox.next(), None);
        assert_eq!(inbox.next_within(Duration::from_millis(1)), Waited::Closed);
    }

    /// And an open link that is merely quiet says so differently, or a stage
    /// would stop the first time nobody spoke.
    #[test]
    fn a_quiet_link_is_not_a_closed_one() {
        let (sending, inbox) = link::<u8>();
        assert_eq!(inbox.next_within(Duration::from_millis(1)), Waited::Nothing);
        drop(sending);
    }

    /// Sending blocks when the far stage is behind. Proved by filling the link
    /// and watching a non-blocking offer be refused.
    #[test]
    fn a_full_link_holds_the_sender_up() {
        let (sending, inbox) = link::<u8>();
        for item in 0..DEPTH {
            assert_eq!(sending.hand_on(u8::try_from(item).unwrap_or(0)), Handed::On);
        }
        assert_eq!(sending.offer(99), Err(99), "the depth is not what it says");
        assert!(inbox.next().is_some());
        assert_eq!(sending.offer(99), Ok(()), "room again once one is taken");
    }

    /// A refused offer gives the item back. An interface that loses what
    /// somebody typed because the engine was busy is worse than one that says
    /// "busy".
    #[test]
    fn a_refused_offer_hands_the_item_back() {
        let (sending, _inbox) = link::<String>();
        for _ignored in 0..DEPTH {
            let _sent = sending.offer("waiting".to_owned());
        }
        let refused = sending.offer("mine".to_owned());
        assert_eq!(refused, Err("mine".to_owned()), "the text was lost");
    }

    /// Sending into a link nobody is listening to is shutdown, not a fault.
    #[test]
    fn sending_to_a_stopped_stage_is_not_a_failure() {
        let (sending, inbox) = link::<u8>();
        drop(inbox);
        assert_eq!(sending.hand_on(1), Handed::NobodyLeft);
    }
}

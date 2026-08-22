//! The review stage: nothing unapproved reaches the voice.

use std::time::{Duration, Instant};

use voice2tts_core::units::ReviewTimeout;

use super::{Reporter, Shared, ToSpeak, wait_once};
use crate::events::{Event, Stage, Ticket};
use crate::link::{Handed, Inbox, Sender, Waited};

/// What a person decided about one utterance.
///
/// An enum rather than an `Option<String>`: "no text" and "do not say it" are
/// different answers, and 0.7 conflated them — a review that timed out
/// discarded the words while a review whose hook *failed* spoke them
/// unreviewed. Two paths through one feature, opposite outcomes, neither
/// reported.
///
/// Both variants carry a [`Ticket`], because an answer that does not say which
/// review it is about can be applied to the wrong one. See [`Ticket`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Say this. Possibly edited, which is the point of showing it.
    Say {
        /// Which review this answers.
        ticket: Ticket,
        /// What to say, as the person left it.
        text: String,
    },
    /// Do not say it.
    Discard {
        /// Which review this answers.
        ticket: Ticket,
    },
}

impl Verdict {
    /// Which review this is about.
    #[must_use]
    pub const fn ticket(&self) -> Ticket {
        match *self {
            Self::Say { ticket, .. } | Self::Discard { ticket } => ticket,
        }
    }
}

/// Hold each utterance until somebody approves it, or the wait runs out.
///
/// # Why the deadline lives here and not in the window
///
/// Because a window can be closed, hidden behind a full-screen game, or
/// wedged, and the graph must not wait on it for ever. 0.7 put the wait in the
/// interface with `threading.Event.wait(timeout)`, and a `review_timeout_s` of
/// zero — which its own settings file allowed — meant *no timeout at all*. The
/// one feature whose purpose is that nothing unreviewed is spoken held the
/// whole pipeline open until the app was killed.
///
/// [`voice2tts_core::units::ReviewTimeout`] cannot be zero, and the wait is
/// here, in a stage that reports what it did either way.
///
/// # Silence means do not say it
///
/// A review nobody answered discards the text. That is the only safe default:
/// the feature exists for the case where saying the wrong thing matters, and
/// somebody who has walked away from the machine has not approved anything.
///
/// # Shutdown does not wait for the answer
///
/// The wait ticks rather than sleeping the whole timeout out, so a stop —
/// the flag, or the verdict channel closing — is noticed within a tick
/// rather than after up to ten minutes. Either way the utterance under
/// review is discarded *and reported*: an app that quits over an open review
/// has not approved anything either.
pub fn review(
    patience: ReviewTimeout,
    shared: &Shared,
    tell: &Reporter,
    inbox: &Inbox<ToSpeak>,
    verdicts: &Inbox<Verdict>,
    out: &Sender<ToSpeak>,
) {
    reviewing(patience, shared, tell, inbox, verdicts, out);
    // The session is over. Every sentence still queued here has a history
    // row saying "waiting", and the row is told, not left waiting for ever.
    for left in inbox.take_ready() {
        tell.say(Event::NotSaid {
            stage: Stage::Review,
            text: left.text().to_owned(),
            why: "the app stopped before it could be reviewed".to_owned(),
        });
    }
}

/// The review loop, until the app stops or the composer has gone.
fn reviewing(
    patience: ReviewTimeout,
    shared: &Shared,
    tell: &Reporter,
    inbox: &Inbox<ToSpeak>,
    verdicts: &Inbox<Verdict>,
    out: &Sender<ToSpeak>,
) {
    let waiting = Duration::from_secs(u64::from(patience.into_inner()));
    let mut ticket = Ticket::first();

    while !shared.stopping() {
        let Waited::Got(wanted) = wait_once(inbox, shared) else {
            break;
        };
        if shared.is_discarded(wanted.since()) {
            tell.say(Event::NotSaid {
                stage: Stage::Review,
                text: wanted.text().to_owned(),
                why: "dropped at your request".to_owned(),
            });
            continue;
        }

        ticket = ticket.next();
        tell.say(Event::Reviewing {
            ticket,
            text: wanted.text().to_owned(),
            language: wanted.language(),
        });

        let deadline = Instant::now().checked_add(waiting);
        let decided = loop {
            let left = deadline
                .map_or(waiting, |end| end.saturating_duration_since(Instant::now()));
            if left.is_zero() {
                break None;
            }
            if shared.stopping() {
                stopped_over(tell, &wanted);
                return;
            }
            // "Drop what is waiting" takes the review on screen with it: the
            // modal is a queue of one, and a person clearing the backlog
            // does not want to answer a question about part of it.
            if shared.is_discarded(wanted.since()) {
                break None;
            }
            // One tick at a time, not the whole `left`: a stop request must
            // not sit behind a ten-minute wait for an answer.
            match verdicts.next_within(left.min(super::LISTEN_TICK)) {
                // An answer about a review that is no longer on screen: a
                // double click, or a decision that landed just after its own
                // timeout. Ignored by NAME rather than by timing, because
                // timing cannot tell the two apart -- see `Ticket`.
                Waited::Got(one) if one.ticket() != ticket => {
                    tracing::debug!(
                        "an answer arrived about a review that had already passed"
                    );
                }
                Waited::Got(one) => break Some(one),
                Waited::Nothing => {}
                // The interface is gone. Everything after this would wait the
                // full timeout and then discard, which is a slow shutdown --
                // and the utterance on screen is discarded, which has to be
                // said, not just done.
                Waited::Closed => {
                    stopped_over(tell, &wanted);
                    return;
                }
            }
        };

        let Some(decided) = decided else {
            let why = if shared.is_discarded(wanted.since()) {
                "dropped at your request".to_owned()
            } else {
                format!("nobody approved it within {} s", patience.into_inner())
            };
            tell.say(Event::NotSaid {
                stage: Stage::Review,
                text: wanted.text().to_owned(),
                why,
            });
            continue;
        };

        match decided {
            // Approved, and then emptied: the person deleted the words rather
            // than pressing discard. An empty sentence handed to the voice
            // is a "could not say it" from the voice, about nothing -- the
            // composer refuses the same emptiness, and so does this.
            Verdict::Say { ticket: _, text } if text.trim().is_empty() => {
                tell.say(Event::NotSaid {
                    stage: Stage::Review,
                    text: wanted.text().to_owned(),
                    why: "approved with the text emptied".to_owned(),
                });
            }
            Verdict::Say { ticket: _, text } => {
                let handed = out.hand_on(ToSpeak::new(
                    text,
                    wanted.language(),
                    wanted.source(),
                    wanted.since(),
                ));
                if handed == Handed::NobodyLeft {
                    break;
                }
            }
            Verdict::Discard { ticket: _ } => {
                tell.say(Event::NotSaid {
                    stage: Stage::Review,
                    text: wanted.text().to_owned(),
                    why: "discarded".to_owned(),
                });
            }
        }
    }
}

/// Report the review that was on screen when the app stopped.
///
/// Its own function because two exits share it, and the one that forgot the
/// message was a shipped bug: the utterance vanished without a word.
fn stopped_over(tell: &Reporter, wanted: &ToSpeak) {
    tell.say(Event::NotSaid {
        stage: Stage::Review,
        text: wanted.text().to_owned(),
        why: "the app stopped before anybody answered".to_owned(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice2tts_core::language::{Language, Spoken};

    use crate::events::Source;

    /// Every end of a running review stage: what goes in, what the person
    /// answers, what comes out, what was said about it, the stop flag, and the
    /// thread to join.
    type Reviewing = (
        Sender<ToSpeak>,
        Sender<Verdict>,
        Inbox<ToSpeak>,
        Inbox<Event>,
        Shared,
        std::thread::JoinHandle<()>,
    );

    /// A review stage running on its own thread.
    fn reviewing(patience: u16) -> Reviewing {
        let shared = Shared::new();
        let (say, news) = crate::link::news::<Event>();
        let tell = Reporter::new(say);
        let (into, waiting) = crate::link::link::<ToSpeak>();
        let (answer, answers) = crate::link::link::<Verdict>();
        let (out, spoken) = crate::link::link::<ToSpeak>();
        let held = ReviewTimeout::try_new(patience).expect("a legal timeout");
        let running = shared.clone();
        let thread = std::thread::spawn(move || {
            review(held, &running, &tell, &waiting, &answers, &out);
        });
        (into, answer, spoken, news, shared, thread)
    }

    fn ready(text: &str) -> ToSpeak {
        ToSpeak::new(
            text.to_owned(),
            Spoken::new(Language::English),
            Source::Microphone,
            Instant::now(),
        )
    }

    /// Wait for the review to appear, and take the ticket it was stamped with.
    ///
    /// The interface does exactly this: it does not invent a ticket, it keeps
    /// the one it was given.
    fn ticket_of(news: &Inbox<Event>) -> Ticket {
        for _attempt in 0_u8..50 {
            for one in news.take_ready() {
                if let Event::Reviewing { ticket, .. } = one {
                    return ticket;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("no review was ever announced");
    }

    /// The ordinary case, and the reason the text is editable: what comes out
    /// is what was approved, not what went in.
    #[test]
    fn approving_speaks_what_was_approved_rather_than_what_arrived() {
        let (into, answer, spoken, news, shared, thread) = reviewing(10);
        assert_eq!(into.hand_on(ready("teh cat")), Handed::On);
        let ticket = ticket_of(&news);
        assert_eq!(
            answer.hand_on(Verdict::Say {
                ticket,
                text: "the cat".to_owned(),
            }),
            Handed::On
        );

        let Waited::Got(said) = spoken.next_within(Duration::from_secs(2)) else {
            panic!("the approved text never reached the voice");
        };
        assert_eq!(said.text(), "the cat");

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }

    /// The 0.7 bug, as a test. A review nobody answers must discard the words
    /// **and say so** — not speak them, and not wait for ever. `wait(0)` meant
    /// no timeout at all, and the pipeline stayed open until the app was
    /// killed.
    #[test]
    fn a_review_nobody_answers_discards_the_words_and_says_so() {
        let (into, _answer, spoken, news, shared, thread) = reviewing(1);
        assert_eq!(into.hand_on(ready("something private")), Handed::On);

        assert_eq!(
            spoken.next_within(Duration::from_millis(1800)),
            Waited::Nothing,
            "an unanswered review must not reach the voice"
        );
        let said: Vec<String> = news.take_ready().iter().map(ToString::to_string).collect();
        assert!(
            said.iter().any(|line| line.contains("not said")),
            "silence has to be reported: {said:?}"
        );

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }

    /// Discarding is an answer, and a different one from a timeout. 0.7 had
    /// two paths through this feature with opposite outcomes and no message.
    #[test]
    fn discarding_reports_something_different_from_running_out_of_time() {
        let (into, answer, spoken, news, shared, thread) = reviewing(30);
        assert_eq!(into.hand_on(ready("no thanks")), Handed::On);
        let ticket = ticket_of(&news);
        assert_eq!(answer.hand_on(Verdict::Discard { ticket }), Handed::On);

        assert_eq!(
            spoken.next_within(Duration::from_millis(500)),
            Waited::Nothing,
            "a discarded utterance must not be spoken"
        );
        let said: Vec<String> = news.take_ready().iter().map(ToString::to_string).collect();
        assert!(
            said.iter().any(|line| line.contains("discarded")),
            "{said:?}"
        );

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }

    /// The shutdown bug, as a test. Stopping while a review waits for its
    /// answer must not park Save or quit behind the review timeout — ten
    /// minutes at the maximum setting — and the utterance on screen has to be
    /// reported discarded, not silently dropped.
    #[test]
    fn stopping_mid_review_returns_promptly_and_says_so() {
        let (into, _answer, _spoken, news, shared, thread) = reviewing(600);
        assert_eq!(into.hand_on(ready("still on screen")), Handed::On);
        let _shown = ticket_of(&news);

        let asked = Instant::now();
        shared.stop();
        drop(into);
        let _joined = thread.join();
        assert!(
            asked.elapsed() < Duration::from_secs(1),
            "stopping waited {:?} on an unanswered review",
            asked.elapsed()
        );

        let said: Vec<String> = news.take_ready().iter().map(ToString::to_string).collect();
        assert!(
            said.iter()
                .any(|line| line.contains("before anybody answered")),
            "the discarded review went unreported: {said:?}"
        );
    }

    /// The same promise when the interface disappears instead: the verdict
    /// channel closing is how `Running::stop` wakes this stage.
    #[test]
    fn a_closed_verdict_channel_ends_the_wait_and_says_so() {
        let (into, answer, _spoken, news, shared, thread) = reviewing(600);
        assert_eq!(into.hand_on(ready("still on screen")), Handed::On);
        let _shown = ticket_of(&news);

        let asked = Instant::now();
        drop(answer);
        let _joined = thread.join();
        assert!(
            asked.elapsed() < Duration::from_secs(1),
            "the closed channel was not noticed for {:?}",
            asked.elapsed()
        );
        let said: Vec<String> = news.take_ready().iter().map(ToString::to_string).collect();
        assert!(
            said.iter()
                .any(|line| line.contains("before anybody answered")),
            "{said:?}"
        );

        shared.stop();
        drop(into);
    }

    /// The reason answers are named. An answer about a review that has already
    /// passed must not approve the next utterance — and no amount of waiting
    /// or draining can tell those apart, which is why the ticket exists.
    #[test]
    fn an_answer_about_an_earlier_review_does_not_approve_this_one() {
        let (into, answer, spoken, news, shared, thread) = reviewing(1);
        assert_eq!(into.hand_on(ready("the first thing")), Handed::On);
        let first = ticket_of(&news);

        // Nobody answers, so the first review times out.
        assert_eq!(
            spoken.next_within(Duration::from_millis(1600)),
            Waited::Nothing
        );

        // The answer arrives late, naming a review that is no longer on
        // screen, just as the next utterance is being reviewed.
        assert_eq!(into.hand_on(ready("the second thing")), Handed::On);
        assert_eq!(
            answer.hand_on(Verdict::Say {
                ticket: first,
                text: "approved earlier".to_owned(),
            }),
            Handed::On
        );

        assert_eq!(
            spoken.next_within(Duration::from_millis(1600)),
            Waited::Nothing,
            "a stale answer approved an utterance nobody had looked at"
        );

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }
}

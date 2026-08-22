//! The composing stage: what was said in, what to say out.

use voice2tts_core::language::Spoken;
use voice2tts_core::substitutions::Substituter;
use voice2tts_models::translate::Chain;

use super::{Reporter, Said, Shared, ToSpeak, wait_once};
use crate::events::{Doing, Event, Stage};
use crate::link::{Handed, Inbox, Sender, Waited};

/// Everything the composing stage needs: the two substitution lists, the
/// translation chain when there is one, and the language the words come out in.
#[derive(Debug)]
#[non_exhaustive]
pub struct Composing {
    source_rules: Substituter,
    target_rules: Substituter,
    /// The chain, when translation is by downloaded models.
    ///
    /// `None` covers both "translation is off" and "the recogniser does it" —
    /// which look identical from here, because in both cases the words arriving
    /// are already in the language they will be spoken in.
    chain: Option<Chain>,
    /// What language the words come out in.
    ///
    /// Worked out once, by the plan, rather than by this stage. Deciding it
    /// here would be a second place that reasons about languages, which is
    /// exactly what [`voice2tts_core::plan`] exists to prevent.
    speaking: Spoken,
}

impl Composing {
    /// The two rule lists and the chain, in the order they run: source rules
    /// correct what was misheard, translation carries the corrected words
    /// across, and target rules correct what the voice says badly.
    #[must_use]
    pub const fn new(
        source_rules: Substituter,
        target_rules: Substituter,
        chain: Option<Chain>,
        speaking: Spoken,
    ) -> Self {
        Self {
            source_rules,
            target_rules,
            chain,
            speaking,
        }
    }
}

/// Apply the rules and hand on something to say.
pub fn compose(
    what: &Composing,
    shared: &Shared,
    tell: &Reporter,
    inbox: &Inbox<Said>,
    out: &Sender<ToSpeak>,
) {
    while !shared.stopping() {
        let Waited::Got(said) = wait_once(inbox, shared) else {
            break;
        };
        if shared.is_discarded(said.since()) {
            tell.say(Event::NotSaid {
                stage: Stage::Compose,
                text: said.text().to_owned(),
                why: "dropped at your request".to_owned(),
            });
            continue;
        }

        // Source rules first: they correct the words that were actually said,
        // so they have to run before anything translates them. A translator
        // handed a misheard name carries the mistake across faithfully.
        let corrected = what.source_rules.apply(said.text());

        // Then translation, if that is how this is set up. Translating a
        // sentence takes long enough to be worth reporting -- it is the one
        // piece of work this stage does that anybody can feel.
        let carried = match what.chain.as_ref() {
            None => corrected,
            Some(chain) => {
                tell.say(Event::Now {
                    stage: Stage::Compose,
                    doing: Doing::Thinking,
                });
                let translated = chain.translate(&corrected);
                tell.say(Event::Now {
                    stage: Stage::Compose,
                    doing: Doing::Idle,
                });
                match translated {
                    Ok(translated) => translated,
                    Err(why) => {
                        // One sentence lost, not a dead stage: the next may be
                        // fine. Said out loud rather than falling back to the
                        // source text, which is what 0.7's `pipeline.py:965` did —
                        // so a user heard their own words in the wrong language
                        // with no message at all. `NotSaid`, not `Recovering`:
                        // nothing is restarting, a sentence was lost.
                        tracing::warn!(%why, "nothing was translated");
                        tell.say(Event::NotSaid {
                            stage: Stage::Compose,
                            text: corrected,
                            why: format!("it could not be translated: {why}"),
                        });
                        continue;
                    }
                }
            }
        };

        // Target rules last: pronunciation is a property of the output
        // language, so an English list applied to German output is nonsense.
        let language = what.speaking;
        let ready = what.target_rules.apply(&carried);

        if ready.trim().is_empty() {
            tell.say(Event::HeardNothing {
                why: format!("the substitution rules removed all of {:?}", said.text()),
            });
            continue;
        }

        // Said out loud the moment the words exist: the history shows them
        // now, and fills in how they were spoken -- or not -- later.
        tell.say(Event::Composed {
            text: ready.clone(),
            language,
            source: said.source(),
            heard: said.text().to_owned(),
        });
        if out.hand_on(ToSpeak::new(ready, language, said.source(), said.since()))
            == Handed::NobodyLeft
        {
            break;
        }
    }

    // The session is over. What had reached this stage and not been composed
    // is said so, not dropped: it never had a history row, and this is how
    // it gets one.
    for left in inbox.take_ready() {
        tell.say(Event::NotSaid {
            stage: Stage::Compose,
            text: left.text().to_owned(),
            why: "the app stopped before it could be composed".to_owned(),
        });
    }
}

//! One worker-thread pattern instead of three hand-rolled ones.
//!
//! The loopback test, the update check and the first-run download all had
//! the same shape — spawn a named thread, hold a receiver, poll it every
//! tick — copied three times, and only two of the copies handled the thread
//! dying. The third left the window saying "Fetching…" with the button
//! disabled forever. A [`Job`] is that shape once, with the dying handled.

use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

/// One background job the interface may have running.
pub(super) struct Job<T> {
    /// The thread's name, for the debugger and the log.
    name: &'static str,
    waiting: Option<Receiver<T>>,
}

/// What polling a [`Job`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Polled<T> {
    /// No job is running.
    Idle,
    /// It is still working.
    Running,
    /// It said something. The job stays live until [`Job::done`] — a
    /// first-run download says many things before it finishes.
    Got(T),
    /// The thread died without answering. The job is cleared; the caller
    /// owes the person a sentence, because a button that stays disabled
    /// forever is how this bug looked from the outside.
    Died,
}

impl<T: Send + 'static> Job<T> {
    /// A job that is not running.
    pub(super) const fn named(name: &'static str) -> Self {
        Self {
            name,
            waiting: None,
        }
    }

    /// Whether the job is currently running.
    pub(super) const fn is_running(&self) -> bool {
        self.waiting.is_some()
    }

    /// Start the job on a named worker thread, unless one is already going.
    ///
    /// `work` gets the sender; dropping it — including by panicking — is what
    /// [`Job::poll`] reports as [`Polled::Died`].
    ///
    /// # Errors
    ///
    /// What the operating system said when it could not start a thread. The
    /// caller shows it: a button that did nothing is the 0.7 shape.
    pub(super) fn start<W>(&mut self, work: W) -> Result<(), String>
    where
        W: FnOnce(Sender<T>) + Send + 'static,
    {
        if self.waiting.is_some() {
            return Ok(());
        }
        let (told, waiting) = channel();
        std::thread::Builder::new()
            .name(self.name.to_owned())
            .spawn(move || work(told))
            .map_err(|why| why.to_string())?;
        self.waiting = Some(waiting);
        Ok(())
    }

    /// Take one message, if there is one.
    pub(super) fn poll(&mut self) -> Polled<T> {
        let Some(waiting) = self.waiting.as_ref() else {
            return Polled::Idle;
        };
        match waiting.try_recv() {
            Ok(said) => Polled::Got(said),
            Err(TryRecvError::Empty) => Polled::Running,
            Err(TryRecvError::Disconnected) => {
                self.waiting = None;
                Polled::Died
            }
        }
    }

    /// The job finished on its own terms; stop polling it.
    pub(super) fn done(&mut self) {
        self.waiting = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `setup_moved` bug, as a test: a worker that dies without
    /// answering must be reported, not polled forever with the button
    /// disabled.
    #[test]
    fn a_job_whose_thread_dies_says_so_once() {
        let mut job: Job<String> = Job::named("test-dies");
        job.start(|_told| {
            // Dropping the sender without sending is exactly what a panic
            // does to it.
        })
        .expect("a thread");

        let mut saw_death = false;
        for _patience in 0..200_u32 {
            match job.poll() {
                Polled::Died => {
                    saw_death = true;
                    break;
                }
                Polled::Running => std::thread::sleep(std::time::Duration::from_millis(5)),
                Polled::Idle | Polled::Got(_) => break,
            }
        }
        assert!(saw_death, "the death was never reported");
        assert!(
            matches!(job.poll(), Polled::Idle),
            "it kept polling a corpse"
        );
    }

    /// The ordinary case: an answer arrives, the job is done, polling goes
    /// quiet.
    #[test]
    fn an_answer_arrives_and_the_job_ends() {
        let mut job: Job<u32> = Job::named("test-answers");
        job.start(|told| {
            let _sent = told.send(42);
        })
        .expect("a thread");

        let mut answer = None;
        for _patience in 0..200_u32 {
            match job.poll() {
                Polled::Got(said) => {
                    answer = Some(said);
                    job.done();
                    break;
                }
                Polled::Running => std::thread::sleep(std::time::Duration::from_millis(5)),
                Polled::Idle | Polled::Died => break,
            }
        }
        assert_eq!(answer, Some(42));
        assert!(!job.is_running());
    }

    /// Starting twice is one job, not two threads racing to answer.
    #[test]
    fn a_running_job_is_not_started_again() {
        let mut job: Job<u32> = Job::named("test-once");
        job.start(|told| {
            std::thread::sleep(std::time::Duration::from_millis(50));
            let _sent = told.send(1);
        })
        .expect("a thread");
        assert!(job.is_running());
        job.start(|told| {
            let _sent = told.send(2);
        })
        .expect("a no-op");
        let mut first = None;
        for _patience in 0..200_u32 {
            match job.poll() {
                Polled::Got(said) => {
                    first = Some(said);
                    break;
                }
                Polled::Running => std::thread::sleep(std::time::Duration::from_millis(5)),
                Polled::Idle | Polled::Died => break,
            }
        }
        assert_eq!(first, Some(1), "the second start replaced the first job");
    }
}

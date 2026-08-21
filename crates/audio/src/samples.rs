//! The three lossy numeric conversions audio actually needs.
//!
//! `clippy::as_conversions` and `clippy::cast_precision_loss` are on everywhere
//! in this workspace, and rightly: `as` silently truncates, wraps and changes
//! sign, and almost every use of it is somebody not having thought about which
//! of those they wanted.
//!
//! Sample conversion is the exception, and it is a narrow one. Turning a 16-bit
//! integer into a float **is** a lossy conversion — that is the whole operation,
//! not a side effect of it. Writing it out with `TryFrom` and a fallback would
//! not make it less lossy; it would make it longer and hide the one line that
//! matters.
//!
//! So the lints are silenced here, in three functions, each of which says what
//! it does at the boundaries. Nowhere else in `audio` casts anything.

/// Turn an integer sample into a float in `[-1, 1]`.
///
/// `bits` is the file's bit depth. The divisor is the largest magnitude that
/// depth can hold, so full scale arrives as 1.0 — handing a recogniser numbers
/// in the thousands is the mistake that sounds, and transcribes, like white
/// noise.
#[must_use]
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "converting an integer sample to a float IS the operation; the \
              precision loss is the point, not an accident"
)]
pub fn from_int(value: i32, bits: u16) -> f32 {
    let full = full_scale(bits);
    value as f32 / full
}

/// The largest magnitude a sample of this depth can hold.
///
/// Depths above 32 are not a thing any WAV carries, and a depth of zero would
/// reach a divide, so both are pulled to 16-bit — the only depth that is ever
/// actually wrong here is one that does not exist.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "see the module documentation"
)]
fn full_scale(bits: u16) -> f32 {
    let bits = bits.clamp(2, 32);
    (1_u64 << (bits - 1)) as f32 - 1.0
}

/// Turn a float sample into a 16-bit integer, clipping rather than wrapping.
///
/// The clamp is load-bearing. A sample above 1.0 converts to a value outside
/// `i16`, and an unchecked cast wraps it to a large negative one — which is
/// heard as a click, not as the clipping it is.
#[must_use]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the clamp above makes the range exact; `as` is then total"
)]
pub fn to_i16(sample: f32) -> i16 {
    let bounded = sample.clamp(-1.0_f32, 1.0_f32);
    (bounded * f32::from(i16::MAX)) as i16
}

/// Average one interleaved frame down to mono.
///
/// Average rather than pick a channel. Picking is what 0.7's capture did, and
/// on a machine whose microphone was wired to the right channel it produced
/// perfect, confident silence.
#[must_use]
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "a channel count is at most 65535; the cast is exact for every \
              value that can reach it"
)]
pub fn mean(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    frame.iter().sum::<f32>() / frame.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_scale_arrives_as_one() {
        assert!((from_int(i32::from(i16::MAX), 16) - 1.0).abs() < 0.001);
        assert!((from_int(i32::from(i16::MIN) + 1, 16) + 1.0).abs() < 0.001);
        assert!(from_int(0, 16).abs() < f32::EPSILON);
    }

    #[test]
    fn other_depths_scale_by_their_own_range() {
        // 24-bit full scale is 8388607, not 32767.
        assert!((from_int(8_388_607, 24) - 1.0).abs() < 0.001);
        assert!((from_int(127, 8) - 1.0).abs() < 0.01);
    }

    /// A depth that cannot exist must not reach a divide by zero.
    #[test]
    fn an_impossible_depth_does_not_divide_by_zero() {
        assert!(from_int(1, 0).is_finite());
        assert!(from_int(1, 64).is_finite());
    }

    /// The clamp that turns clipping into clipping rather than into a click.
    #[test]
    fn a_sample_above_full_scale_clips_rather_than_wrapping() {
        assert_eq!(to_i16(2.0), i16::MAX);
        assert_eq!(to_i16(-2.0), -i16::MAX);
        assert_eq!(to_i16(0.0), 0);
    }

    #[test]
    fn a_signal_on_one_channel_survives_the_mix() {
        assert!((mean(&[0.0, 1.0]) - 0.5).abs() < f32::EPSILON);
        assert!(
            mean(&[]).abs() < f32::EPSILON,
            "no frame is silence, not a divide"
        );
    }
}

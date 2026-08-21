//! Compiles the `.slint` markup into Rust, before the crate is built.
//!
//! Slint's compiler runs here rather than at runtime, which is the property
//! that matters: a typo in the markup is a build failure, not a window that
//! comes up missing a button.

fn main() {
    // One entry point, and it has to be one: a second `compile` call replaces
    // the generated-module list rather than adding to it, so the first root
    // silently disappears. Everything else -- the tray included -- is
    // `import`ed and re-exported from here.
    slint_build::compile("ui/window.slint").expect("the markup compiles");
}

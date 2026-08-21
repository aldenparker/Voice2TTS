//! Compiles the `.slint` markup into Rust, before the crate is built.
//!
//! Slint's compiler runs here rather than at runtime, which is the property
//! that matters: a typo in the markup is a build failure, not a window that
//! comes up missing a button.

fn main() {
    // One entry point. Everything else is `import`ed from it, so this file and
    // the window agree about what exists.
    slint_build::compile("ui/window.slint").expect("the markup compiles");
}

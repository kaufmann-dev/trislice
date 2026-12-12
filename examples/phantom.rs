//! Writes a synthetic head CT for trying out the viewer:
//! `cargo run --release --example phantom -- <folder> [pixels] [slices]`

#[path = "../tests/common/mod.rs"]
mod common;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let Some(folder) = arguments.next() else {
        eprintln!("usage: phantom <folder> [pixels] [slices]");
        std::process::exit(2);
    };
    let mut number = |default| {
        arguments
            .next()
            .map_or(default, |value| value.parse().expect("expected a number"))
    };
    let (size, slices) = (number(512), number(400));
    common::write_head(folder.as_ref(), size, slices);
}

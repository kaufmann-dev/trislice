//! Drives the real app without a window. `TRISLICE_PICTURES=<folder>` saves what it looks like.

mod common;

use std::path::{Path, PathBuf};

use common::{Image, TempDir, findings, words, write_head, write_object};
use egui::{Event, Key, Modifiers, PointerButton, Vec2, pos2, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use trislice::{app::App, geometry::Plane, theme};

const SIZE: Vec2 = vec2(1280.0, 860.0);

fn start(paths: Vec<PathBuf>) -> Harness<'static, App> {
    let mut harness = Harness::builder()
        .with_size(SIZE)
        .wgpu()
        .build_eframe(|cc| App::new(cc, paths).unwrap());
    for _ in 0..3000 {
        harness.step();
        if !harness.state().is_busy() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!harness.state().is_busy(), "loading never finished");
    settle(&mut harness);
    harness
}

/// Long enough for the 3D view to switch to full quality.
fn settle(harness: &mut Harness<'_, App>) {
    for _ in 0..3 {
        harness.step();
    }
    harness.run_steps(15);
}

fn picture(harness: &mut Harness<'_, App>, name: &str) -> image::RgbaImage {
    let picture = harness.render().unwrap();
    if let Some(folder) = std::env::var_os("TRISLICE_PICTURES") {
        picture
            .save(Path::new(&folder).join(format!("{name}.png")))
            .unwrap();
    }
    picture
}

fn drag(harness: &mut Harness<'_, App>, from: egui::Pos2, by: Vec2, button: PointerButton) {
    let press = |pos, pressed| Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: Modifiers::NONE,
    };
    harness.event(Event::PointerMoved(from));
    harness.step();
    harness.event(press(from, true));
    harness.step();
    for part in 1..=4 {
        harness.event(Event::PointerMoved(from + by * part as f32 / 4.0));
        harness.step();
    }
    harness.event(press(from + by, false));
    harness.step();
}

#[test]
fn starts_empty_and_reports_folders_without_images() {
    let mut harness = start(Vec::new());
    harness.get_by_label("Drop a DICOM folder here");
    picture(&mut harness, "empty");

    let dir = TempDir::new("ui-nothing");
    let mut harness = start(vec![dir.path().into()]);
    harness.get_by_label("No DICOM images were found here");
    picture(&mut harness, "nothing-found");
}

#[test]
fn shows_a_volume_in_four_panes() {
    let dir = TempDir::new("ui-volume");
    write_head(dir.path(), 192, 160);
    let mut harness = start(vec![dir.path().into()]);
    harness.get_by_label_contains("Phantom, Test");
    harness.get_by_label_contains("160 slices");
    let before = picture(&mut harness, "volume");

    // Each line has the colour of the plane it stands for.
    let has = |plane| {
        let [r, g, b, _] = theme::plane_color(plane).to_array();
        before
            .pixels()
            .filter(|pixel| pixel.0[..3] == [r, g, b])
            .count()
            > 300
    };
    assert!(Plane::ALL.into_iter().all(has));

    // Contrast, crosshair and rotation all change the picture.
    drag(
        &mut harness,
        pos2(500.0, 250.0),
        vec2(40.0, -30.0),
        PointerButton::Primary,
    );
    drag(
        &mut harness,
        pos2(1000.0, 250.0),
        vec2(-90.0, 30.0),
        PointerButton::Primary,
    );
    drag(
        &mut harness,
        pos2(500.0, 650.0),
        vec2(60.0, 40.0),
        PointerButton::Secondary,
    );
    settle(&mut harness);
    let after = picture(&mut harness, "volume-moved");
    assert_ne!(before, after);

    // Reset brings everything back.
    harness.get_by_label("Reset").click();
    harness.event(Event::PointerMoved(pos2(20.0, 800.0)));
    settle(&mut harness);
    let reset = picture(&mut harness, "volume-reset");
    let changed = before
        .pixels()
        .zip(reset.pixels())
        .filter(|(a, b)| a.0.iter().zip(b.0).any(|(a, b)| a.abs_diff(b) > 8))
        .count();
    assert!(changed < 4000, "{changed} pixels differ after the reset");
}

#[test]
fn keyboard_and_layout_controls_work() {
    let dir = TempDir::new("ui-keys");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);
    let before = picture(&mut harness, "keys-before");
    harness.key_press(Key::ArrowDown);
    harness.run_steps(3);
    assert_ne!(before, picture(&mut harness, "keys-slice"));

    harness.key_press(Key::Num2);
    harness.run_steps(3);
    harness.get_by_label_contains("W 1800");

    harness.get_by_label("3D").click();
    settle(&mut harness);
    picture(&mut harness, "solid");
    harness.get_by_label("Soft tissue").click();
    settle(&mut harness);
    picture(&mut harness, "solid-soft");
    harness.get_by_label("MIP").click();
    settle(&mut harness);
    picture(&mut harness, "solid-mip");

    harness.get_by_label("Controls").click();
    harness.run_steps(3);
    harness.get_by_label("Maximize or restore view");
    picture(&mut harness, "controls");
}

#[test]
fn single_images_open_in_one_pane() {
    let dir = TempDir::new("ui-stack");
    Image {
        modality: "DX",
        description: "Chest PA",
        columns: 300,
        rows: 400,
        photometric: "MONOCHROME1",
        position: None,
        pixels: words((0..400i16).flat_map(|row| (0..300i16).map(move |column| row + column))),
        ..Default::default()
    }
    .write(&dir.path().join("xray"));
    // A single file opens the series it belongs to.
    let mut harness = start(vec![dir.path().join("xray")]);
    harness.get_by_label_contains("Chest PA");
    assert!(harness.query_by_label("Sagittal").is_none());
    picture(&mut harness, "stack");
}

#[test]
fn the_smallest_window_is_usable() {
    let dir = TempDir::new("ui-small");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);
    harness.set_size(vec2(820.0, 560.0));
    settle(&mut harness);
    for label in ["Reset", "Controls", "MIP"] {
        let right = harness.get_by_label(label).rect().right();
        assert!(right <= 820.0, "{label} ends at {right}");
    }
    picture(&mut harness, "small");
}

#[test]
fn one_wheel_notch_is_one_slice() {
    let dir = TempDir::new("ui-wheel");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);
    let view = |harness: &Harness<'_, App>| harness.state().slice_number(Plane::Axial);
    let before = view(&harness).unwrap();
    harness.event(Event::PointerMoved(pos2(500.0, 250.0)));
    harness.step();
    for _ in 0..3 {
        harness.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0.0, -1.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: Modifiers::NONE,
        });
        harness.step();
    }
    assert_eq!(view(&harness), Some(before + 3));
}

#[test]
fn reports_can_be_read() {
    let dir = TempDir::new("ui-report");
    write_object(findings(), &dir.path().join("report"));
    let mut harness = start(vec![dir.path().into()]);
    harness.get_by_label_contains("No fracture.");
    picture(&mut harness, "report");
}

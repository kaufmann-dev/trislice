//! Drives the real app without a window. `TRISLICE_PICTURES=<folder>` saves what it looks like.

mod common;

use std::path::{Path, PathBuf};

use common::{Image, TempDir, findings, words, write_head, write_object};
use egui::{Event, Key, Modifiers, PointerButton, Vec2, pos2, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use trislice::{app::App, geometry::Plane, theme};

const SIZE: Vec2 = vec2(1280.0, 860.0);

fn wait_until_ready(harness: &mut Harness<'_, App>) {
    for _ in 0..3000 {
        harness.step();
        if !harness.state().is_busy() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!harness.state().is_busy(), "loading never finished");
    settle(harness);
}

fn start(paths: Vec<PathBuf>) -> Harness<'static, App> {
    let mut harness = Harness::builder()
        .with_size(SIZE)
        .wgpu()
        .build_eframe(|cc| App::new(cc, paths).unwrap());
    wait_until_ready(&mut harness);
    harness
}

/// Long enough for the 3D view to switch to full quality.
fn settle(harness: &mut Harness<'_, App>) {
    for _ in 0..3 {
        harness.step();
    }
    harness.run_steps(15);
}

fn render(harness: &mut Harness<'_, App>) -> image::RgbaImage {
    // Drain queued 3D raymarch passes first so slow software rasterizers do not trip
    // egui_kittest's fixed 10-second render poll timeout.
    harness.state().wait_for_gpu();
    harness.render().unwrap()
}

fn picture(harness: &mut Harness<'_, App>, name: &str) -> image::RgbaImage {
    let picture = render(harness);
    if let Some(folder) = std::env::var_os("TRISLICE_PICTURES") {
        picture
            .save(Path::new(&folder).join(format!("{name}.png")))
            .unwrap();
    }
    picture
}

fn drag_with(
    harness: &mut Harness<'_, App>,
    from: egui::Pos2,
    by: Vec2,
    button: PointerButton,
    modifiers: Modifiers,
) {
    let press = |pos, pressed| Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers,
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

fn drag(harness: &mut Harness<'_, App>, from: egui::Pos2, by: Vec2, button: PointerButton) {
    drag_with(harness, from, by, button, Modifiers::NONE);
}

fn plane_pixels(picture: &image::RgbaImage, plane: Plane) -> usize {
    let [r, g, b, _] = theme::plane_color(plane).to_array();
    picture
        .pixels()
        .filter(|pixel| pixel.0[..3] == [r, g, b])
        .count()
}

#[test]
fn starts_empty_and_reports_folders_without_images() {
    let mut harness = start(Vec::new());
    harness.get_by_label("Drop a DICOM folder here");
    harness.get_by_label("Try example scan");
    picture(&mut harness, "empty");

    let dir = TempDir::new("ui-nothing");
    let mut harness = start(vec![dir.path().into()]);
    harness.get_by_label("No DICOM images were found here");
    harness.get_by_label("Try example scan");
    picture(&mut harness, "nothing-found");
}

#[test]
fn example_scan_opens_from_empty_screen() {
    let mut harness = start(Vec::new());
    harness.get_by_label("Try example scan").click();
    wait_until_ready(&mut harness);

    harness.get_by_label_contains("Visible Human Male");
    harness.get_by_label_contains("231 slices");
    harness.get_by_label_contains("Courtesy of the U.S. National Library of Medicine");
    let solid = harness.get_by_label("3D view").rect().center();
    drag(
        &mut harness,
        solid,
        vec2(-60.0, 14.0),
        PointerButton::Primary,
    );
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let shot = picture(&mut harness, "example-skull");
    assert!(
        Plane::ALL
            .into_iter()
            .all(|plane| plane_pixels(&shot, plane) > 300)
    );

    // Clicking Example in the toolbar from another scan switches cleanly to the built-in skull.
    let dir = TempDir::new("ui-example-toolbar");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);
    harness.get_by_label_contains("Phantom, Test");
    harness.get_by_label("Example").click();
    wait_until_ready(&mut harness);
    harness.get_by_label_contains("Visible Human Male");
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
    assert!(
        Plane::ALL
            .into_iter()
            .all(|plane| plane_pixels(&before, plane) > 300)
    );

    let axial = harness.get_by_label("Axial view").rect().center();
    let solid = harness.get_by_label("3D view").rect().center();
    let coronal = harness.get_by_label("Coronal view").rect().center();

    // Contrast, crosshair and rotation all change the picture.
    drag(
        &mut harness,
        axial,
        vec2(40.0, -30.0),
        PointerButton::Primary,
    );
    drag(
        &mut harness,
        solid,
        vec2(-90.0, 30.0),
        PointerButton::Primary,
    );
    drag(
        &mut harness,
        coronal,
        vec2(60.0, 40.0),
        PointerButton::Secondary,
    );
    settle(&mut harness);
    let after = picture(&mut harness, "volume-moved");
    assert_ne!(before, after);

    // Reset brings all four rendered views back to their initial state.
    let panes: Vec<egui::Rect> = ["Axial view", "3D view", "Coronal view", "Sagittal view"]
        .into_iter()
        .map(|name| harness.get_by_label(name).rect().shrink(4.0))
        .collect();
    harness.get_by_label("Reset").click();
    harness.event(Event::PointerMoved(pos2(20.0, 800.0)));
    settle(&mut harness);
    let reset = picture(&mut harness, "volume-reset");
    let mut changed = 0usize;
    for rect in panes {
        let (x0, x1) = (
            rect.left().max(0.0) as u32,
            (rect.right() as u32).min(before.width()),
        );
        let (y0, y1) = (
            rect.top().max(0.0) as u32,
            (rect.bottom() as u32).min(before.height()),
        );
        for y in y0..y1 {
            for x in x0..x1 {
                let a = before.get_pixel(x, y);
                let b = reset.get_pixel(x, y);
                if a.0.iter().zip(b.0).any(|(a, b)| a.abs_diff(b) > 8) {
                    changed += 1;
                }
            }
        }
    }
    assert!(
        changed < 1000,
        "{changed} viewport pixels differ after the reset"
    );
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
    harness.get_by_label("3D threshold").focus();
    harness.run_steps(2);
    harness.key_press(Key::ArrowRight);
    harness.key_press(Key::ArrowRight);
    harness.run_steps(2);
    // The label turns into a button that shows the new threshold.
    harness.get_by_label("Reset 3D threshold");
    harness.get_by_label("MIP").click();
    settle(&mut harness);
    picture(&mut harness, "solid-mip");

    harness.get_by_label("Controls").click();
    harness.run_steps(3);
    harness.get_by_label("Maximize or restore view");
    picture(&mut harness, "controls");
}

#[test]
fn workbench_panels_overlays_and_inspector_actions_work() {
    let dir = TempDir::new("ui-workbench");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);

    // Crosshairs toggle removes the coloured crosshair lines in the 2D panes.
    let with_crosshairs = picture(&mut harness, "workbench-crosshairs-on");
    let count_before = plane_pixels(&with_crosshairs, Plane::Coronal);
    harness.key_press(Key::C);
    harness.run_steps(3);
    let without_crosshairs = picture(&mut harness, "workbench-crosshairs-off");
    assert!(plane_pixels(&without_crosshairs, Plane::Coronal) < count_before / 2);
    harness.key_press(Key::C);
    harness.run_steps(3);

    // Invert grayscale flips image brightness.
    let normal = picture(&mut harness, "workbench-normal");
    harness.key_press(Key::I);
    settle(&mut harness);
    let inverted = picture(&mut harness, "workbench-inverted");
    assert_ne!(normal, inverted);
    harness.key_press(Key::I);
    settle(&mut harness);

    // Per-pane maximize button expands a single pane and restores the 4-pane grid.
    harness.get_by_label("Maximize Axial view").click();
    harness.run_steps(3);
    assert!(harness.query_by_label("3D view").is_none());
    harness.get_by_label("Restore Axial view").click();
    settle(&mut harness);
    harness.get_by_label("3D view");

    // 3D quick orientation button rotates the 3D volume.
    let front_3d = picture(&mut harness, "workbench-3d-front");
    harness.get_by_label("Left side").click();
    settle(&mut harness);
    let left_3d = picture(&mut harness, "workbench-3d-left");
    assert_ne!(front_3d, left_3d);

    // Right-edge slice scrubber moves the active slice directly.
    let slice_before = harness.state().slice_number(Plane::Axial).unwrap();
    let axial_rect = harness.get_by_label("Axial view").rect();
    let scrub_pos = pos2(axial_rect.right() - 8.0, axial_rect.top() + 56.0);
    harness.event(Event::PointerMoved(scrub_pos));
    harness.step();
    harness.event(Event::PointerButton {
        pos: scrub_pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    harness.step();
    harness.event(Event::PointerButton {
        pos: scrub_pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    harness.run_steps(3);
    let slice_after = harness.state().slice_number(Plane::Axial).unwrap();
    assert_ne!(slice_before, slice_after);

    // Collapsing both side panels widens the viewports and hides panel contents.
    let width_with_panels = harness.get_by_label("Axial view").rect().width();
    harness.key_press(Key::B);
    harness.get_by_label("Toggle inspector panel").click();
    settle(&mut harness);
    let width_collapsed = harness.get_by_label("Axial view").rect().width();
    assert!(width_collapsed > width_with_panels + 120.0);
    picture(&mut harness, "workbench-collapsed");
}

/// Two MR series of the same slices whose values have nothing in common.
fn write_same_geometry(folder: &Path) {
    for (series, description, center) in [("1.2.3.1", "ADC", 5500.0), ("1.2.3.2", "DWI", 500.0)] {
        for z in 0..4i16 {
            Image {
                series,
                description,
                modality: "MR",
                instance: z.into(),
                position: Some([0.0, 0.0, z.into()]),
                window: Some([center, 1000.0]),
                ..Default::default()
            }
            .write(&folder.join(format!("{description}{z}")));
        }
    }
}

#[test]
fn every_series_starts_with_its_own_window() {
    let dir = TempDir::new("ui-same-geometry");
    write_same_geometry(dir.path());
    let mut harness = start(vec![dir.path().into()]);
    harness.get_by_label_contains("W 1000  L 5500");
    harness.get_by_label_contains("DWI, MR").click();
    wait_until_ready(&mut harness);
    harness.get_by_label_contains("W 1000  L 500");
}

#[test]
fn maps_of_fractions_show_their_contrast() {
    let dir = TempDir::new("ui-fractions");
    for z in 0..4i16 {
        Image {
            modality: "MR",
            instance: z.into(),
            columns: 64,
            rows: 64,
            position: Some([0.0, 0.0, f64::from(z) * 16.0]),
            rescale: [0.0001, 0.0],
            // From 0 on the left to 0.945 on the right.
            pixels: words((0..4096i16).map(|pixel| pixel % 64 * 150)),
            ..Default::default()
        }
        .write(&dir.path().join(z.to_string()));
    }
    let mut harness = start(vec![dir.path().into()]);
    let rect = harness.get_by_label("Axial view").rect();
    let picture = picture(&mut harness, "fractions");
    let gray = |part: f32| {
        let x = rect.left() + rect.width() * part;
        picture
            .get_pixel(x as u32, (rect.center().y + 60.0) as u32)
            .0[0]
    };
    let shades = [gray(0.2), gray(0.4), gray(0.6), gray(0.8)];
    assert!(shades.is_sorted_by(|a, b| a + 20 < *b), "{shades:?}");
}

#[derive(Debug)]
struct Dropped(PathBuf);

impl egui::DroppedFile for Dropped {
    fn path(&self) -> &Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        unreachable!("only the path is used")
    }
}

#[test]
fn choosing_a_series_ends_a_running_search() {
    let dir = TempDir::new("ui-search");
    write_same_geometry(dir.path());
    let mut harness = start(vec![dir.path().into()]);
    let pos = harness.get_by_label_contains("DWI, MR").rect().center();
    harness.drag_at(pos);
    harness.step();
    // The search starts in the same frame that the click ends in.
    let folder = std::sync::Arc::new(Dropped(dir.path().into()));
    harness.input_mut().dropped_files.push(folder);
    harness.drop_at(pos);
    wait_until_ready(&mut harness);
    harness.get_by_label_contains("W 1000  L 500");
}

#[test]
fn single_images_open_in_one_pane() {
    let dir = TempDir::new("ui-stack");
    let mut image = Image {
        modality: "DX",
        description: "Chest PA",
        columns: 300,
        rows: 400,
        photometric: "MONOCHROME1",
        position: None,
        pixels: words((0..400i16).flat_map(|row| (0..300i16).map(move |column| row + column))),
        ..Default::default()
    };
    image.write(&dir.path().join("xray"));
    image.instance = 2;
    image.write(&dir.path().join("xray2"));
    // A single file opens the series it belongs to.
    let mut harness = start(vec![dir.path().join("xray")]);
    harness.get_by_label_contains("Chest PA, DX");
    assert!(harness.query_by_label("Sagittal").is_none());
    picture(&mut harness, "stack");
    harness.get_by_label("Next Frame").click();
    harness.run_steps(3);
    harness.get_by_label_contains("Image slice 2 of 2");
}

#[test]
fn the_smallest_window_is_usable() {
    let mut empty = start(Vec::new());
    empty.set_size(vec2(820.0, 560.0));
    settle(&mut empty);
    assert!(empty.get_by_label("Try example scan").rect().bottom() <= 560.0);

    let dir = TempDir::new("ui-small");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);
    harness.set_size(vec2(820.0, 560.0));
    settle(&mut harness);
    for label in ["Example", "Reset", "Controls", "MIP"] {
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
    let axial = harness.get_by_label("Axial view").rect().center();
    harness.event(Event::PointerMoved(axial));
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
    harness.get_by_label("Copy text");
    picture(&mut harness, "report");
}

fn bright_center(picture: &image::RgbaImage, rect: egui::Rect) -> Vec2 {
    let x0 = (rect.left() + 8.0).max(0.0) as u32;
    let x1 = ((rect.right() - 24.0) as u32).min(picture.width());
    let y0 = (rect.top() + 40.0).max(0.0) as u32;
    let y1 = ((rect.bottom() - 8.0) as u32).min(picture.height());
    let mut sum = Vec2::ZERO;
    let mut count = 0.0f32;
    for y in y0..y1 {
        for x in x0..x1 {
            let [r, g, b, _] = picture.get_pixel(x, y).0;
            if r.max(g).max(b) > 80 {
                sum += vec2(x as f32 + 0.5, y as f32 + 0.5);
                count += 1.0;
            }
        }
    }
    assert!(count > 100.0, "expected bright content in {rect:?}");
    sum / count
}

#[test]
fn middle_drag_pans_2d_and_3d_in_the_same_direction() {
    let dir = TempDir::new("ui-pan");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);
    harness.key_press(Key::C);
    harness.key_press(Key::L);
    harness.run_steps(3);

    let shift = vec2(24.0, 20.0);
    for name in ["Axial view", "Coronal view", "Sagittal view", "3D view"] {
        let rect = harness.get_by_label(name).rect();
        // Activate the pane without shifting the view, then zoom out so the head stays inside.
        drag(
            &mut harness,
            rect.center(),
            Vec2::ZERO,
            PointerButton::Middle,
        );
        harness.key_press(Key::Minus);
        harness.key_press(Key::Minus);
        settle(&mut harness);
        let before = bright_center(&render(&mut harness), rect);

        drag(&mut harness, rect.center(), shift, PointerButton::Middle);
        settle(&mut harness);
        let after = bright_center(&render(&mut harness), rect);

        let moved = after - before;
        assert!(
            (moved.x - shift.x).abs() < 3.0 && (moved.y - shift.y).abs() < 3.0,
            "{name}: dragged by {shift:?}, image moved by {moved:?}"
        );
    }
}

fn diff_pixels(a: &image::RgbaImage, b: &image::RgbaImage, rect: egui::Rect) -> usize {
    let x0 = (rect.left() + 4.0).max(0.0) as u32;
    let x1 = ((rect.right() - 4.0) as u32).min(a.width());
    let y0 = (rect.top() + 36.0).max(0.0) as u32;
    let y1 = ((rect.bottom() - 4.0) as u32).min(a.height());
    let mut changed = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            if a.get_pixel(x, y)
                .0
                .iter()
                .zip(b.get_pixel(x, y).0)
                .any(|(pa, pb)| pa.abs_diff(pb) > 12)
            {
                changed += 1;
            }
        }
    }
    changed
}

#[test]
fn free_3d_rotation_mode_tumbles_rolls_and_levels() {
    let dir = TempDir::new("ui-rotation-mode");
    write_head(dir.path(), 96, 80);
    let mut harness = start(vec![dir.path().into()]);
    let rect = harness.get_by_label("3D view").rect();
    let drag_span = rect.width().min(rect.height()) * 0.55;
    let start_pos = pos2(rect.center().x, rect.top() + 50.0);

    // Upright is the default: dragging past 90° clamps at the top pole, so a second drag changes nothing.
    drag(
        &mut harness,
        start_pos,
        vec2(0.0, drag_span),
        PointerButton::Primary,
    );
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let clamped_once = render(&mut harness);
    drag(
        &mut harness,
        start_pos,
        vec2(0.0, drag_span),
        PointerButton::Primary,
    );
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let clamped_twice = render(&mut harness);
    assert!(
        diff_pixels(&clamped_once, &clamped_twice, rect) < 40,
        "upright mode should clamp pitch at the pole"
    );

    // Switching to Free does not jump, and dragging downward now tumbles past the pole.
    harness.get_by_label("Free").click();
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let switched_free = render(&mut harness);
    assert!(
        diff_pixels(&clamped_twice, &switched_free, rect) < 40,
        "switching to Free should preserve the exact pose"
    );
    drag(
        &mut harness,
        start_pos,
        vec2(0.0, drag_span),
        PointerButton::Primary,
    );
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let tumbled = render(&mut harness);
    assert!(
        diff_pixels(&switched_free, &tumbled, rect) > 1000,
        "free mode should tumble past the top pole"
    );

    // Ctrl/Cmd + Drag rolls the 3D view in-plane in Free mode.
    drag_with(
        &mut harness,
        rect.center(),
        vec2(80.0, 0.0),
        PointerButton::Primary,
        Modifiers::COMMAND,
    );
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let rolled = render(&mut harness);
    assert!(
        diff_pixels(&tumbled, &rolled, rect) > 1000,
        "command-drag should roll the 3D view in Free mode"
    );

    // Switching back to Upright levels the rolled/inverted orientation immediately.
    harness.get_by_label("Upright").click();
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let leveled = render(&mut harness);
    assert!(
        diff_pixels(&rolled, &leveled, rect) > 1000,
        "switching back to Upright should level the view"
    );

    // Resetting the view preserves the user's Free rotation mode preference.
    harness.get_by_label("Free").click();
    harness.get_by_label("Reset").click();
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let reset = render(&mut harness);
    drag_with(
        &mut harness,
        rect.center(),
        vec2(80.0, 0.0),
        PointerButton::Primary,
        Modifiers::COMMAND,
    );
    harness.event(Event::PointerGone);
    settle(&mut harness);
    let rolled_after_reset = render(&mut harness);
    assert!(
        diff_pixels(&reset, &rolled_after_reset, rect) > 1000,
        "Reset should keep Free rotation mode active"
    );
}

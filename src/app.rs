//! The window: layout, input and the state behind it.

use std::{path::PathBuf, sync::mpsc};

use eframe::egui_wgpu::RenderState;
use egui::{
    Align, Align2, Color32, EventFilter, FontId, Key, KeyboardShortcut, Layout, Modifiers,
    MouseWheelUnit, PointerButton, Pos2, Rect, RichText, Sense, Stroke, TextureId, UiBuilder, Vec2,
    emath::GuiRounding, pos2, vec2,
};
use glam::{DVec2, DVec3};

use crate::{
    dicom::{Content, Series},
    geometry::{Plane, direction_label},
    loader::{Event, Loader, Pixels},
    render::{GpuVolume, PlaneView, Renderer, SolidView},
    report::{Line, Report},
    stack::Stack,
    theme,
    transfer::Preset,
    volume::{Volume, Window},
};

const OPEN: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);

/// Window presets for CT, with the key that selects them.
const WINDOWS: [(&str, Key, Window); 4] = [
    ("Soft tissue", Key::Num1, window(40.0, 400.0)),
    ("Bone", Key::Num2, window(400.0, 1800.0)),
    ("Lung", Key::Num3, window(-600.0, 1500.0)),
    ("Brain", Key::Num4, window(40.0, 80.0)),
];

const CONTROLS: [(&str, &str); 9] = [
    ("Move crosshair, rotate 3D", "Drag"),
    ("Change slice, zoom 3D", "Wheel, ↑ ↓, Page Up, Page Down"),
    ("Brightness and contrast", "Right drag, Alt + drag"),
    ("3D threshold", "Right drag, Alt + drag"),
    ("Pan", "Middle drag, Shift + drag"),
    ("Zoom", "Ctrl or Cmd + wheel, pinch, + −"),
    ("Maximize or restore view", "Double-click, Space"),
    ("CT window presets", "1 2 3 4"),
    ("Reset view", "R"),
];

/// How long after the last change the 3D view is redrawn in full quality.
const SETTLE_SECONDS: f64 = 0.12;
/// Most slices sent to the GPU per drawn frame, so that loading never blocks the window.
const UPLOADS_PER_FRAME: usize = 48;

const fn window(center: f64, width: f64) -> Window {
    Window { center, width }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pane {
    Plane(Plane),
    Solid,
}

impl Pane {
    /// In the order of the four-pane layout.
    const ALL: [Self; 4] = [
        Self::Plane(Plane::Axial),
        Self::Solid,
        Self::Plane(Plane::Coronal),
        Self::Plane(Plane::Sagittal),
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Plane(plane) => plane.name(),
            Self::Solid => "3D",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drag {
    Primary,
    Window,
    Pan,
}

/// What the user did in a pane during this frame.
#[derive(Default)]
struct Input {
    drag: Option<(Drag, Vec2)>,
    pointer: Option<Pos2>,
    /// Slices or wheel notches, positive for scrolling down.
    steps: i32,
    zoom: f32,
    maximize: bool,
}

/// A texture that a view is drawn into, and what it currently shows.
struct Target<T> {
    texture: wgpu::Texture,
    id: TextureId,
    shown: Option<T>,
}

/// Creates, resizes and frees the textures that egui shows.
struct Canvas {
    state: RenderState,
    renderer: Renderer,
}

impl Canvas {
    fn target<'a, T>(
        &self,
        slot: &'a mut Option<Target<T>>,
        width: u32,
        height: u32,
    ) -> &'a mut Target<T> {
        let fits = slot.as_ref().is_some_and(|target| {
            target.texture.width() == width && target.texture.height() == height
        });
        let old = if fits { slot.take() } else { None };
        let target = old.unwrap_or_else(|| {
            let texture = self.renderer.create_target(width, height);
            let view = texture.create_view(&Default::default());
            let mut egui = self.state.renderer.write();
            let filter = wgpu::FilterMode::Linear;
            let id = match slot.take() {
                Some(old) => {
                    egui.update_egui_texture_from_wgpu_texture(
                        &self.state.device,
                        &view,
                        filter,
                        old.id,
                    );
                    old.id
                }
                None => egui.register_native_texture(&self.state.device, &view, filter),
            };
            Target {
                texture,
                id,
                shown: None,
            }
        });
        slot.insert(target)
    }

    fn free<T>(&self, slot: &mut Option<Target<T>>) {
        if let Some(target) = slot.take() {
            self.state.renderer.write().free_texture(&target.id);
        }
    }
}

#[derive(Clone, Copy)]
struct Camera {
    zoom: f64,
    /// Offset from the middle of the volume in millimetres on screen.
    pan: DVec2,
}

impl Camera {
    const START: Self = Self {
        zoom: 1.0,
        pan: DVec2::ZERO,
    };
}

#[derive(Default)]
struct Targets {
    planes: [Option<Target<PlaneView>>; 3],
    draft: Option<Target<(SolidView, Preset, Window, f64)>>,
    full: Option<Target<(SolidView, Preset, Window, f64)>>,
}

struct VolumeView {
    volume: Volume,
    gpu: GpuVolume,
    unit: &'static str,
    inverted: bool,
    window: Window,
    start_window: Window,
    /// Where the three planes cross, in frame coordinates.
    cut: DVec3,
    planes: [Camera; 3],
    solid: Camera,
    yaw: f64,
    pitch: f64,
    preset: Preset,
    shift: f64,
    /// When the 3D view last changed.
    touched: f64,
    ready: bool,
}

impl VolumeView {
    fn loaded(&self) -> usize {
        self.volume.slices.iter().flatten().count()
    }

    fn reset(&mut self) {
        self.window = self.start_window;
        self.cut = self.volume.grid.frame.center();
        self.planes = [Camera::START; 3];
        self.solid = Camera::START;
        (self.yaw, self.pitch, self.shift) = (0.0, 0.0, 0.0);
    }
}

enum View {
    Volume(Box<VolumeView>),
    Stack(Stack),
    /// The report of the selected entry.
    Report,
}

pub struct App {
    canvas: Canvas,
    targets: Targets,
    loader: Loader,
    series: Vec<Series>,
    unreadable: usize,
    documents: usize,
    selected: Option<usize>,
    phase: usize,
    view: Option<View>,
    /// The only visible pane, or `None` for all four.
    single: Option<Pane>,
    /// The pane that keyboard shortcuts act on.
    active: Pane,
    drag: Option<(Pane, Drag)>,
    scanning: bool,
    loading: bool,
    /// A file whose series should open after the scan.
    wanted: Option<PathBuf>,
    error: Option<String>,
    damaged: usize,
    /// Value and position under the pointer.
    readout: String,
    scroll: f32,
    show_controls: bool,
    picked: (mpsc::Sender<PathBuf>, mpsc::Receiver<PathBuf>),
}

impl App {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        paths: Vec<PathBuf>,
    ) -> Result<Self, &'static str> {
        theme::apply(&cc.egui_ctx);
        let state = cc
            .wgpu_render_state
            .clone()
            .ok_or("No usable graphics driver was found")?;
        let ctx = cc.egui_ctx.clone();
        let mut app = Self {
            canvas: Canvas {
                renderer: Renderer::new(&state.device, &state.queue),
                state,
            },
            targets: Targets::default(),
            loader: Loader::new(move || ctx.request_repaint()),
            series: Vec::new(),
            unreadable: 0,
            documents: 0,
            selected: None,
            phase: 0,
            view: None,
            single: None,
            active: Pane::ALL[0],
            drag: None,
            scanning: false,
            loading: false,
            wanted: None,
            error: None,
            damaged: 0,
            readout: String::new(),
            scroll: 0.0,
            show_controls: false,
            picked: mpsc::channel(),
        };
        if !paths.is_empty() {
            app.open(paths);
        }
        Ok(app)
    }

    /// True while files are being found or images are being loaded.
    pub fn is_busy(&self) -> bool {
        self.scanning || self.loading
    }

    /// The one-based number of the slice that a plane shows.
    pub fn slice_number(&self, plane: Plane) -> Option<usize> {
        match &self.view {
            Some(View::Volume(view)) => {
                let frame = &view.volume.grid.frame;
                Some(frame.slice_number(view.cut, plane.axis()).0)
            }
            _ => None,
        }
    }

    fn open(&mut self, mut paths: Vec<PathBuf>) {
        // Scans are folders of files, so a single file stands for its whole folder.
        self.wanted = None;
        if let [path] = paths.as_mut_slice()
            && path.is_file()
        {
            let file = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
            if let Some(folder) = file.parent() {
                *path = folder.into();
            }
            self.wanted = Some(file);
        }
        self.error = None;
        self.scanning = true;
        self.loading = false;
        self.loader.scan(paths);
    }

    fn pick_folder(&self, ctx: &egui::Context) {
        let dialog = rfd::AsyncFileDialog::new()
            .set_title("Open DICOM folder")
            .pick_folder();
        let (sender, ctx) = (self.picked.0.clone(), ctx.clone());
        std::thread::spawn(move || {
            if let Some(folder) = pollster::block_on(dialog) {
                let _ = sender.send(folder.path().into());
                ctx.request_repaint();
            }
        });
    }

    fn select(&mut self, index: usize, phase: usize) {
        self.selected = Some(index);
        self.phase = phase;
        self.error = None;
        self.damaged = 0;
        match &self.series[index].content {
            Content::Report { .. } => {
                self.loader.cancel();
                self.loading = false;
                self.view = Some(View::Report);
                return;
            }
            Content::Stack(frames) => {
                self.view = Some(View::Stack(Stack::new(frames.len())));
            }
            Content::Volume(_) => {}
        }
        self.loading = true;
        self.loader.load(&self.series[index], phase);
    }

    fn handle_events(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .map(|file| file.path().into())
                .collect()
        });
        if !dropped.is_empty() {
            self.open(dropped);
        }
        if let Ok(folder) = self.picked.1.try_recv() {
            self.open(vec![folder]);
        }

        for _ in 0..UPLOADS_PER_FRAME {
            match self.loader.poll() {
                Some(event) => self.handle_event(event),
                None => return,
            }
        }
        ctx.request_repaint();
    }

    fn handle_event(&mut self, event: Event) {
        match event {
            Event::Scanned(scan) => {
                self.scanning = false;
                if scan.series.is_empty() {
                    self.error = Some(if scan.unreadable > 0 {
                        "The DICOM files found here could not be read".into()
                    } else {
                        "No DICOM images were found here".into()
                    });
                    // The previous scan was replaced by this job, so its loading has stopped.
                    if self.view.is_some()
                        && let Some(index) = self.selected
                    {
                        let error = self.error.take();
                        self.select(index, self.phase);
                        self.error = error;
                    }
                    return;
                }
                let wanted = self
                    .wanted
                    .take()
                    .and_then(|file| scan.series.iter().position(|s| s.contains(&file)));
                let largest = || {
                    (0..scan.series.len())
                        .filter(|&i| matches!(scan.series[i].content, Content::Volume(_)))
                        .max_by_key(|&i| (scan.series[i].images(), std::cmp::Reverse(i)))
                };
                let image = || scan.series.iter().position(|series| series.images() > 0);
                let index = wanted.or_else(largest).or_else(image).unwrap_or(0);
                self.series = scan.series;
                self.unreadable = scan.unreadable;
                self.documents = scan.documents;
                self.view = None;
                self.select(index, 0);
            }
            Event::VolumeStarted {
                grid,
                scale,
                window,
            } => {
                let Some(series) = self.selected.map(|index| &self.series[index]) else {
                    return;
                };
                // Free the old volume first, so that both never need memory at once.
                let previous = match self.view.take() {
                    Some(View::Volume(view)) if view.volume.grid == *grid => Some(view),
                    _ => None,
                };
                let previous = previous.map(|view| {
                    let VolumeView {
                        window,
                        cut,
                        planes,
                        solid,
                        yaw,
                        pitch,
                        preset,
                        shift,
                        ..
                    } = *view;
                    (window, cut, planes, solid, [yaw, pitch, shift], preset)
                });
                match self.canvas.renderer.create_volume(&grid, scale) {
                    Ok(gpu) => {
                        let mut view = VolumeView {
                            cut: grid.frame.center(),
                            volume: Volume::new(*grid, scale),
                            gpu,
                            unit: if series.is_ct() { " HU" } else { "" },
                            inverted: series.format.is_inverted(),
                            window,
                            start_window: window,
                            planes: [Camera::START; 3],
                            solid: Camera::START,
                            yaw: 0.0,
                            pitch: 0.0,
                            preset: Preset::choices(series.is_ct())[0],
                            shift: 0.0,
                            touched: f64::NEG_INFINITY,
                            ready: false,
                        };
                        // Phases of one series share their geometry, so keep the same view.
                        if let Some((window, cut, planes, solid, angles, preset)) = previous {
                            view.window = window;
                            view.cut = cut;
                            view.planes = planes;
                            view.solid = solid;
                            [view.yaw, view.pitch, view.shift] = angles;
                            view.preset = preset;
                        }
                        self.view = Some(View::Volume(Box::new(view)));
                    }
                    Err(message) => {
                        self.loader.cancel();
                        self.loading = false;
                        self.error = Some(message);
                    }
                }
                self.clear_targets();
            }
            Event::Slice { index, data } => {
                if let Some(View::Volume(view)) = &mut self.view {
                    self.canvas.renderer.upload_slice(&view.gpu, index, &data);
                    view.volume.slices[index] = Some(data);
                }
            }
            Event::VolumeFinished(bricks) => {
                self.loading = false;
                if let Some(View::Volume(view)) = &mut self.view {
                    self.canvas.renderer.finish_volume(&mut view.gpu, bricks);
                    view.ready = true;
                }
            }
            Event::Image { index, image } => {
                if let Some(View::Stack(stack)) = &mut self.view {
                    stack.images[index] = Some(image);
                    self.loading = stack.loaded() < stack.images.len();
                }
            }
            Event::Damaged(count) => {
                self.damaged = count;
                if matches!(self.view, Some(View::Stack(_))) {
                    self.loading = false;
                }
            }
            Event::Failed(message) => {
                self.loading = false;
                self.view = None;
                self.error = Some(message);
            }
        }
    }

    /// Forces all views to be drawn again, for example because the volume has changed.
    fn clear_targets(&mut self) {
        for target in self.targets.planes.iter_mut().flatten() {
            target.shown = None;
        }
        for target in [&mut self.targets.draft, &mut self.targets.full]
            .into_iter()
            .flatten()
        {
            target.shown = None;
        }
    }

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|input| input.consume_shortcut(&OPEN)) {
            self.pick_folder(ctx);
        }
        // Keys belong to a focused control, except for panes, which have no keys of their own.
        let focused = ctx.memory(|memory| memory.focused());
        if focused.is_some_and(|id| Pane::ALL.iter().all(|&pane| id != pane_id(pane))) {
            return;
        }
        let pressed =
            |key| ctx.input_mut(|input| input.count_and_consume_key(Modifiers::NONE, key) as i32);
        let steps = pressed(Key::ArrowDown) - pressed(Key::ArrowUp)
            + 10 * (pressed(Key::PageDown) - pressed(Key::PageUp));
        let zoom = pressed(Key::Plus) + pressed(Key::Equals) - pressed(Key::Minus);
        let reset = pressed(Key::R) > 0;
        let maximize = pressed(Key::Space) > 0;
        let preset = WINDOWS.iter().find(|(_, key, _)| pressed(*key) > 0);

        let is_ct = self.is_ct();
        let active = self.active;
        match &mut self.view {
            Some(View::Volume(view)) => {
                let input = Input {
                    steps,
                    zoom: 1.2f32.powi(zoom),
                    ..Default::default()
                };
                if steps != 0 || zoom != 0 {
                    let time = ctx.input(|input| input.time);
                    apply_to_pane(view, active, &input, None, time);
                }
                if reset {
                    view.reset();
                }
                if let Some((_, _, window)) = preset
                    && is_ct
                {
                    view.window = *window;
                }
                if maximize {
                    self.single = match self.single {
                        Some(_) => None,
                        None => Some(active),
                    };
                }
            }
            Some(View::Stack(stack)) => {
                stack.step(steps);
                stack.zoom = (stack.zoom * 1.2f32.powi(zoom)).clamp(0.2, 40.0);
                if reset {
                    stack.reset();
                }
                if let Some((_, _, window)) = preset
                    && is_ct
                {
                    stack.window = Some(*window);
                }
            }
            Some(View::Report) | None => {}
        }
    }

    fn is_ct(&self) -> bool {
        self.selected
            .is_some_and(|index| self.series[index].is_ct())
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        // The 3D controls get their own row when the window is narrow.
        let one_row = ui.available_width() >= 1160.0;
        ui.horizontal(|ui| {
            let hint = ui.ctx().format_shortcut(&OPEN);
            if ui.button("Open folder…").on_hover_text(hint).clicked() {
                self.pick_folder(ui.ctx());
            }
            self.phase_field(ui);
            let is_ct = self.is_ct();
            match &mut self.view {
                Some(View::Volume(view)) => {
                    if is_ct {
                        window_menu(ui, &mut view.window, view.start_window);
                    }
                    let panes = Plane::ALL.map(Pane::Plane).into_iter().chain([Pane::Solid]);
                    segments(
                        ui,
                        &mut self.single,
                        [(None, "All")]
                            .into_iter()
                            .chain(panes.map(|pane| (Some(pane), pane.name()))),
                    );
                    if one_row && self.single.is_none_or(|pane| pane == Pane::Solid) {
                        solid_controls(ui, view, is_ct);
                    }
                    if ui.button("Reset").clicked() {
                        view.reset();
                    }
                }
                Some(View::Stack(stack)) => {
                    if let Some(current) = stack.window()
                        && is_ct
                    {
                        let mut window = current;
                        let start = match stack.image().map(|image| &image.pixels) {
                            Some(Pixels::Gray { window, .. }) => *window,
                            _ => current,
                        };
                        window_menu(ui, &mut window, start);
                        if window != current {
                            stack.window = Some(window);
                        }
                    }
                    if ui.button("Reset").clicked() {
                        stack.reset();
                    }
                }
                Some(View::Report) | None => {}
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.toggle_value(&mut self.show_controls, "Controls");
            });
        });
        let is_ct = self.is_ct();
        if let Some(View::Volume(view)) = &mut self.view
            && !one_row
            && self.single.is_none_or(|pane| pane == Pane::Solid)
        {
            ui.horizontal(|ui| solid_controls(ui, view, is_ct));
        }
    }

    /// Chooses between the repeats of a series, such as contrast phases.
    fn phase_field(&mut self, ui: &mut egui::Ui) {
        let Some(index) = self.selected else {
            return;
        };
        let phases = match &self.series[index].content {
            Content::Volume(phases) if self.view.is_some() => phases.len(),
            _ => return,
        };
        if phases < 2 {
            return;
        }
        let mut phase = self.phase + 1;
        let label = ui.label("Phase");
        let field = egui::DragValue::new(&mut phase)
            .range(1..=phases)
            .speed(0.1)
            .update_while_editing(false)
            .suffix(format!(" / {phases}"));
        if ui.add(field).labelled_by(label.id).changed() && phase - 1 != self.phase {
            self.select(index, phase - 1);
        }
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        let mut clicked = None;
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                let mut heading = (None, None);
                for (index, series) in self.series.iter().enumerate() {
                    if heading.0 != Some(&series.patient) {
                        ui.add_space(theme::SPACING);
                        ui.add(
                            egui::Label::new(RichText::new(&series.patient).strong()).truncate(),
                        );
                        heading = (Some(&series.patient), None);
                    }
                    if heading.1 != Some(&series.study) {
                        ui.add(egui::Label::new(RichText::new(&series.study).weak()).truncate());
                        ui.add_space(theme::SPACING / 2.0);
                        heading.1 = Some(&series.study);
                    }
                    if series_row(ui, series, self.selected == Some(index)).clicked() {
                        clicked = Some(index);
                    }
                }
            });
        if let Some(index) = clicked
            && (self.selected != Some(index) || self.view.is_none())
        {
            self.select(index, 0);
        }
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let window = match &self.view {
                Some(View::Volume(view)) => Some(view.window),
                Some(View::Stack(stack)) => stack.window(),
                Some(View::Report) | None => None,
            };
            if let Some(window) = window {
                ui.monospace(format!("W {:.0}  L {:.0}", window.width, window.center));
                ui.add_space(theme::SPACING);
            }
            ui.monospace(&self.readout);

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let progress = match &self.view {
                    _ if self.scanning => Some((0, 0)),
                    Some(View::Volume(view)) if self.loading => {
                        Some((view.loaded(), view.volume.slices.len()))
                    }
                    Some(View::Stack(stack)) if self.loading => {
                        Some((stack.loaded(), stack.images.len()))
                    }
                    _ => None,
                };
                match progress {
                    Some((0, 0)) => {
                        ui.weak(format!("Searching, {} DICOM files", self.loader.found()));
                    }
                    Some((done, total)) => {
                        ui.add(
                            egui::ProgressBar::new(done as f32 / total as f32)
                                .desired_width(120.0)
                                .desired_height(6.0)
                                .fill(theme::TEXT),
                        );
                        ui.weak(format!("Loading {done} of {total}"));
                    }
                    None => {}
                }
                let mut notes = Vec::new();
                if let (Some(error), true) = (&self.error, self.view.is_some()) {
                    notes.push(error.clone());
                }
                if self.damaged > 0 {
                    notes.push(format!(
                        "{} could not be decoded and are blank",
                        count(self.damaged, "image")
                    ));
                }
                if let Some(index) = self.selected
                    && self.view.is_some()
                    && let Some(notice) = &self.series[index].notice
                {
                    notes.push(notice.clone());
                }
                if self.unreadable > 0 {
                    notes.push(format!("{} unreadable", count(self.unreadable, "file")));
                }
                if self.documents > 0 {
                    notes.push(format!(
                        "{} not shown",
                        count(self.documents, "PDF document")
                    ));
                }
                if !notes.is_empty() {
                    let text = notes.join("  ·  ");
                    ui.add(egui::Label::new(&text).truncate())
                        .on_hover_text(&text);
                }
            });
        });
    }

    fn empty(&mut self, ui: &mut egui::Ui) {
        ui.painter().rect_filled(ui.max_rect(), 0.0, Color32::BLACK);
        let rect = Align2::CENTER_CENTER.align_size_within_rect(vec2(440.0, 120.0), ui.max_rect());
        ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
            ui.vertical_centered(|ui| {
                if self.scanning {
                    ui.label("Searching for DICOM images…");
                    ui.weak(format!("{} DICOM files found", self.loader.found()));
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_millis(100));
                } else if self.loading {
                    ui.label("Loading…");
                } else {
                    match &self.error {
                        Some(error) => ui.label(error),
                        None => ui.label("Drop a DICOM folder here"),
                    };
                    ui.add_space(theme::SPACING);
                    if ui.button("Open folder…").clicked() {
                        self.pick_folder(ui.ctx());
                    }
                }
            });
        });
    }

    fn panes(&mut self, ui: &mut egui::Ui) {
        let area = ui.max_rect();
        self.readout.clear();
        match &mut self.view {
            None => self.empty(ui),
            Some(View::Stack(_)) => self.stack_pane(ui, area),
            Some(View::Report) => self.report_page(ui),
            Some(View::Volume(_)) => match self.single {
                Some(pane) => self.volume_pane(ui, area, pane),
                None => {
                    let gap = 2.0;
                    let size = (area.size() - vec2(gap, gap)) / 2.0;
                    for (index, pane) in Pane::ALL.into_iter().enumerate() {
                        let cell = vec2((index % 2) as f32, (index / 2) as f32);
                        let corner = area.min + cell * (size + vec2(gap, gap));
                        self.volume_pane(ui, Rect::from_min_size(corner, size), pane);
                    }
                }
            },
        }
    }

    fn report_page(&self, ui: &mut egui::Ui) {
        let Some(index) = self.selected else {
            return;
        };
        let Content::Report { report, .. } = &self.series[index].content else {
            return;
        };
        ui.painter()
            .rect_filled(ui.max_rect(), 0.0, theme::BACKGROUND);
        egui::ScrollArea::vertical()
            .id_salt(index)
            .auto_shrink(false)
            .show(ui, |ui| {
                let width = (ui.available_width() - 48.0).min(720.0);
                let margin = (ui.available_width() - width) / 2.0;
                ui.add_space(24.0);
                ui.horizontal(|ui| {
                    ui.add_space(margin);
                    ui.vertical(|ui| {
                        ui.set_width(width);
                        ui.style_mut().interaction.selectable_labels = true;
                        report_text(ui, report);
                    });
                });
                ui.add_space(24.0);
            });
    }

    fn volume_pane(&mut self, ui: &mut egui::Ui, rect: Rect, pane: Pane) {
        let rect = rect.round_to_pixels(ui.pixels_per_point());
        if rect.width() < 8.0 || rect.height() < 8.0 {
            return;
        }
        let input = self.pane_input(ui, rect, pane);
        let time = ui.input(|input| input.time);
        let Some(View::Volume(view)) = &mut self.view else {
            return;
        };
        apply_to_pane(view, pane, &input, Some(rect), time);
        if input.maximize {
            self.single = match self.single {
                Some(_) => None,
                None => Some(pane),
            };
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let scale = ui.pixels_per_point();
        let pixels = |size: f32| ((size * scale).round() as u32).max(1);
        let full_uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        let frame = view.volume.grid.frame.clone();
        match pane {
            Pane::Plane(plane) => {
                let camera = view.planes[plane.axis()];
                let mm_per_point = fit(view, pane, rect) / camera.zoom;
                let middle = plane.project((frame.min + frame.max) / 2.0);
                let wanted = PlaneView {
                    plane,
                    cut: view.cut,
                    center: middle + camera.pan,
                    mm_per_pixel: mm_per_point / f64::from(scale),
                    window: view.window,
                    inverted: view.inverted,
                    loaded: view.volume.loaded_range(),
                };
                let target = self.canvas.target(
                    &mut self.targets.planes[plane.axis()],
                    pixels(rect.width()),
                    pixels(rect.height()),
                );
                if target.shown != Some(wanted) {
                    self.canvas
                        .renderer
                        .draw_plane(&view.gpu, &wanted, &target.texture);
                    target.shown = Some(wanted);
                }
                painter.image(target.id, rect, full_uv, Color32::WHITE);

                let to_screen = |point: DVec3| {
                    let offset = (plane.project(point) - wanted.center) / mm_per_point;
                    rect.center() + vec2(offset.x as f32, offset.y as f32)
                };
                crosshair(&painter, rect, plane, to_screen(view.cut));
                let (right, down) = plane.screen_axes();
                edge_labels(
                    &painter,
                    rect,
                    [right, down].map(|axis| frame.to_patient(axis)),
                );
                let (number, total) = frame.slice_number(view.cut, plane.axis());
                title(
                    &painter,
                    rect,
                    plane.name(),
                    &format!("{number} / {total}"),
                    Some(theme::plane_color(plane)),
                );

                if let Some(pointer) = input.pointer {
                    let offset = pointer - rect.center();
                    let at =
                        wanted.center + DVec2::new(offset.x.into(), offset.y.into()) * mm_per_point;
                    let patient = frame.to_patient(plane.unproject(at, view.cut));
                    if let Some(value) = view
                        .volume
                        .grid
                        .voxel_at(patient)
                        .and_then(|voxel| view.volume.value(voxel))
                    {
                        self.readout = format!(
                            "{}{}   {:.1}, {:.1}, {:.1} mm",
                            number_text(value),
                            view.unit,
                            patient.x,
                            patient.y,
                            patient.z
                        );
                    }
                }
            }
            Pane::Solid if view.ready => {
                // Half the resolution and half the samples while something moves.
                let settling = view.touched + SETTLE_SECONDS - time;
                let draft = settling > 0.0;
                if draft {
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_secs_f64(settling));
                }
                let reduction = if draft { 2.0 } else { 1.0 };
                let mm_per_point = fit(view, pane, rect) / view.solid.zoom;
                let wanted = SolidView {
                    yaw: view.yaw,
                    pitch: view.pitch,
                    pan: view.solid.pan,
                    mm_per_pixel: mm_per_point / f64::from(scale) * reduction,
                    coarseness: if draft { 1.0 } else { 0.5 },
                    projection: (view.preset == Preset::Projection).then_some(view.window),
                    inverted: view.inverted,
                };
                let key = (wanted, view.preset, view.start_window, view.shift);
                let slot = if draft {
                    &mut self.targets.draft
                } else {
                    &mut self.targets.full
                };
                let target = self.canvas.target(
                    slot,
                    pixels(rect.width() / reduction as f32),
                    pixels(rect.height() / reduction as f32),
                );
                if target.shown != Some(key) {
                    let table = view.preset.table(view.start_window, view.shift);
                    self.canvas.renderer.set_table(&mut view.gpu, &table);
                    self.canvas
                        .renderer
                        .draw_solid(&view.gpu, &wanted, &target.texture);
                    target.shown = Some(key);
                }
                painter.image(target.id, rect, full_uv, Color32::WHITE);
                let [right, up, _] = wanted.directions();
                edge_labels(
                    &painter,
                    rect,
                    [right, -up].map(|axis| frame.to_patient(axis)),
                );
                title(&painter, rect, pane.name(), view.preset.name(), None);
            }
            Pane::Solid => {
                title(&painter, rect, pane.name(), "", None);
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "Available when loading is complete",
                    FontId::proportional(13.0),
                    theme::MUTED,
                );
            }
        }
        focus_ring(ui, rect, pane);
    }

    fn stack_pane(&mut self, ui: &mut egui::Ui, rect: Rect) {
        // A stack is a single pane, so it borrows the identity of the first one.
        let pane = Pane::ALL[0];
        let input = self.pane_input(ui, rect, pane);
        let Some(View::Stack(stack)) = &mut self.view else {
            return;
        };
        stack.step(input.steps);
        stack.zoom = (stack.zoom * input.zoom).clamp(0.2, 40.0);
        match input.drag {
            Some((Drag::Window, delta)) => {
                if let Some(window) = stack.window() {
                    stack.window = Some(adjust(window, delta));
                }
            }
            Some((_, delta)) => stack.pan += delta,
            None => {}
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let label = format!("{} / {}", stack.index + 1, stack.images.len());
        let Some((columns, rows, aspect)) = stack
            .image()
            .map(|image| (image.columns, image.rows, image.aspect))
        else {
            title(&painter, rect, "Image", &label, None);
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                if self.loading {
                    "Loading…"
                } else {
                    "This image could not be decoded"
                },
                FontId::proportional(13.0),
                theme::MUTED,
            );
            focus_ring(ui, rect, pane);
            return;
        };
        let natural = vec2(columns as f32, rows as f32 * aspect as f32);
        let fit = (rect.width() / natural.x).min(rect.height() / natural.y);
        let size = natural * fit * stack.zoom;
        let shown = Rect::from_center_size(rect.center() + stack.pan, size);
        if let Some(texture) = stack.texture(ui.ctx()) {
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            painter.image(texture.id(), shown, uv, Color32::WHITE);
        }
        if let Some(pointer) = input.pointer
            && shown.contains(pointer)
        {
            let at = (pointer - shown.min) / shown.size();
            let column = ((at.x * columns as f32) as usize).min(columns - 1);
            let row = ((at.y * rows as f32) as usize).min(rows - 1);
            if let Some(value) = stack.value(column, row) {
                self.readout = format!("{}   {column}, {row} px", number_text(value));
            }
        }
        title(&painter, rect, "Image", &label, None);
        focus_ring(ui, rect, pane);
    }

    fn pane_input(&mut self, ui: &mut egui::Ui, rect: Rect, pane: Pane) -> Input {
        let response = ui.interact(rect, pane_id(pane), Sense::click_and_drag());
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Canvas, true, format!("{} view", pane.name()))
        });
        if response.has_focus() {
            self.active = pane;
            let filter = EventFilter {
                vertical_arrows: true,
                ..Default::default()
            };
            ui.memory_mut(|memory| memory.set_focus_lock_filter(response.id, filter));
        }
        let mut result = Input {
            zoom: 1.0,
            pointer: response.hover_pos(),
            maximize: response.double_clicked(),
            ..Default::default()
        };

        let (pressed, modifiers) = ui.input(|input| {
            let buttons = [
                PointerButton::Primary,
                PointerButton::Secondary,
                PointerButton::Middle,
            ];
            let pressed = buttons
                .into_iter()
                .find(|&button| input.pointer.button_pressed(button));
            (pressed, input.modifiers)
        });
        if response.contains_pointer()
            && let Some(button) = pressed
        {
            self.active = pane;
            let drag = match button {
                PointerButton::Secondary => Drag::Window,
                PointerButton::Middle => Drag::Pan,
                _ if modifiers.alt => Drag::Window,
                _ if modifiers.shift => Drag::Pan,
                _ => Drag::Primary,
            };
            self.drag = Some((pane, drag));
            // Keyboard focus follows the pointer, so that keys do not go to the last control.
            ui.memory_mut(|memory| {
                if let Some(id) = memory.focused() {
                    memory.surrender_focus(id);
                }
            });
        }
        if let Some((owner, drag)) = self.drag
            && owner == pane
        {
            if response.is_pointer_button_down_on() || response.dragged() {
                result.drag = Some((drag, ui.input(|input| input.pointer.delta())));
                result.pointer = response.interact_pointer_pos().or(result.pointer);
            } else if !ui.input(|input| input.pointer.any_down()) {
                self.drag = None;
            }
        }

        if response.contains_pointer() {
            result.zoom = ui.input(|input| input.zoom_delta());
            let scrolled: f32 = ui.input(|input| {
                input
                    .events
                    .iter()
                    .filter_map(|event| match event {
                        egui::Event::MouseWheel {
                            unit,
                            delta,
                            modifiers,
                            ..
                        } if !modifiers.command && !modifiers.ctrl => Some(match unit {
                            MouseWheelUnit::Line => -delta.y,
                            MouseWheelUnit::Point => -delta.y / 20.0,
                            MouseWheelUnit::Page => -delta.y * 10.0,
                        }),
                        _ => None,
                    })
                    .sum()
            });
            // Trackpads send fractions of a step, so collect them until a whole one is reached.
            if scrolled != 0.0 {
                self.scroll += scrolled;
                result.steps = self.scroll.trunc() as i32;
                self.scroll -= self.scroll.trunc();
                self.active = pane;
            }
        }
        result
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        self.handle_events(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_keys(&ctx);
        let bar = egui::Frame::new()
            .fill(theme::BACKGROUND)
            .inner_margin(theme::SPACING);
        egui::Panel::top("toolbar")
            .frame(bar)
            .show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status")
            .frame(bar.inner_margin(egui::Margin::symmetric(8, 4)))
            .show(ui, |ui| self.status(ui));
        if !self.series.is_empty() {
            egui::Panel::left("series")
                .frame(bar.inner_margin(egui::Margin::symmetric(8, 0)))
                .default_size(230.0)
                .size_range(160.0..=420.0)
                .resizable(true)
                .show(ui, |ui| self.sidebar(ui));
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BORDER))
            .show(ui, |ui| self.panes(ui));

        let mut show = self.show_controls;
        egui::Window::new("Controls")
            .open(&mut show)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::RIGHT_TOP, vec2(-8.0, 52.0))
            .show(&ctx, |ui| {
                egui::Grid::new("controls").num_columns(2).show(ui, |ui| {
                    for (action, input) in CONTROLS {
                        ui.label(action);
                        ui.weak(input);
                        ui.end_row();
                    }
                });
            });
        self.show_controls = show;

        if ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop"));
            let painter = ctx.layer_painter(layer);
            let screen = ctx.content_rect();
            painter.rect_filled(screen, 0.0, Color32::from_black_alpha(200));
            painter.text(
                screen.center(),
                Align2::CENTER_CENTER,
                "Drop to open",
                FontId::proportional(20.0),
                theme::TEXT,
            );
        }
    }

    fn on_exit(&mut self) {
        self.loader.cancel();
        for target in &mut self.targets.planes {
            self.canvas.free(target);
        }
        self.canvas.free(&mut self.targets.draft);
        self.canvas.free(&mut self.targets.full);
    }
}

/// Changes the view of one pane. `rect` is missing for keyboard input.
fn apply_to_pane(view: &mut VolumeView, pane: Pane, input: &Input, rect: Option<Rect>, time: f64) {
    let frame = view.volume.grid.frame.clone();
    let offset = |pointer: Pos2, rect: Rect| {
        let offset = pointer - rect.center();
        DVec2::new(offset.x.into(), offset.y.into())
    };
    match pane {
        Pane::Plane(plane) => {
            let axis = plane.axis();
            if input.steps != 0 {
                view.cut[axis] += f64::from(input.steps) * frame.step[axis];
                view.cut = frame.snap(view.cut);
            }
            if input.zoom != 1.0 && input.zoom > 0.0 {
                let before = view.planes[axis].zoom;
                let after = (before * f64::from(input.zoom)).clamp(0.2, 40.0);
                view.planes[axis].zoom = after;
                // Keep the point under the pointer in place.
                if let (Some(rect), Some(pointer)) = (rect, input.pointer) {
                    let fit = fit(view, pane, rect);
                    view.planes[axis].pan +=
                        offset(pointer, rect) * fit * (1.0 / before - 1.0 / after);
                }
            }
            let (Some((drag, delta)), Some(rect)) = (input.drag, rect) else {
                return;
            };
            let mm_per_point = fit(view, pane, rect) / view.planes[axis].zoom;
            match drag {
                Drag::Primary => {
                    if let Some(pointer) = input.pointer {
                        let middle = plane.project((frame.min + frame.max) / 2.0);
                        let at =
                            middle + view.planes[axis].pan + offset(pointer, rect) * mm_per_point;
                        view.cut = frame.snap(plane.unproject(at, view.cut));
                    }
                }
                Drag::Pan => {
                    view.planes[axis].pan -=
                        DVec2::new(delta.x.into(), delta.y.into()) * mm_per_point;
                }
                Drag::Window => view.window = adjust(view.window, delta),
            }
        }
        Pane::Solid => {
            let before = (
                view.solid.zoom,
                view.solid.pan,
                view.yaw,
                view.pitch,
                view.shift,
            );
            let zoom = f64::from(input.zoom) * 1.1f64.powi(-input.steps);
            view.solid.zoom = (view.solid.zoom * zoom).clamp(0.2, 40.0);
            if let (Some((drag, delta)), Some(rect)) = (input.drag, rect) {
                match drag {
                    Drag::Primary => {
                        view.yaw += f64::from(delta.x) * 0.008;
                        view.pitch = (view.pitch + f64::from(delta.y) * 0.008)
                            .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
                    }
                    Drag::Pan => {
                        let mm_per_point = fit(view, pane, rect) / view.solid.zoom;
                        view.solid.pan +=
                            DVec2::new(delta.x.into(), -f64::from(delta.y)) * mm_per_point;
                    }
                    Drag::Window if view.preset == Preset::Projection => {
                        view.window = adjust(view.window, delta);
                        view.touched = time;
                    }
                    Drag::Window => {
                        let range = view.preset.shift_range(view.start_window);
                        view.shift =
                            (view.shift + f64::from(delta.x) * range / 400.0).clamp(-range, range);
                    }
                }
            }
            if before
                != (
                    view.solid.zoom,
                    view.solid.pan,
                    view.yaw,
                    view.pitch,
                    view.shift,
                )
            {
                view.touched = time;
            }
        }
    }
}

/// Millimetres per point at which the whole volume fits into a pane.
fn fit(view: &VolumeView, pane: Pane, rect: Rect) -> f64 {
    let frame = &view.volume.grid.frame;
    let size = frame.max - frame.min;
    let extent = match pane {
        Pane::Plane(plane) => plane.project(size).abs(),
        // Wide enough for every rotation around the head axis.
        Pane::Solid => DVec2::new(size.x.max(size.y), size.z),
    };
    (extent.x / f64::from(rect.width())).max(extent.y / f64::from(rect.height())) * 1.04
}

/// Window width and level from a drag: right for less contrast, down for a darker image.
fn adjust(window: Window, delta: Vec2) -> Window {
    let width = window.width.max(1.0);
    Window {
        width: (width * (f64::from(delta.x) * 0.006).exp()).clamp(1.0, 200_000.0),
        center: window.center + f64::from(delta.y) * width * 0.003,
    }
}

fn pane_id(pane: Pane) -> egui::Id {
    egui::Id::unique(("pane", pane.name()))
}

fn segments<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    value: &mut T,
    choices: impl Iterator<Item = (T, &'static str)>,
) {
    egui::Frame::new()
        .fill(theme::RAISED)
        .corner_radius(6.0)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                for (choice, name) in choices {
                    ui.selectable_value(value, choice, name);
                }
            });
        });
}

fn solid_controls(ui: &mut egui::Ui, view: &mut VolumeView, is_ct: bool) {
    let before = (view.preset, view.shift);
    let choices = Preset::choices(is_ct);
    segments(
        ui,
        &mut view.preset,
        choices.iter().map(|&preset| (preset, preset.name())),
    );
    if view.preset != before.0 {
        view.shift = 0.0;
    }
    if view.preset != Preset::Projection {
        let range = view.preset.shift_range(view.start_window);
        let label = ui.label("Threshold");
        ui.add(egui::Slider::new(&mut view.shift, -range..=range).show_value(false))
            .labelled_by(label.id);
    }
    if before != (view.preset, view.shift) {
        view.touched = ui.input(|input| input.time);
    }
}

fn window_menu(ui: &mut egui::Ui, window: &mut Window, start: Window) {
    let current = WINDOWS
        .iter()
        .find(|(_, _, preset)| preset == window)
        .map_or(
            if *window == start {
                "Default"
            } else {
                "Custom"
            },
            |(name, ..)| name,
        );
    let label = ui.label("Window");
    egui::ComboBox::from_id_salt("window")
        .selected_text(current)
        .width(104.0)
        .show_ui(ui, |ui| {
            ui.selectable_value(window, start, "Default");
            for (name, _, preset) in WINDOWS {
                ui.selectable_value(window, preset, name);
            }
        })
        .response
        .labelled_by(label.id);
}

fn series_row(ui: &mut egui::Ui, series: &Series, selected: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 46.0), Sense::click());
    let name = if series.description.is_empty() {
        "Unnamed series"
    } else {
        &series.description
    };
    let mut details = vec![series.modality.clone()];
    match &series.content {
        Content::Volume(phases) => {
            details.push(count(phases[0].frames.len(), "slice"));
            if phases.len() > 1 {
                details.push(count(phases.len(), "phase"));
            }
        }
        Content::Stack(frames) => details.push(count(frames.len(), "image")),
        Content::Report { .. } => details = vec!["Report".into()],
    }
    details.retain(|part| !part.is_empty());
    let details = details.join("  ·  ");
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::Role::Button,
            true,
            selected,
            format!("{name}, {details}"),
        )
    });

    let (fill, text, muted) = if selected {
        (theme::TEXT, theme::BACKGROUND, theme::BORDER)
    } else if response.hovered() {
        (theme::CONTROL, theme::TEXT, theme::MUTED)
    } else {
        (Color32::TRANSPARENT, theme::TEXT, theme::MUTED)
    };
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, fill);
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(2.0, if selected { theme::MUTED } else { theme::TEXT }),
            egui::StrokeKind::Inside,
        );
    }
    let mut y = rect.top() + 6.0;
    for (line, size, color) in [(name, 13.0, text), (details.as_str(), 11.5, muted)] {
        let mut job = egui::text::LayoutJob::simple_singleline(
            line.into(),
            FontId::proportional(size),
            color,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width() - 16.0);
        let galley = painter.layout_job(job);
        painter.galley(pos2(rect.left() + 8.0, y), galley, color);
        y += 18.0;
    }
    response
}

/// Two lines that show where the other planes cut this one. They leave the crossing and the
/// letters at the edges free.
fn crosshair(painter: &egui::Painter, rect: Rect, plane: Plane, at: Pos2) {
    let gap = 10.0;
    let inner = rect.shrink(28.0);
    let (right, down) = plane.screen_axes();
    for other in Plane::ALL {
        let stroke = Stroke::new(1.0, theme::plane_color(other));
        if right[other.axis()] != 0.0 {
            for (from, to) in [(inner.top(), at.y - gap), (at.y + gap, inner.bottom())] {
                if from < to {
                    painter.vline(at.x, from..=to, stroke);
                }
            }
        } else if down[other.axis()] != 0.0 {
            for (from, to) in [(inner.left(), at.x - gap), (at.x + gap, inner.right())] {
                if from < to {
                    painter.hline(from..=to, at.y, stroke);
                }
            }
        }
    }
}

/// Anatomical directions at the edges. Takes the patient directions of right and down.
fn edge_labels(painter: &egui::Painter, rect: Rect, [right, down]: [DVec3; 2]) {
    let inner = rect.shrink(8.0);
    for (at, align, direction) in [
        (inner.right_center(), Align2::RIGHT_CENTER, right),
        (inner.left_center(), Align2::LEFT_CENTER, -right),
        (inner.center_bottom(), Align2::CENTER_BOTTOM, down),
        (inner.center_top(), Align2::CENTER_TOP, -down),
    ] {
        outlined(
            painter,
            at,
            align,
            &direction_label(direction),
            FontId::proportional(14.0),
            theme::TEXT,
        );
    }
}

fn title(painter: &egui::Painter, rect: Rect, name: &str, detail: &str, color: Option<Color32>) {
    let at = rect.min + vec2(10.0, 8.0);
    let name = outlined(
        painter,
        at,
        Align2::LEFT_TOP,
        name,
        FontId::proportional(14.0),
        color.unwrap_or(theme::TEXT),
    );
    outlined(
        painter,
        pos2(at.x, name.bottom() + 2.0),
        Align2::LEFT_TOP,
        detail,
        FontId::proportional(12.0),
        theme::TEXT,
    );
}

/// Text that stays readable on bright images.
fn outlined(
    painter: &egui::Painter,
    at: Pos2,
    align: Align2,
    text: &str,
    font: FontId,
    color: Color32,
) -> Rect {
    for offset in [
        vec2(1.0, 0.0),
        vec2(-1.0, 0.0),
        vec2(0.0, 1.0),
        vec2(0.0, -1.0),
    ] {
        painter.text(at + offset, align, text, font.clone(), Color32::BLACK);
    }
    painter.text(at, align, text, font, color)
}

fn report_text(ui: &mut egui::Ui, report: &Report) {
    ui.label(RichText::new(&report.title).size(20.0).strong());
    ui.add_space(theme::SPACING);
    for (name, value) in &report.facts {
        report_field(ui, name, value);
    }
    for line in &report.lines {
        match line {
            Line::Heading { level, text } => {
                ui.add_space(theme::SPACING * 2.0);
                let size = if *level == 0 { 16.0 } else { 14.0 };
                ui.label(RichText::new(text).size(size).strong());
            }
            Line::Text { name, text } => {
                if !name.is_empty() {
                    ui.weak(name);
                }
                ui.label(RichText::new(text).size(14.0));
            }
            Line::Field { name, value } => report_field(ui, name, value),
        }
    }
}

fn report_field(ui: &mut egui::Ui, name: &str, value: &str) {
    let left = ui.available_width() * 0.45;
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(vec2(left, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.set_width(left);
            ui.weak(name);
        });
        ui.vertical(|ui| ui.label(value));
    });
}

fn focus_ring(ui: &egui::Ui, rect: Rect, pane: Pane) {
    if ui.memory(|memory| memory.has_focus(pane_id(pane))) {
        ui.painter().rect_stroke(
            rect,
            0.0,
            Stroke::new(2.0, theme::TEXT),
            egui::StrokeKind::Inside,
        );
    }
}

fn number_text(value: f64) -> String {
    if value.fract() == 0.0 || value.abs() >= 1000.0 {
        format!("{value:.0}")
    } else {
        format!("{value:.2}")
    }
}

fn count(number: usize, noun: &str) -> String {
    format!("{number} {noun}{}", if number == 1 { "" } else { "s" })
}

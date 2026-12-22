//! The window: 3-column medical imaging workbench, input and state.

use std::{f64::consts::FRAC_PI_2, f64::consts::PI, path::PathBuf, sync::mpsc};

use eframe::egui_wgpu::RenderState;
use egui::{
    Align, Align2, Color32, EventFilter, FontId, Key, KeyboardShortcut, Layout, Modifiers,
    MouseWheelUnit, PointerButton, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureId,
    UiBuilder, Vec2, emath::GuiRounding, pos2, vec2,
};
use glam::{DQuat, DVec2, DVec3};

use crate::{
    dicom::{Content, Series},
    example,
    geometry::{Plane, direction_label},
    loader::{Event, Loader, Pixels},
    render::{GpuVolume, PlaneView, Renderer, RotationMode, SolidView},
    report::{Line, Report},
    stack::Stack,
    theme,
    transfer::Preset,
    ui::{self, HeaderLead, Icon, SegmentMark},
    volume::{Volume, Window},
};

const OPEN: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);

/// Window presets for CT, with the key and keycap label that select them.
const WINDOWS: [(&str, &str, Key, Window); 4] = [
    ("Soft tissue", "1", Key::Num1, window(40.0, 400.0)),
    ("Bone", "2", Key::Num2, window(400.0, 1800.0)),
    ("Lung", "3", Key::Num3, window(-600.0, 1500.0)),
    ("Brain", "4", Key::Num4, window(40.0, 80.0)),
];

/// Quick anatomical 3D camera angles (label, tooltip, yaw, pitch).
const ORIENTATIONS_3D: [(&str, &str, f64, f64); 5] = [
    ("A", "Anterior (Front)", 0.0, 0.0),
    ("P", "Posterior (Back)", PI, 0.0),
    ("L", "Left side", -FRAC_PI_2, 0.0),
    ("R", "Right side", FRAC_PI_2, 0.0),
    ("H", "Superior (Top)", 0.0, FRAC_PI_2),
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

    fn accent(self) -> Color32 {
        match self {
            Self::Plane(plane) => theme::plane_color(plane),
            Self::Solid => theme::TEXT_SECONDARY,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drag {
    Primary,
    Window,
    Pan,
    Roll,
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

/// Value and spatial position under the pointer, formatted for the status bar.
struct Readout {
    value: String,
    position: String,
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

#[derive(Clone, Copy, PartialEq)]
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
    /// The entry in the series list that this volume belongs to.
    series: usize,
    volume: Volume,
    gpu: GpuVolume,
    unit: &'static str,
    inverted: bool,
    start_inverted: bool,
    window: Window,
    start_window: Window,
    /// Where the three planes cross, in frame coordinates.
    cut: DVec3,
    planes: [Camera; 3],
    solid: Camera,
    orientation: DQuat,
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
        self.inverted = self.start_inverted;
        self.cut = self.volume.grid.frame.center();
        self.planes = [Camera::START; 3];
        self.reset_solid();
    }

    fn reset_solid(&mut self) {
        self.solid = Camera::START;
        self.orientation = DQuat::IDENTITY;
        self.shift = 0.0;
    }

    fn is_solid_modified(&self) -> bool {
        self.solid != Camera::START
            || SolidView::angle_between(self.orientation, DQuat::IDENTITY) > 1e-4
            || self.shift != 0.0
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
    window_title: String,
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
    readout: Option<Readout>,
    scroll: f32,
    show_sidebar: bool,
    show_inspector: bool,
    show_crosshairs: bool,
    show_labels: bool,
    show_controls: bool,
    rotation_mode: RotationMode,
    report_copied_at: Option<f64>,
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
            window_title: "Trislice".into(),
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
            readout: None,
            scroll: 0.0,
            show_sidebar: true,
            show_inspector: true,
            show_crosshairs: true,
            show_labels: true,
            show_controls: false,
            rotation_mode: RotationMode::Upright,
            report_copied_at: None,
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

    /// Waits until all queued GPU work submitted by the app has completed.
    pub fn wait_for_gpu(&self) {
        let _ = self
            .canvas
            .state
            .device
            .poll(wgpu::PollType::wait_indefinitely());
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

    pub fn open_example(&mut self) {
        self.wanted = None;
        self.error = None;
        self.scanning = true;
        self.loading = false;
        self.loader.scan_memory(example::NAME, example::DICOM);
    }

    fn is_example(&self) -> bool {
        self.series.iter().any(Series::is_bundled)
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
        self.report_copied_at = None;
        // Loading replaces a running search.
        self.scanning = false;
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
                let Some(index) = self.selected else {
                    return;
                };
                let series = &self.series[index];
                // Free the old volume first, so that both never need memory at once.
                let previous = match self.view.take() {
                    Some(View::Volume(view)) if view.volume.grid == *grid => Some(view),
                    _ => None,
                };
                let previous = previous.map(|view| {
                    let VolumeView {
                        series,
                        window,
                        inverted,
                        cut,
                        planes,
                        solid,
                        orientation,
                        preset,
                        shift,
                        ..
                    } = *view;
                    (
                        series,
                        window,
                        inverted,
                        cut,
                        planes,
                        solid,
                        orientation,
                        shift,
                        preset,
                    )
                });
                match self.canvas.renderer.create_volume(&grid, scale) {
                    Ok(gpu) => {
                        let start_inverted = series.format.is_inverted();
                        let mut view = VolumeView {
                            series: index,
                            cut: grid.frame.center(),
                            volume: Volume::new(*grid, scale),
                            gpu,
                            unit: if series.is_ct() { " HU" } else { "" },
                            inverted: start_inverted,
                            start_inverted,
                            window,
                            start_window: window,
                            planes: [Camera::START; 3],
                            solid: Camera::START,
                            orientation: DQuat::IDENTITY,
                            preset: Preset::choices(series.is_ct())[0],
                            shift: 0.0,
                            touched: f64::NEG_INFINITY,
                            ready: false,
                        };
                        // Volumes with the same geometry keep the same view.
                        if let Some((
                            series,
                            window,
                            inverted,
                            cut,
                            planes,
                            solid,
                            orientation,
                            shift,
                            preset,
                        )) = previous
                        {
                            view.cut = cut;
                            view.planes = planes;
                            view.solid = solid;
                            view.orientation = orientation;
                            // Phases share their values, but other series need their own window.
                            if series == index {
                                view.window = window;
                                view.inverted = inverted;
                                view.shift = shift;
                                view.preset = preset;
                            }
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
        let question = ctx.input(|input| {
            input
                .events
                .iter()
                .any(|event| matches!(event, egui::Event::Text(text) if text == "?"))
        });
        if question {
            self.show_controls = !self.show_controls;
            return;
        }
        if self.show_controls {
            return;
        }

        let pressed =
            |key| ctx.input_mut(|input| input.count_and_consume_key(Modifiers::NONE, key) as i32);
        let steps = pressed(Key::ArrowDown) - pressed(Key::ArrowUp)
            + 10 * (pressed(Key::PageDown) - pressed(Key::PageUp));
        let zoom = pressed(Key::Plus) + pressed(Key::Equals) - pressed(Key::Minus);
        let reset = pressed(Key::R) > 0;
        let maximize = pressed(Key::Space) > 0;
        let toggle_crosshairs = pressed(Key::C) > 0;
        let toggle_labels = pressed(Key::L) > 0;
        let toggle_invert = pressed(Key::I) > 0;
        let toggle_sidebar = pressed(Key::B) > 0;
        let preset = WINDOWS.iter().find(|(_, _, key, _)| pressed(*key) > 0);

        if toggle_sidebar && !self.series.is_empty() {
            self.show_sidebar = !self.show_sidebar;
        }
        if toggle_crosshairs {
            self.show_crosshairs = !self.show_crosshairs;
        }
        if toggle_labels {
            self.show_labels = !self.show_labels;
        }

        let is_ct = self.is_ct();
        let active = self.single.unwrap_or(self.active);
        match &mut self.view {
            Some(View::Volume(view)) => {
                let input = Input {
                    steps,
                    zoom: 1.2f32.powi(zoom),
                    ..Default::default()
                };
                if steps != 0 || zoom != 0 {
                    let time = ctx.input(|input| input.time);
                    apply_to_pane(view, active, &input, None, time, self.rotation_mode);
                }
                if reset {
                    view.reset();
                }
                if toggle_invert {
                    view.inverted = !view.inverted;
                }
                if let Some((_, _, _, window)) = preset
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
                if toggle_invert && stack.window().is_some() {
                    stack.inverted = !stack.inverted;
                }
                if let Some((_, _, _, window)) = preset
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
        let total_width = ui.available_width();
        let show_breadcrumb = total_width >= 1120.0;
        let has_series = !self.series.is_empty();
        let has_volume = matches!(self.view, Some(View::Volume(_)));
        let has_inspector = matches!(self.view, Some(View::Volume(_) | View::Stack(_)));

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;

            // Left zone: brand mark, sidebar toggle, open folder, example scan, optional breadcrumb.
            let (mark_rect, _) = ui.allocate_exact_size(vec2(24.0, 28.0), Sense::hover());
            ui::paint_icon(
                ui.painter(),
                Rect::from_center_size(mark_rect.center(), vec2(22.0, 22.0)),
                Icon::BrandMark,
                theme::TEXT,
            );
            if has_series
                && ui::icon_button(
                    ui,
                    Icon::SidebarLeft,
                    "Toggle series panel",
                    self.show_sidebar,
                    "Toggle series panel (B)",
                )
                .clicked()
            {
                self.show_sidebar = !self.show_sidebar;
            }
            let open_hint = format!("Open DICOM folder ({})", ui.ctx().format_shortcut(&OPEN));
            if ui::action_button(ui, Some(Icon::FolderOpen), "Open folder…", false, None)
                .on_hover_text(open_hint)
                .clicked()
            {
                self.pick_folder(ui.ctx());
            }
            let example_tip = "Open built-in example skull CT scan";
            let example_clicked = if total_width >= 920.0 || !has_volume {
                ui::action_button(ui, Some(Icon::Skull), "Example", false, None)
                    .on_hover_text(example_tip)
                    .clicked()
            } else {
                ui::icon_button(ui, Icon::Skull, "Example", false, example_tip).clicked()
            };
            if example_clicked {
                self.open_example();
            }

            if show_breadcrumb && let Some(index) = self.selected {
                let series = &self.series[index];
                let (sep_rect, _) = ui.allocate_exact_size(vec2(8.0, 20.0), Sense::hover());
                ui.painter().vline(
                    sep_rect.center().x,
                    sep_rect.y_range(),
                    Stroke::new(1.0, theme::BORDER),
                );
                let modality = if series.modality.is_empty() {
                    match &series.content {
                        Content::Report { .. } => "SR",
                        _ => "IMG",
                    }
                } else {
                    series.modality.as_str()
                };
                let (fg, bg, border) = modality_colors(modality);
                ui::badge(ui, modality, fg, bg, border);
                let title = series.name();
                let tooltip = format!("{}  ·  {}\n{}", series.patient, series.study, title);
                let max_w = 180.0_f32.min((total_width - 940.0).max(90.0));
                ui.allocate_ui_with_layout(
                    vec2(max_w, 22.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(title).size(12.5).color(theme::TEXT_SECONDARY),
                            )
                            .truncate(),
                        )
                        .on_hover_text(tooltip);
                    },
                );
            }

            // Center zone: viewport layout switcher (volumes only).
            if matches!(self.view, Some(View::Volume(_))) {
                let choices = [
                    (None, "All", SegmentMark::Icon(Icon::GridAll)),
                    (
                        Some(Pane::Plane(Plane::Axial)),
                        "Axial",
                        SegmentMark::Dot(theme::plane_color(Plane::Axial)),
                    ),
                    (
                        Some(Pane::Plane(Plane::Coronal)),
                        "Coronal",
                        SegmentMark::Dot(theme::plane_color(Plane::Coronal)),
                    ),
                    (
                        Some(Pane::Plane(Plane::Sagittal)),
                        "Sagittal",
                        SegmentMark::Dot(theme::plane_color(Plane::Sagittal)),
                    ),
                    (Some(Pane::Solid), "3D", SegmentMark::Icon(Icon::Cube3d)),
                ];
                let estimated_bar_w = 326.0;
                let right_reserve = 204.0;
                let ideal_left = (ui.max_rect().center().x - estimated_bar_w * 0.5)
                    .min(ui.max_rect().right() - right_reserve - estimated_bar_w);
                let gap = (ideal_left - ui.cursor().left()).max(6.0);
                ui.add_space(gap);
                let before = self.single;
                ui::layout_segments(ui, &mut self.single, &choices);
                if self.single != before
                    && let Some(pane) = self.single
                {
                    self.active = pane;
                }
            }

            // Right zone: inspector toggle, controls reference, reset view.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if has_inspector
                    && ui::icon_button(
                        ui,
                        Icon::InspectorRight,
                        "Toggle inspector panel",
                        self.show_inspector,
                        "Toggle inspector panel",
                    )
                    .clicked()
                {
                    self.show_inspector = !self.show_inspector;
                }
                if ui::action_button(ui, Some(Icon::Help), "Controls", self.show_controls, None)
                    .on_hover_text("Keyboard and mouse controls (?)")
                    .clicked()
                {
                    self.show_controls = !self.show_controls;
                }
                match &mut self.view {
                    Some(View::Volume(view)) => {
                        if ui::action_button(ui, Some(Icon::Reset), "Reset", false, None)
                            .on_hover_text("Reset all views (R)")
                            .clicked()
                        {
                            view.reset();
                        }
                    }
                    Some(View::Stack(stack)) => {
                        if ui::action_button(ui, Some(Icon::Reset), "Reset", false, None)
                            .on_hover_text("Reset view (R)")
                            .clicked()
                        {
                            stack.reset();
                        }
                    }
                    Some(View::Report) | None => {}
                }
            });
        });
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        // Panel header strip.
        panel_header(ui, "STUDIES", &count(self.series.len(), "series"));

        let mut clicked = None;
        egui::ScrollArea::vertical()
            .id_salt("series_scroll")
            .auto_shrink(false)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                let mut heading = (None, None);
                for (index, series) in self.series.iter().enumerate() {
                    if heading.0 != Some(&series.patient) {
                        if heading.0.is_some() {
                            ui.add_space(6.0);
                            draw_hairline(ui);
                        }
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            ui.add_space(12.0);
                            ui.allocate_ui_with_layout(
                                vec2((ui.available_width() - 12.0).max(40.0), 18.0),
                                Layout::left_to_right(Align::Center),
                                |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&series.patient)
                                                .size(12.5)
                                                .color(theme::TEXT),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&series.patient);
                                },
                            );
                        });
                        heading = (Some(&series.patient), None);
                    }
                    if heading.1 != Some(&series.study) {
                        ui.horizontal(|ui| {
                            ui.add_space(12.0);
                            ui.allocate_ui_with_layout(
                                vec2((ui.available_width() - 12.0).max(40.0), 16.0),
                                Layout::left_to_right(Align::Center),
                                |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&series.study)
                                                .size(11.0)
                                                .color(theme::MUTED),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&series.study);
                                },
                            );
                        });
                        ui.add_space(6.0);
                        heading.1 = Some(&series.study);
                    }
                    if series_row(ui, series, self.selected == Some(index)).clicked() {
                        clicked = Some(index);
                    }
                }
                if self.is_example() {
                    ui.add_space(12.0);
                    draw_hairline(ui);
                    egui::Frame::new()
                        .inner_margin(egui::Margin::symmetric(12, 10))
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 4.0;
                            ui.label(RichText::new("EXAMPLE SCAN").size(10.5).color(theme::MUTED));
                            ui.add(
                                egui::Label::new(
                                    RichText::new(example::ATTRIBUTION)
                                        .size(11.0)
                                        .color(theme::MUTED),
                                )
                                .wrap(),
                            );
                        });
                } else {
                    ui.add_space(10.0);
                }
            });
        if let Some(index) = clicked
            && (self.selected != Some(index) || self.view.is_none())
        {
            self.select(index, 0);
        }
    }

    fn inspector(&mut self, ui: &mut egui::Ui) {
        let mode_tag = match &self.view {
            Some(View::Volume(_)) => "3D MPR",
            Some(View::Stack(_)) => "2D IMAGE",
            _ => return,
        };
        panel_header(ui, "INSPECTOR", mode_tag);

        let is_ct = self.is_ct();
        let selected_series = self.selected.map(|index| self.series[index].clone());
        let single = self.single;
        let time = ui.input(|input| input.time);
        let mut requested_phase: Option<(usize, usize)> = None;

        egui::ScrollArea::vertical()
            .id_salt("inspector_scroll")
            .auto_shrink(false)
            .show(ui, |ui| {
                egui::Frame::new()
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = 8.0;

                        match &mut self.view {
                            Some(View::Volume(view)) => {
                                // 1. Contrast phases (when a series has repeated volumes).
                                if let (Some(index), Some(series)) =
                                    (self.selected, selected_series.as_ref())
                                    && let Content::Volume(phases) = &series.content
                                    && phases.len() > 1
                                {
                                    let total = phases.len();
                                    let mut phase = self.phase + 1;
                                    let header_text = format!("{phase} / {total}");
                                    ui::inspector_section(
                                        ui,
                                        "PHASE",
                                        |ui| {
                                            ui.label(
                                                RichText::new(&header_text)
                                                    .font(FontId::monospace(11.0))
                                                    .color(theme::TEXT_SECONDARY),
                                            );
                                        },
                                        |ui| {
                                            if stepper_slider(ui, &mut phase, total, "Phase")
                                                && phase - 1 != self.phase
                                            {
                                                requested_phase = Some((index, phase - 1));
                                            }
                                        },
                                    );
                                }

                                // 2. 2D Window / Level (shown in 4-pane, single 2D plane, or 3D MIP).
                                let show_window = single != Some(Pane::Solid)
                                    || view.preset == Preset::Projection;
                                if show_window {
                                    let title = if single == Some(Pane::Solid) {
                                        "MIP WINDOW"
                                    } else {
                                        "2D WINDOW"
                                    };
                                    let modified = view.window != view.start_window;
                                    let before_window = view.window;
                                    let mut reset_window = false;
                                    ui::inspector_section(
                                        ui,
                                        title,
                                        |ui| {
                                            if modified
                                                && ui::micro_action(ui, "Reset", "Reset 2D window")
                                                    .on_hover_text("Reset window to DICOM default")
                                                    .clicked()
                                            {
                                                reset_window = true;
                                            }
                                        },
                                        |ui| {
                                            window_controls(
                                                ui,
                                                &mut view.window,
                                                view.start_window,
                                                is_ct,
                                                view.inverted,
                                            );
                                        },
                                    );
                                    if reset_window {
                                        view.window = view.start_window;
                                    }
                                    if view.window != before_window
                                        && view.preset == Preset::Projection
                                    {
                                        view.touched = time;
                                    }
                                }

                                // 3. 3D Volume rendering controls (when 3D pane is visible).
                                if single.is_none_or(|pane| pane == Pane::Solid) {
                                    let modified = view.is_solid_modified();
                                    let mut reset_solid = false;
                                    ui::inspector_section(
                                        ui,
                                        "3D VOLUME",
                                        |ui| {
                                            if modified
                                                && ui::micro_action(ui, "Reset", "Reset 3D view")
                                                    .on_hover_text(
                                                        "Reset 3D orientation, zoom and threshold",
                                                    )
                                                    .clicked()
                                            {
                                                reset_solid = true;
                                            }
                                        },
                                        |ui| {
                                            solid_inspector(
                                                ui,
                                                view,
                                                &mut self.rotation_mode,
                                                is_ct,
                                                time,
                                            );
                                        },
                                    );
                                    if reset_solid {
                                        view.reset_solid();
                                        view.touched = time;
                                    }
                                }

                                // 4. Display toggles.
                                ui::inspector_section(
                                    ui,
                                    "DISPLAY",
                                    |_| {},
                                    |ui| {
                                        ui.spacing_mut().item_spacing.y = 5.0;
                                        ui::display_toggle(
                                            ui,
                                            Icon::Crosshair,
                                            "Crosshairs",
                                            "C",
                                            &mut self.show_crosshairs,
                                        );
                                        ui::display_toggle(
                                            ui,
                                            Icon::Labels,
                                            "Orientation labels",
                                            "L",
                                            &mut self.show_labels,
                                        );
                                        ui::display_toggle(
                                            ui,
                                            Icon::Invert,
                                            "Invert grayscale",
                                            "I",
                                            &mut view.inverted,
                                        );
                                    },
                                );

                                // 5. Scan Info (read-only volume geometry).
                                if let Some(series) = selected_series.as_ref() {
                                    let dims = view.volume.grid.dims;
                                    let axes = view.volume.grid.to_patient.matrix3;
                                    let spacing = [
                                        axes.x_axis.length(),
                                        axes.y_axis.length(),
                                        axes.z_axis.length(),
                                    ];
                                    let format = format!(
                                        "{}-bit {}",
                                        series.format.bits_stored,
                                        if series.format.signed {
                                            "signed"
                                        } else {
                                            "unsigned"
                                        }
                                    );
                                    ui::inspector_section(
                                        ui,
                                        "SCAN INFO",
                                        |_| {},
                                        |ui| {
                                            ui.spacing_mut().item_spacing.y = 4.0;
                                            ui::info_row(
                                                ui,
                                                "Matrix",
                                                &format!("{} × {} × {}", dims[0], dims[1], dims[2]),
                                            );
                                            ui::info_row(
                                                ui,
                                                "Spacing",
                                                &format!(
                                                    "{:.2} × {:.2} × {:.2} mm",
                                                    spacing[0], spacing[1], spacing[2]
                                                ),
                                            );
                                            ui::info_row(ui, "Depth", &format);
                                        },
                                    );
                                }
                            }
                            Some(View::Stack(stack)) => {
                                // 1. Frame stepper (when multi-image stack).
                                if stack.images.len() > 1 {
                                    let total = stack.images.len();
                                    let mut frame = stack.index + 1;
                                    let header_text = format!("{frame} / {total}");
                                    ui::inspector_section(
                                        ui,
                                        "FRAME",
                                        |ui| {
                                            ui.label(
                                                RichText::new(&header_text)
                                                    .font(FontId::monospace(11.0))
                                                    .color(theme::TEXT_SECONDARY),
                                            );
                                        },
                                        |ui| {
                                            if stepper_slider(ui, &mut frame, total, "Frame") {
                                                stack.index = frame - 1;
                                            }
                                        },
                                    );
                                }

                                // 2. 2D Window / Level (grayscale stacks only).
                                if let Some(current) = stack.window() {
                                    let start = stack.start_window().unwrap_or(current);
                                    let inverted = matches!(
                                        stack.image().map(|image| &image.pixels),
                                        Some(Pixels::Gray { inverted: true, .. })
                                    );
                                    let mut window = current;
                                    let modified = window != start;
                                    let mut reset_window = false;
                                    ui::inspector_section(
                                        ui,
                                        "2D WINDOW",
                                        |ui| {
                                            if modified
                                                && ui::micro_action(ui, "Reset", "Reset 2D window")
                                                    .on_hover_text("Reset window to image default")
                                                    .clicked()
                                            {
                                                reset_window = true;
                                            }
                                        },
                                        |ui| {
                                            window_controls(
                                                ui,
                                                &mut window,
                                                start,
                                                is_ct,
                                                inverted ^ stack.inverted,
                                            );
                                        },
                                    );
                                    if reset_window {
                                        window = start;
                                    }
                                    if window != current {
                                        stack.window =
                                            if window == start { None } else { Some(window) };
                                    }

                                    // 3. Display polarity toggle.
                                    ui::inspector_section(
                                        ui,
                                        "DISPLAY",
                                        |_| {},
                                        |ui| {
                                            ui::display_toggle(
                                                ui,
                                                Icon::Invert,
                                                "Invert grayscale",
                                                "I",
                                                &mut stack.inverted,
                                            );
                                        },
                                    );
                                }

                                // 4. Image Info.
                                if let Some(image) = stack.image() {
                                    let kind = match image.pixels {
                                        Pixels::Gray { .. } => "Grayscale",
                                        Pixels::Rgb(_) => "RGB colour",
                                    };
                                    let has_overlay = image.overlay.is_some();
                                    let dims = format!("{} × {} px", image.columns, image.rows);
                                    let frames = stack.images.len().to_string();
                                    ui::inspector_section(
                                        ui,
                                        "IMAGE INFO",
                                        |_| {},
                                        |ui| {
                                            ui.spacing_mut().item_spacing.y = 4.0;
                                            ui::info_row(ui, "Size", &dims);
                                            ui::info_row(ui, "Frames", &frames);
                                            ui::info_row(ui, "Pixels", kind);
                                            if has_overlay {
                                                ui::info_row(ui, "Overlay", "Present");
                                            }
                                        },
                                    );
                                }
                            }
                            Some(View::Report) | None => {}
                        }
                    });
            });

        if let Some((index, phase)) = requested_phase {
            self.select(index, phase);
        }
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;

            let window = match &self.view {
                Some(View::Volume(view)) => Some(view.window),
                Some(View::Stack(stack)) => stack.window(),
                Some(View::Report) | None => None,
            };
            if let Some(window) = window {
                ui.label(
                    RichText::new(format!(
                        "W {:.places$}  L {:.places$}",
                        window.width,
                        window.center,
                        places = decimals(window.width)
                    ))
                        .font(FontId::monospace(11.5))
                        .color(theme::TEXT_SECONDARY),
                );
                let (sep, _) = ui.allocate_exact_size(vec2(2.0, 14.0), Sense::hover());
                ui.painter().vline(
                    sep.center().x,
                    sep.y_range(),
                    Stroke::new(1.0, theme::BORDER),
                );
            }

            if let Some(readout) = &self.readout {
                ui.label(
                    RichText::new(&readout.value)
                        .font(FontId::monospace(11.5))
                        .color(theme::TEXT),
                );
                ui.label(
                    RichText::new(&readout.position)
                        .font(FontId::monospace(11.5))
                        .color(theme::MUTED),
                );
            } else {
                let hint = match &self.view {
                    Some(View::Volume(_)) => match self.single.unwrap_or(self.active) {
                        Pane::Plane(_) => {
                            "Drag: crosshair  ·  Scroll: slice  ·  Right-drag: window"
                        }
                        Pane::Solid => "Drag: rotate  ·  Scroll: zoom  ·  Right-drag: threshold",
                    },
                    Some(View::Stack(_)) => {
                        "Drag: pan  ·  Right-drag: window  ·  Ctrl/Cmd + wheel: zoom"
                    }
                    Some(View::Report) => "Select text to copy, or use Copy text in header",
                    None => {
                        "Offline DICOM viewer  ·  Drop a folder, press Open folder…, or try the example scan"
                    }
                };
                ui.add(
                    egui::Label::new(RichText::new(hint).size(11.5).color(theme::MUTED)).truncate(),
                );
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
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
                        ui.label(
                            RichText::new(format!(
                                "Searching, {} DICOM files",
                                self.loader.found()
                            ))
                            .font(FontId::monospace(11.0))
                            .color(theme::MUTED),
                        );
                    }
                    Some((done, total)) => {
                        let frac = if total > 0 {
                            done as f32 / total as f32
                        } else {
                            0.0
                        };
                        let (bar_rect, _) =
                            ui.allocate_exact_size(vec2(100.0, 6.0), Sense::hover());
                        ui.painter().rect_filled(bar_rect, 3.0, theme::CONTROL);
                        let fill = Rect::from_min_size(
                            bar_rect.min,
                            vec2(bar_rect.width() * frac.clamp(0.0, 1.0), bar_rect.height()),
                        );
                        ui.painter().rect_filled(fill, 3.0, theme::TEXT);
                        ui.label(
                            RichText::new(format!("Loading {done} / {total}"))
                                .font(FontId::monospace(11.0))
                                .color(theme::MUTED),
                        );
                    }
                    None => {}
                }

                if let (Some(error), true) = (&self.error, self.view.is_some()) {
                    ui::status_pill(ui, true, error);
                }
                let mut warnings = Vec::new();
                if self.damaged > 0 {
                    warnings.push(format!(
                        "{} could not be decoded and are blank",
                        count(self.damaged, "image")
                    ));
                }
                if let Some(index) = self.selected
                    && self.view.is_some()
                    && let Some(notice) = &self.series[index].notice
                {
                    warnings.push(notice.clone());
                }
                if self.unreadable > 0 {
                    warnings.push(format!("{} unreadable", count(self.unreadable, "file")));
                }
                if self.documents > 0 {
                    warnings.push(format!(
                        "{} not shown",
                        count(self.documents, "PDF document")
                    ));
                }
                if !warnings.is_empty() {
                    ui::status_pill(ui, false, &warnings.join("  ·  "));
                }
            });
        });
    }

    fn empty(&mut self, ui: &mut egui::Ui) {
        let area = ui.max_rect();
        ui.painter().rect_filled(area, 0.0, theme::BACKGROUND);

        let card_h = if self.scanning || self.loading {
            172.0
        } else if self.error.is_some() {
            372.0
        } else {
            320.0
        };
        let card_size = vec2(456.0_f32.min(area.width() - 32.0), card_h);
        let card_rect = Align2::CENTER_CENTER.align_size_within_rect(card_size, area);
        ui.scope_builder(UiBuilder::new().max_rect(card_rect), |ui| {
            egui::Frame::new()
                .fill(theme::RAISED)
                .stroke(Stroke::new(1.0, theme::BORDER))
                .corner_radius(theme::RADIUS)
                .inner_margin(egui::Margin::symmetric(28, 24))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        let (mark_rect, _) =
                            ui.allocate_exact_size(vec2(48.0, 48.0), Sense::hover());
                        ui::paint_icon(ui.painter(), mark_rect, Icon::BrandMark, theme::TEXT);
                        ui.add_space(10.0);

                        if self.scanning {
                            ui.label(
                                RichText::new("Searching for DICOM images…")
                                    .size(16.0)
                                    .color(theme::TEXT),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!("{} DICOM files found", self.loader.found()))
                                    .font(FontId::monospace(12.0))
                                    .color(theme::MUTED),
                            );
                            ui.ctx()
                                .request_repaint_after(std::time::Duration::from_millis(100));
                        } else if self.loading {
                            ui.label(RichText::new("Loading scan…").size(16.0).color(theme::TEXT));
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("Decoding image slices into graphics memory")
                                    .size(12.5)
                                    .color(theme::MUTED),
                            );
                        } else {
                            ui.label(
                                RichText::new("Drop a DICOM folder here")
                                    .size(17.0)
                                    .color(theme::TEXT),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(
                                    "CT, MR volumes, 2D images, and DICOM reports · Stays offline",
                                )
                                .size(12.0)
                                .color(theme::MUTED),
                            );

                            if let Some(error) = &self.error {
                                ui.add_space(12.0);
                                egui::Frame::new()
                                    .fill(theme::ERROR_BG)
                                    .stroke(Stroke::new(1.0, theme::ERROR_BORDER))
                                    .corner_radius(theme::RADIUS_SM)
                                    .inner_margin(egui::Margin::symmetric(12, 7))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.vertical_centered(|ui| {
                                            ui.horizontal(|ui| {
                                                let galley = ui.painter().layout(
                                                    error.clone(),
                                                    FontId::proportional(12.0),
                                                    theme::ERROR,
                                                    ui.available_width() - 22.0,
                                                );
                                                let content_w = 18.0 + galley.size().x;
                                                let pad = ((ui.available_width() - content_w)
                                                    * 0.5)
                                                    .max(0.0);
                                                ui.add_space(pad);
                                                let (ic, _) = ui.allocate_exact_size(
                                                    vec2(14.0, 14.0),
                                                    Sense::hover(),
                                                );
                                                ui::paint_icon(
                                                    ui.painter(),
                                                    ic,
                                                    Icon::AlertCircle,
                                                    theme::ERROR,
                                                );
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(error)
                                                            .size(12.0)
                                                            .color(theme::ERROR),
                                                    )
                                                    .wrap(),
                                                );
                                            });
                                        });
                                    });
                            }

                            ui.add_space(14.0);
                            let shortcut = ui.ctx().format_shortcut(&OPEN);
                            if ui::action_button(
                                ui,
                                Some(Icon::FolderOpen),
                                "Open folder…",
                                true,
                                Some(&shortcut),
                            )
                            .clicked()
                            {
                                self.pick_folder(ui.ctx());
                            }
                            ui.add_space(14.0);
                            draw_hairline(ui);
                            ui.add_space(12.0);
                            if ui::example_card(
                                ui,
                                "Try example scan",
                                "CT",
                                modality_colors("CT"),
                                "Human skull · 3D volume & cross-sections · Built-in",
                            )
                            .on_hover_text(
                                "Open a built-in 3D human skull CT scan — no files needed",
                            )
                            .clicked()
                            {
                                self.open_example();
                            }
                        }
                    });
                });
        });
    }

    fn panes(&mut self, ui: &mut egui::Ui) {
        let area = ui.max_rect();
        self.readout = None;
        match &mut self.view {
            None => self.empty(ui),
            Some(View::Stack(_)) => {
                let inset = area.shrink(3.0);
                self.stack_pane(ui, inset);
            }
            Some(View::Report) => self.report_page(ui),
            Some(View::Volume(_)) => match self.single {
                Some(pane) => {
                    let inset = area.shrink(3.0);
                    self.volume_pane(ui, inset, pane);
                }
                None => {
                    let inset = area.shrink(3.0);
                    let gap = 3.0;
                    let size = (inset.size() - vec2(gap, gap)) / 2.0;
                    for (index, pane) in Pane::ALL.into_iter().enumerate() {
                        let cell = vec2((index % 2) as f32, (index / 2) as f32);
                        let corner = inset.min + cell * (size + vec2(gap, gap));
                        self.volume_pane(ui, Rect::from_min_size(corner, size), pane);
                    }
                }
            },
        }
    }

    fn report_page(&mut self, ui: &mut egui::Ui) {
        let Some(index) = self.selected else {
            return;
        };
        let Content::Report { report, .. } = &self.series[index].content else {
            return;
        };
        let report = report.clone();
        let time = ui.input(|input| input.time);
        let copied = self.report_copied_at.is_some_and(|at| (time - at) < 2.0);
        if copied {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(250));
        }

        ui.painter()
            .rect_filled(ui.max_rect(), 0.0, theme::BACKGROUND);
        egui::ScrollArea::vertical()
            .id_salt(("report", index))
            .auto_shrink(false)
            .show(ui, |ui| {
                let width = (ui.available_width() - 48.0).clamp(280.0, 740.0);
                let margin = ((ui.available_width() - width) * 0.5).max(16.0);
                ui.add_space(24.0);
                ui.horizontal(|ui| {
                    ui.add_space(margin);
                    ui.vertical(|ui| {
                        ui.set_width(width);
                        ui.spacing_mut().item_spacing.y = 14.0;

                        // Report header card with metadata facts and copy button.
                        egui::Frame::new()
                            .fill(theme::RAISED)
                            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                            .corner_radius(theme::RADIUS)
                            .inner_margin(18.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    let (fg, bg, border) = modality_colors("SR");
                                    ui::badge(ui, "SR", fg, bg, border);
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        let (icon, label) = if copied {
                                            (Icon::Check, "Copied")
                                        } else {
                                            (Icon::Copy, "Copy text")
                                        };
                                        if ui::action_button(ui, Some(icon), label, copied, None)
                                            .clicked()
                                        {
                                            ui.ctx().copy_text(report_plain_text(&report));
                                            self.report_copied_at = Some(time);
                                        }
                                        ui.with_layout(
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                let title = RichText::new(&report.title)
                                                    .size(18.0)
                                                    .color(theme::TEXT);
                                                ui.add(egui::Label::new(title).truncate());
                                            },
                                        );
                                    });
                                });

                                if !report.facts.is_empty() {
                                    ui.add_space(10.0);
                                    draw_hairline(ui);
                                    ui.add_space(10.0);
                                    ui.style_mut().interaction.selectable_labels = true;
                                    ui.spacing_mut().item_spacing.y = 6.0;
                                    for (name, value) in &report.facts {
                                        report_fact_row(ui, name, value);
                                    }
                                }
                            });

                        // Report body card.
                        egui::Frame::new()
                            .fill(theme::RAISED)
                            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                            .corner_radius(theme::RADIUS)
                            .inner_margin(18.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.style_mut().interaction.selectable_labels = true;
                                report_body(ui, &report);
                            });
                    });
                });
                ui.add_space(28.0);
            });
    }

    fn volume_pane(&mut self, ui: &mut egui::Ui, rect: Rect, pane: Pane) {
        let rect = rect.round_to_pixels(ui.pixels_per_point());
        if rect.width() < 8.0 || rect.height() < 8.0 {
            return;
        }

        let max_btn_rect = Rect::from_min_size(
            pos2(rect.right() - 32.0, rect.top() + 8.0),
            vec2(24.0, 24.0),
        );
        let scrubber_rect = match pane {
            Pane::Plane(_) => Some(Rect::from_min_max(
                pos2(rect.right() - 16.0, rect.top() + 40.0),
                pos2(
                    rect.right() - 2.0,
                    (rect.bottom() - 20.0).max(rect.top() + 40.0),
                ),
            )),
            Pane::Solid => None,
        };
        let in_overlay = |pos: Pos2| {
            max_btn_rect.contains(pos) || scrubber_rect.is_some_and(|r| r.contains(pos))
        };

        let input = self.pane_input(ui, rect, pane, in_overlay);
        let time = ui.input(|input| input.time);
        let Some(View::Volume(view)) = &mut self.view else {
            return;
        };
        apply_to_pane(view, pane, &input, Some(rect), time, self.rotation_mode);
        if input.maximize {
            self.single = match self.single {
                Some(_) => None,
                None => Some(pane),
            };
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::CANVAS);
        let scale = ui.pixels_per_point();
        let pixels = |size: f32| ((size * scale).round() as u32).max(1);
        let full_uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        let frame = view.volume.grid.frame.clone();
        let show_labels = self.show_labels;
        let show_crosshairs = self.show_crosshairs;
        let mut scrubbed_slice: Option<(Plane, usize)> = None;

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
                if show_crosshairs {
                    crosshair(&painter, rect, plane, to_screen(view.cut));
                }
                let (number, total) = frame.slice_number(view.cut, plane.axis());
                let has_scrubber = total > 1 && scrubber_rect.is_some();
                let header_chip = ui::viewport_header_chip(
                    &painter,
                    rect,
                    plane.name(),
                    &format!("{number} / {total}"),
                    HeaderLead::Bar(theme::plane_color(plane)),
                );
                if show_labels {
                    let (right, down) = plane.screen_axes();
                    edge_labels(
                        &painter,
                        rect,
                        [right, down].map(|axis| frame.to_patient(axis)),
                        has_scrubber,
                        header_chip.right(),
                    );
                }

                if let Some(pointer) = input.pointer
                    && !in_overlay(pointer)
                {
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
                        self.readout = Some(Readout {
                            value: format!("{}{}", number_text(value), view.unit),
                            position: format!(
                                "{:.1}, {:.1}, {:.1} mm",
                                patient.x, patient.y, patient.z
                            ),
                        });
                    }
                }

                if let Some(lane) = scrubber_rect {
                    let target_slice = ui::slice_scrubber(
                        ui,
                        lane,
                        number,
                        total,
                        theme::plane_color(plane),
                        plane.name(),
                    );
                    if let Some(target_slice) = target_slice {
                        scrubbed_slice = Some((plane, target_slice));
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
                    orientation: view.orientation,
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
                let header_chip = ui::viewport_header_chip(
                    &painter,
                    rect,
                    pane.name(),
                    view.preset.name(),
                    HeaderLead::Icon(Icon::Cube3d),
                );
                if show_labels {
                    let [right, up, _] = wanted.directions();
                    edge_labels(
                        &painter,
                        rect,
                        [right, -up].map(|axis| frame.to_patient(axis)),
                        false,
                        header_chip.right(),
                    );
                }
            }
            Pane::Solid => {
                ui::viewport_header_chip(
                    &painter,
                    rect,
                    pane.name(),
                    "Loading",
                    HeaderLead::Icon(Icon::Cube3d),
                );
                let done = view.loaded();
                let total = view.volume.slices.len().max(1);
                let center = rect.center();
                ui::paint_icon(
                    &painter,
                    Rect::from_center_size(center - vec2(0.0, 22.0), vec2(24.0, 24.0)),
                    Icon::Cube3d,
                    theme::MUTED,
                );
                painter.text(
                    center + vec2(0.0, 2.0),
                    Align2::CENTER_CENTER,
                    "Preparing 3D volume…",
                    FontId::proportional(12.5),
                    theme::TEXT_SECONDARY,
                );
                let bar = Rect::from_center_size(center + vec2(0.0, 22.0), vec2(128.0, 5.0));
                painter.rect_filled(bar, 2.5, theme::CONTROL);
                let fill = Rect::from_min_size(
                    bar.min,
                    vec2(
                        bar.width() * (done as f32 / total as f32).clamp(0.0, 1.0),
                        bar.height(),
                    ),
                );
                painter.rect_filled(fill, 2.5, theme::TEXT_SECONDARY);
                painter.text(
                    center + vec2(0.0, 36.0),
                    Align2::CENTER_CENTER,
                    format!("{done} / {total} slices"),
                    FontId::monospace(11.0),
                    theme::MUTED,
                );
            }
        }

        if let Some((plane, target_slice)) = scrubbed_slice
            && let Some(View::Volume(view)) = &mut self.view
        {
            let axis = plane.axis();
            let frame = &view.volume.grid.frame;
            view.cut[axis] = frame.min[axis] + (target_slice as f64 - 0.5) * frame.step[axis];
            view.cut = frame.snap(view.cut);
            self.active = pane;
        }

        let is_maximized = self.single == Some(pane);
        if ui::viewport_maximize_button(ui, rect, is_maximized, pane.name()).clicked() {
            self.single = if is_maximized { None } else { Some(pane) };
            self.active = pane;
        }

        // Frame outline + active pane top accent in 2x2 mode.
        let active_in_grid = self.single.is_none() && self.active == pane;
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(
                1.0,
                if active_in_grid {
                    theme::BORDER
                } else {
                    theme::BORDER_SUBTLE
                },
            ),
            StrokeKind::Inside,
        );
        if active_in_grid {
            painter.hline(
                rect.x_range(),
                rect.top() + 1.0,
                Stroke::new(2.0, pane.accent()),
            );
        }
        focus_ring(ui, rect, pane);
    }

    fn stack_pane(&mut self, ui: &mut egui::Ui, rect: Rect) {
        // A stack is a single pane, so it borrows the identity of the first one.
        let pane = Pane::ALL[0];
        let rect = rect.round_to_pixels(ui.pixels_per_point());
        let total = match &self.view {
            Some(View::Stack(stack)) => stack.images.len(),
            _ => 0,
        };
        let scrubber_rect = (total > 1).then(|| {
            Rect::from_min_max(
                pos2(rect.right() - 16.0, rect.top() + 40.0),
                pos2(
                    rect.right() - 2.0,
                    (rect.bottom() - 20.0).max(rect.top() + 40.0),
                ),
            )
        });
        let in_overlay = |pos: Pos2| scrubber_rect.is_some_and(|r| r.contains(pos));

        let input = self.pane_input(ui, rect, pane, in_overlay);
        let Some(View::Stack(stack)) = &mut self.view else {
            return;
        };
        stack.step(input.steps);
        let before = stack.zoom;
        stack.zoom = (before * input.zoom).clamp(0.2, 40.0);
        // Keep the point under the pointer in place, as in the image planes.
        if stack.zoom != before
            && let Some(pointer) = input.pointer
        {
            let at = pointer - rect.center();
            stack.pan = at - (at - stack.pan) * (stack.zoom / before);
        }
        match input.drag {
            Some((Drag::Window, delta)) => {
                if let (Some(window), Some(start)) = (stack.window(), stack.start_window()) {
                    stack.window = Some(adjust(window, start, delta));
                }
            }
            Some((_, delta)) => stack.pan += delta,
            None => {}
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::CANVAS);
        let label = format!("{} / {}", stack.index + 1, stack.images.len());
        let Some((columns, rows, aspect)) = stack
            .image()
            .map(|image| (image.columns, image.rows, image.aspect))
        else {
            ui::viewport_header_chip(
                &painter,
                rect,
                "Image",
                &label,
                HeaderLead::Icon(Icon::Stack2d),
            );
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
            painter.rect_stroke(
                rect,
                0.0,
                Stroke::new(1.0, theme::BORDER_SUBTLE),
                StrokeKind::Inside,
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
            && !in_overlay(pointer)
            && shown.contains(pointer)
        {
            let at = (pointer - shown.min) / shown.size();
            let column = ((at.x * columns as f32) as usize).min(columns - 1);
            let row = ((at.y * rows as f32) as usize).min(rows - 1);
            if let Some(value) = stack.value(column, row) {
                self.readout = Some(Readout {
                    value: number_text(value),
                    position: format!("{column}, {row} px"),
                });
            }
        }
        ui::viewport_header_chip(
            &painter,
            rect,
            "Image",
            &label,
            HeaderLead::Icon(Icon::Stack2d),
        );

        if let Some(lane) = scrubber_rect {
            let target_frame = ui::slice_scrubber(
                ui,
                lane,
                stack.index + 1,
                stack.images.len(),
                theme::TEXT_SECONDARY,
                "Image",
            );
            if let Some(target_frame) = target_frame {
                stack.index = target_frame - 1;
            }
        }

        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );
        focus_ring(ui, rect, pane);
    }

    fn pane_input(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        pane: Pane,
        in_overlay: impl Fn(Pos2) -> bool,
    ) -> Input {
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

        let hover = response.hover_pos();
        let over_overlay = hover.is_some_and(&in_overlay);
        let mut result = Input {
            zoom: 1.0,
            pointer: hover,
            maximize: response.double_clicked() && !over_overlay,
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
            && !over_overlay
            && let Some(button) = pressed
        {
            self.active = pane;
            let drag = match button {
                PointerButton::Secondary => Drag::Window,
                PointerButton::Middle => Drag::Pan,
                _ if modifiers.alt => Drag::Window,
                _ if modifiers.shift => Drag::Pan,
                _ if modifiers.command && pane == Pane::Solid => Drag::Roll,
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

    fn controls_modal(&mut self, ctx: &egui::Context) {
        if !self.show_controls {
            return;
        }
        let open_shortcut = ctx.format_shortcut(&OPEN);
        let mut close_clicked = false;
        let modal = egui::Modal::new(egui::Id::unique("controls_modal"))
            .backdrop_color(Color32::from_black_alpha(156))
            .frame(
                egui::Frame::new()
                    .fill(theme::RAISED)
                    .stroke(Stroke::new(1.0, theme::BORDER))
                    .corner_radius(theme::RADIUS)
                    .inner_margin(18.0),
            )
            .show(ctx, |ui| {
                ui.set_width(470.0_f32.min(ctx.content_rect().width() - 40.0));
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Controls & shortcuts")
                            .size(15.5)
                            .color(theme::TEXT),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui::icon_button(ui, Icon::Close, "Close", false, "Close (Esc)").clicked()
                        {
                            close_clicked = true;
                        }
                    });
                });
                ui.add_space(10.0);
                draw_hairline(ui);
                ui.add_space(12.0);

                shortcut_group(
                    ui,
                    "VIEWPORTS",
                    &[
                        ("Move crosshair, rotate 3D", &["Drag"]),
                        ("Change slice, zoom 3D", &["Wheel", "↑ ↓", "PgUp/Dn"]),
                        ("Pan", &["Middle drag", "Shift + Drag"]),
                        ("Zoom", &["Ctrl/Cmd + Wheel", "Pinch", "+ −"]),
                        ("Maximize or restore view", &["Double-click", "Space"]),
                    ],
                );
                ui.add_space(12.0);
                shortcut_group(
                    ui,
                    "WINDOWING & 3D",
                    &[
                        (
                            "Brightness and contrast / 3D threshold",
                            &["Right drag", "Alt + Drag"],
                        ),
                        ("Roll 3D (free rotation)", &["Ctrl/Cmd + Drag"]),
                        ("CT window presets", &["1", "2", "3", "4"]),
                        ("Invert grayscale", &["I"]),
                    ],
                );
                ui.add_space(12.0);
                shortcut_group(
                    ui,
                    "WORKSPACE",
                    &[
                        ("Open folder", &[open_shortcut.as_str()]),
                        ("Toggle crosshairs", &["C"]),
                        ("Toggle orientation labels", &["L"]),
                        ("Toggle series panel", &["B"]),
                        ("Reset view", &["R"]),
                    ],
                );
            });
        if close_clicked || modal.should_close() {
            self.show_controls = false;
        }
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        self.handle_events(ctx);
        let title = match self.selected.and_then(|index| self.series.get(index)) {
            Some(series) => format!("Trislice — {}", series.name()),
            None => "Trislice".into(),
        };
        if title != self.window_title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.window_title = title;
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_keys(&ctx);

        let window_w = ctx.content_rect().width();
        let top_frame = egui::Frame::new()
            .fill(theme::BACKGROUND)
            .inner_margin(egui::Margin::symmetric(10, 7));
        egui::Panel::top("toolbar")
            .frame(top_frame)
            .show_separator_line(true)
            .show(ui, |ui| self.toolbar(ui));

        let status_frame = egui::Frame::new()
            .fill(theme::BACKGROUND)
            .inner_margin(egui::Margin::symmetric(10, 4));
        egui::Panel::bottom("status")
            .frame(status_frame)
            .show_separator_line(true)
            .show(ui, |ui| self.status(ui));

        if !self.series.is_empty() && self.show_sidebar {
            let max_left = if window_w < 960.0 {
                188.0
            } else {
                (window_w * 0.28).clamp(200.0, 360.0)
            };
            egui::Panel::left("series")
                .frame(egui::Frame::new().fill(theme::BACKGROUND))
                .default_size(224.0_f32.min(max_left))
                .size_range(168.0..=max_left)
                .resizable(true)
                .show_separator_line(true)
                .show(ui, |ui| self.sidebar(ui));
        }

        if matches!(self.view, Some(View::Volume(_) | View::Stack(_))) && self.show_inspector {
            let max_right = if window_w < 960.0 {
                220.0
            } else {
                (window_w * 0.30).clamp(220.0, 340.0)
            };
            egui::Panel::right("inspector")
                .frame(egui::Frame::new().fill(theme::BACKGROUND))
                .default_size(252.0_f32.min(max_right))
                .size_range(198.0..=max_right)
                .resizable(true)
                .show_separator_line(true)
                .show(ui, |ui| self.inspector(ui));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BACKGROUND))
            .show(ui, |ui| self.panes(ui));

        self.controls_modal(&ctx);

        if ctx.input(|input| !input.raw.hovered_files.is_empty()) {
            let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop"));
            let painter = ctx.layer_painter(layer);
            let screen = ctx.content_rect();
            painter.rect_filled(
                screen,
                0.0,
                Color32::from_rgba_unmultiplied(13, 15, 19, 214),
            );
            let card = Align2::CENTER_CENTER.align_size_within_rect(vec2(320.0, 148.0), screen);
            painter.rect(
                card,
                theme::RADIUS,
                theme::RAISED,
                Stroke::new(2.0, theme::BORDER_STRONG),
                StrokeKind::Inside,
            );
            ui::paint_icon(
                &painter,
                Rect::from_center_size(card.center() - vec2(0.0, 22.0), vec2(32.0, 32.0)),
                Icon::FolderOpen,
                theme::TEXT,
            );
            painter.text(
                card.center() + vec2(0.0, 14.0),
                Align2::CENTER_CENTER,
                "Drop a folder to open",
                FontId::proportional(16.0),
                theme::TEXT,
            );
            if self.view.is_some() {
                painter.text(
                    card.center() + vec2(0.0, 36.0),
                    Align2::CENTER_CENTER,
                    "Replaces current studies",
                    FontId::proportional(12.0),
                    theme::MUTED,
                );
            }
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
fn apply_to_pane(
    view: &mut VolumeView,
    pane: Pane,
    input: &Input,
    rect: Option<Rect>,
    time: f64,
    rotation_mode: RotationMode,
) {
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
                Drag::Window => view.window = adjust(view.window, view.start_window, delta),
                Drag::Roll => {}
            }
        }
        Pane::Solid => {
            let before = (
                view.solid.zoom,
                view.solid.pan,
                view.orientation,
                view.shift,
            );
            let zoom = f64::from(input.zoom) * 1.1f64.powi(-input.steps);
            view.solid.zoom = (view.solid.zoom * zoom).clamp(0.2, 40.0);
            if let (Some((drag, delta)), Some(rect)) = (input.drag, rect) {
                let rad_per_point = PI / f64::from(rect.width().min(rect.height())).max(1.0);
                match drag {
                    Drag::Primary => {
                        let dx = f64::from(delta.x) * rad_per_point;
                        let dy = f64::from(delta.y) * rad_per_point;
                        view.orientation = match rotation_mode {
                            RotationMode::Upright => {
                                SolidView::orbit_upright(view.orientation, dx, dy)
                            }
                            RotationMode::Free => SolidView::orbit_free(view.orientation, dx, dy),
                        };
                    }
                    Drag::Roll => {
                        if rotation_mode == RotationMode::Free {
                            view.orientation = SolidView::roll(
                                view.orientation,
                                f64::from(delta.x) * rad_per_point,
                            );
                        }
                    }
                    Drag::Pan => {
                        let mm_per_point = fit(view, pane, rect) / view.solid.zoom;
                        view.solid.pan += DVec2::new(delta.x.into(), delta.y.into()) * mm_per_point;
                    }
                    Drag::Window if view.preset == Preset::Projection => {
                        view.window = adjust(view.window, view.start_window, delta);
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
                    view.orientation,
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
fn adjust(window: Window, start: Window, delta: Vec2) -> Window {
    let narrowest = start.narrowest();
    let width = window.width.max(narrowest);
    Window {
        width: (width * (f64::from(delta.x) * 0.006).exp()).clamp(narrowest, 200_000.0),
        center: window.center + f64::from(delta.y) * width * 0.003,
    }
}

fn pane_id(pane: Pane) -> egui::Id {
    egui::Id::unique(("pane", pane.name()))
}

fn panel_header(ui: &mut egui::Ui, title: &str, right_label: &str) {
    egui::Frame::new()
        .inner_margin(egui::Margin::symmetric(12, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).size(10.5).color(theme::MUTED));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(right_label)
                            .font(FontId::monospace(10.5))
                            .color(theme::MUTED),
                    );
                });
            });
        });
    draw_hairline(ui);
}

fn draw_hairline(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().hline(
        rect.x_range(),
        rect.center().y,
        Stroke::new(1.0, theme::BORDER_SUBTLE),
    );
}

fn window_controls(
    ui: &mut egui::Ui,
    window: &mut Window,
    start: Window,
    is_ct: bool,
    inverted: bool,
) {
    if is_ct {
        let gap = 5.0;
        let cell_w = ((ui.available_width() - gap) * 0.5).max(50.0);
        for row in WINDOWS.chunks(2) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for &(name, key_label, _, preset) in row {
                    ui.allocate_ui(vec2(cell_w, 26.0), |ui| {
                        let selected = *window == preset;
                        if ui::window_preset_button(ui, name, Some(key_label), selected).clicked() {
                            *window = preset;
                        }
                    });
                }
            });
        }
        let matches_ct_preset = WINDOWS.iter().any(|(_, _, _, preset)| *preset == start);
        if !matches_ct_preset
            && ui::window_preset_button(ui, "DICOM default", None, *window == start).clicked()
        {
            *window = start;
        }
    }

    // Direct numeric Width & Level drag inputs.
    let speed = if start.width < 1.0 {
        start.width / 250.0
    } else {
        (start.width / 250.0).clamp(0.5, 25.0)
    };
    let places = decimals(start.width);
    let gap = 6.0;
    let col_w = ((ui.available_width() - gap) * 0.5).max(60.0);
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        numeric_field(
            ui,
            col_w,
            "W",
            "Window width",
            &mut window.width,
            start.narrowest()..=200_000.0,
            speed,
            places,
        );
        numeric_field(
            ui,
            col_w,
            "L",
            "Window level",
            &mut window.center,
            -100_000.0..=100_000.0,
            speed,
            places,
        );
    });

    let bounds = if is_ct {
        [-1000.0, 3000.0]
    } else {
        let half = if start.width < 1.0 {
            start.width * 1.25
        } else {
            (start.width * 1.25).max(50.0)
        };
        [start.center - half, start.center + half]
    };
    ui::window_range_bar(ui, *window, bounds, inverted);
}

#[allow(clippy::too_many_arguments)]
fn numeric_field(
    ui: &mut egui::Ui,
    width: f32,
    prefix: &str,
    accessible_name: &str,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    speed: f64,
    places: usize,
) {
    egui::Frame::new()
        .fill(theme::WELL)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.set_width((width - 14.0).max(40.0));
            ui.spacing_mut().interact_size.y = 20.0;
            // Keeps the value as tall as the row, level with its letter.
            ui.spacing_mut().button_padding.y = 0.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let label = ui.label(
                    RichText::new(prefix)
                        .font(FontId::monospace(11.0))
                        .color(theme::MUTED),
                );
                ui.style_mut().override_font_id = Some(FontId::monospace(11.5));
                ui.style_mut().visuals.widgets.inactive.bg_fill = Color32::TRANSPARENT;
                ui.style_mut().visuals.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
                ui.style_mut().visuals.widgets.inactive.bg_stroke = Stroke::NONE;
                ui.style_mut().visuals.widgets.hovered.bg_fill = Color32::TRANSPARENT;
                ui.style_mut().visuals.widgets.hovered.weak_bg_fill = Color32::TRANSPARENT;
                ui.style_mut().visuals.widgets.hovered.bg_stroke = Stroke::NONE;
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add(
                        egui::DragValue::new(value)
                            .range(range)
                            .speed(speed)
                            .max_decimals(places),
                    )
                    .labelled_by(label.id)
                    .on_hover_text(accessible_name);
                });
            });
        });
}

fn solid_inspector(
    ui: &mut egui::Ui,
    view: &mut VolumeView,
    rotation_mode: &mut RotationMode,
    is_ct: bool,
    time: f64,
) {
    let before = (view.preset, view.shift, view.orientation);
    let choices = Preset::choices(is_ct);
    let gap = 5.0;
    let cell_w = ((ui.available_width() - gap) * 0.5).max(50.0);
    for row in choices.chunks(2) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for &preset in row {
                let ramp = preset_ramp(preset, view.start_window);
                ui.allocate_ui(vec2(cell_w, 32.0), |ui| {
                    if ui::volume_preset_button(ui, preset.name(), view.preset == preset, &ramp)
                        .clicked()
                    {
                        view.preset = preset;
                    }
                });
            }
        });
    }
    if view.preset != before.0 {
        view.shift = 0.0;
    }

    if view.preset != Preset::Projection {
        let range = view.preset.shift_range(view.start_window);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Threshold").size(11.5).color(theme::MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let places = decimals(range);
                let moved = view.shift.abs() >= 0.5 * 0.1f64.powi(places as i32);
                let shift_text = if !moved {
                    format!("0{}", view.unit)
                } else {
                    format!("{:+.places$}{}", view.shift, view.unit)
                };
                if moved {
                    if ui::micro_action(ui, &shift_text, "Reset 3D threshold")
                        .on_hover_text("Click to reset threshold to 0")
                        .clicked()
                    {
                        view.shift = 0.0;
                    }
                } else {
                    ui.label(
                        RichText::new(shift_text)
                            .font(FontId::monospace(11.0))
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });
        });
        ui::threshold_slider(ui, &mut view.shift, range)
            .on_hover_text("Drag to adjust 3D opacity threshold (double-click to reset)");
    }

    // Quick 3D anatomical view angles.
    ui.horizontal(|ui| {
        ui.label(RichText::new("View").size(11.5).color(theme::MUTED));
    });
    let btn_gap = 4.0;
    let btn_w = ((ui.available_width() - btn_gap * (ORIENTATIONS_3D.len() as f32 - 1.0))
        / ORIENTATIONS_3D.len() as f32)
        .max(24.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = btn_gap;
        for &(label, tooltip, yaw, pitch) in &ORIENTATIONS_3D {
            let target = SolidView::from_yaw_pitch(yaw, pitch);
            let active = SolidView::angle_between(view.orientation, target) < 0.05;
            ui.allocate_ui(vec2(btn_w, 24.0), |ui| {
                if ui::compact_chip_button(ui, label, active, tooltip).clicked() {
                    view.orientation = target;
                }
            });
        }
    });

    ui.horizontal(|ui| {
        ui.label(RichText::new("Rotation").size(11.5).color(theme::MUTED));
    });
    if ui::segmented_toggle(
        ui,
        rotation_mode,
        &[
            (
                RotationMode::Upright,
                "Upright",
                "Keep the head axis upright while rotating (turntable)",
            ),
            (
                RotationMode::Free,
                "Free",
                "Rotate freely in all directions (trackball; Ctrl/Cmd + Drag to roll)",
            ),
        ],
    ) && *rotation_mode == RotationMode::Upright
    {
        view.orientation = SolidView::level(view.orientation);
    }

    if before != (view.preset, view.shift, view.orientation) {
        view.touched = time;
    }
}

/// Samples a compact 16-step functional preview ramp from a 3D transfer preset.
fn preset_ramp(preset: Preset, start_window: Window) -> [Color32; 16] {
    if preset == Preset::Projection {
        return std::array::from_fn(|i| {
            let v = (30.0 + 205.0 * (i as f32 / 15.0)).round() as u8;
            Color32::from_gray(v)
        });
    }
    let table = preset.table(start_window, 0.0);
    std::array::from_fn(|i| {
        let index = i * (table.entries.len() - 1) / 15;
        let [r, g, b, a] = table.entries[index];
        let alpha = (f32::from(a) / 255.0).powf(0.55);
        Color32::from_rgb(
            (f32::from(r) * alpha).round() as u8,
            (f32::from(g) * alpha).round() as u8,
            (f32::from(b) * alpha).round() as u8,
        )
    })
}

/// Shared stepper + slider for contrast phases and multi-frame 2D stacks.
fn stepper_slider(ui: &mut egui::Ui, value_1based: &mut usize, total: usize, name: &str) -> bool {
    let before = *value_1based;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let prev = ui::icon_button(
            ui,
            Icon::ChevronLeft,
            &format!("Previous {name}"),
            false,
            &format!("Previous {name}"),
        );
        if prev.clicked() && *value_1based > 1 {
            *value_1based -= 1;
        }
        ui.spacing_mut().slider_width = (ui.available_width() - 34.0).max(40.0);
        let slider = ui.add(egui::Slider::new(value_1based, 1..=total).show_value(false));
        slider.widget_info(|| egui::WidgetInfo::slider(true, *value_1based as f64, name));
        let next = ui::icon_button(
            ui,
            Icon::ChevronRight,
            &format!("Next {name}"),
            false,
            &format!("Next {name}"),
        );
        if next.clicked() && *value_1based < total {
            *value_1based += 1;
        }
    });
    *value_1based != before
}

fn modality_colors(modality: &str) -> (Color32, Color32, Color32) {
    match modality {
        "SR" => (theme::TEXT, theme::SELECTED, theme::BORDER_STRONG),
        _ => (theme::TEXT_SECONDARY, theme::WELL, theme::BORDER),
    }
}

fn series_row(ui: &mut egui::Ui, series: &Series, selected: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 52.0), Sense::click());
    let name = series.name();
    let (icon, fallback_modality, details) = match &series.content {
        Content::Volume(phases) => {
            let mut parts = vec![count(phases[0].frames.len(), "slice")];
            if phases.len() > 1 {
                parts.push(count(phases.len(), "phase"));
            }
            (Icon::Volume3d, "3D", parts.join(" · "))
        }
        Content::Stack(frames) => (Icon::Stack2d, "2D", count(frames.len(), "image")),
        Content::Report { .. } => (Icon::ReportDoc, "SR", "Report".into()),
    };
    let modality = if series.modality.is_empty() {
        fallback_modality
    } else {
        series.modality.as_str()
    };

    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::Role::Button,
            true,
            selected,
            format!("{name}, {modality}, {details}"),
        )
    });

    let (fill, title_color, detail_color) = if selected {
        (theme::SELECTED, theme::TEXT, theme::TEXT_SECONDARY)
    } else if response.hovered() {
        (theme::HOVERED, theme::TEXT, theme::TEXT_SECONDARY)
    } else {
        (Color32::TRANSPARENT, theme::TEXT, theme::MUTED)
    };
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, fill);
    if selected {
        painter.rect_filled(
            Rect::from_min_max(rect.min, pos2(rect.left() + 3.0, rect.bottom())),
            0.0,
            theme::TEXT,
        );
    }
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }

    // Right-aligned modality badge on line 1.
    let (badge_fg, badge_bg, badge_border) = modality_colors(modality);
    let badge_galley = painter.layout_no_wrap(modality.into(), FontId::monospace(10.0), badge_fg);
    let badge_w = (badge_galley.size().x + 9.0).max(24.0);
    let badge_rect = Rect::from_min_size(
        pos2(rect.right() - 10.0 - badge_w, rect.top() + 8.0),
        vec2(badge_w, 16.0),
    );
    painter.rect(
        badge_rect,
        theme::RADIUS_SM,
        badge_bg,
        Stroke::new(1.0, badge_border),
        StrokeKind::Inside,
    );
    painter.galley(
        badge_rect.center() - badge_galley.size() * 0.5,
        badge_galley,
        badge_fg,
    );

    // Line 1: Series description.
    let title_w = (badge_rect.left() - rect.left() - 18.0).max(24.0);
    let mut title_job = egui::text::LayoutJob::simple_singleline(
        name.into(),
        FontId::proportional(12.5),
        title_color,
    );
    title_job.wrap = egui::text::TextWrapping::truncate_at_width(title_w);
    let title_galley = painter.layout_job(title_job);
    painter.galley(
        pos2(rect.left() + 12.0, rect.top() + 8.0),
        title_galley,
        title_color,
    );

    // Line 2: Content type icon + slice/image/report metadata + optional warning dot.
    let line2_y = rect.top() + 35.0;
    ui::paint_icon(
        &painter,
        Rect::from_center_size(pos2(rect.left() + 17.0, line2_y), vec2(11.0, 11.0)),
        icon,
        detail_color,
    );
    let dot_reserve = if series.notice.is_some() { 14.0 } else { 0.0 };
    let mut detail_job = egui::text::LayoutJob::simple_singleline(
        details.clone(),
        FontId::proportional(11.5),
        detail_color,
    );
    detail_job.wrap =
        egui::text::TextWrapping::truncate_at_width((rect.width() - 36.0 - dot_reserve).max(24.0));
    let detail_galley = painter.layout_job(detail_job);
    painter.galley(
        pos2(rect.left() + 27.0, line2_y - detail_galley.size().y * 0.5),
        detail_galley,
        detail_color,
    );

    if series.notice.is_some() {
        painter.circle_filled(pos2(rect.right() - 14.0, line2_y), 3.0, theme::WARNING);
    }

    if let Some(notice) = &series.notice {
        response.on_hover_text(format!("{name}\n{notice}"))
    } else {
        response
    }
}

/// Two lines that show where the other planes cut this one. They leave the crossing and the
/// letters at the edges free.
fn crosshair(painter: &egui::Painter, rect: Rect, plane: Plane, at: Pos2) {
    let gap = 12.0;
    let inner = Rect::from_min_max(rect.min + vec2(30.0, 34.0), rect.max - vec2(36.0, 28.0));
    if !inner.is_positive() {
        return;
    }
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
fn edge_labels(
    painter: &egui::Painter,
    rect: Rect,
    [right, down]: [DVec3; 2],
    has_scrubber: bool,
    header_right: f32,
) {
    let right_inset = if has_scrubber { 22.0 } else { 8.0 };
    let top_inset = if header_right + 18.0 > rect.center().x {
        36.0
    } else {
        8.0
    };
    let inner = Rect::from_min_max(
        rect.min + vec2(8.0, top_inset),
        rect.max - vec2(right_inset, 8.0),
    );
    for (at, align, direction) in [
        (inner.right_center(), Align2::RIGHT_CENTER, right),
        (inner.left_center(), Align2::LEFT_CENTER, -right),
        (inner.center_bottom(), Align2::CENTER_BOTTOM, down),
        (inner.center_top(), Align2::CENTER_TOP, -down),
    ] {
        ui::orientation_chip(painter, at, align, &direction_label(direction));
    }
}

fn shortcut_group(ui: &mut egui::Ui, heading: &str, rows: &[(&str, &[&str])]) {
    ui.label(RichText::new(heading).size(10.5).color(theme::MUTED));
    ui.add_space(6.0);
    for &(action, keys) in rows {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(action)
                    .size(12.5)
                    .color(theme::TEXT_SECONDARY),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for &key in keys.iter().rev() {
                    ui::keycap(ui, key);
                }
            });
        });
        ui.add_space(4.0);
    }
}

fn report_fact_row(ui: &mut egui::Ui, name: &str, value: &str) {
    let left = (ui.available_width() * 0.28).clamp(90.0, 160.0);
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(vec2(left, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.set_width(left);
            ui.label(RichText::new(name).size(12.0).color(theme::MUTED));
        });
        let unfinished = value.contains("unverified") || value.contains("partial");
        if name == "Status" && !unfinished {
            ui::badge(
                ui,
                value,
                theme::SUCCESS,
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
            );
        } else {
            ui.vertical(|ui| ui.label(RichText::new(value).size(12.5).color(theme::TEXT)));
        }
    });
}

fn report_body(ui: &mut egui::Ui, report: &Report) {
    ui.spacing_mut().item_spacing.y = 8.0;
    for (index, line) in report.lines.iter().enumerate() {
        match line {
            Line::Heading { level, text } => {
                if index > 0 {
                    ui.add_space(if *level == 0 { 12.0 } else { 6.0 });
                }
                let (size, color) = if *level == 0 {
                    (15.5, theme::TEXT)
                } else {
                    (13.5, theme::TEXT_SECONDARY)
                };
                ui.label(RichText::new(text).size(size).color(color));
                if *level == 0 {
                    draw_hairline(ui);
                }
            }
            Line::Text { name, text } => {
                if !name.is_empty() {
                    ui.label(RichText::new(name).size(11.5).color(theme::MUTED));
                }
                ui.label(RichText::new(text).size(14.0).color(theme::TEXT));
            }
            Line::Field { name, value } => report_field(ui, name, value),
        }
    }
}

fn report_field(ui: &mut egui::Ui, name: &str, value: &str) {
    let left = (ui.available_width() * 0.28).clamp(90.0, 160.0);
    let numeric = value
        .chars()
        .next()
        .is_some_and(|ch| ch.is_ascii_digit() || ch == '-' || ch == '+');
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(vec2(left, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.set_width(left);
            ui.label(RichText::new(name).size(12.5).color(theme::MUTED));
        });
        ui.vertical(|ui| {
            let text = if numeric {
                RichText::new(value)
                    .font(FontId::monospace(12.5))
                    .color(theme::TEXT)
            } else {
                RichText::new(value).size(13.0).color(theme::TEXT)
            };
            ui.label(text);
        });
    });
    draw_hairline(ui);
}

fn report_plain_text(report: &Report) -> String {
    let mut out = String::new();
    out.push_str(&report.title);
    out.push('\n');
    for (name, value) in &report.facts {
        out.push_str(&format!("{name}: {value}\n"));
    }
    for line in &report.lines {
        match line {
            Line::Heading { text, .. } => out.push_str(&format!("\n{text}\n")),
            Line::Text { name, text } => {
                if !name.is_empty() {
                    out.push_str(&format!("{name}:\n"));
                }
                out.push_str(text);
                out.push('\n');
            }
            Line::Field { name, value } => out.push_str(&format!("{name}: {value}\n")),
        }
    }
    out
}

fn focus_ring(ui: &egui::Ui, rect: Rect, pane: Pane) {
    if ui.memory(|memory| memory.has_focus(pane_id(pane))) {
        ui.painter().rect_stroke(
            rect,
            0.0,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
}

fn number_text(value: f64) -> String {
    if value.fract() == 0.0 || value.abs() >= 1000.0 {
        format!("{value:.0}")
    } else {
        // Two decimals, or three significant digits of small fractions.
        format!("{value:.0$}", decimals(value.abs() * 10.0).max(2))
    }
}

/// Decimal places that tell values apart in a range of this width.
fn decimals(width: f64) -> usize {
    if width < 1.0 {
        (2.0 - width.max(1e-12).log10()).ceil() as usize
    } else {
        0
    }
}

fn count(number: usize, noun: &str) -> String {
    let plural = if number == 1 || noun.ends_with('s') {
        ""
    } else {
        "s"
    };
    format!("{number} {noun}{plural}")
}

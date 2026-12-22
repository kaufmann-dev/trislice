//! Custom flat UI widgets, vector icons and viewport overlays.

use egui::{
    Align, Align2, Color32, FontId, Layout, Painter, Pos2, Rect, Response, RichText, Sense, Shape,
    Stroke, StrokeKind, Ui, UiBuilder, emath::GuiRounding, pos2, vec2,
};

use crate::{geometry::Plane, theme, volume::Window};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    BrandMark,
    SidebarLeft,
    InspectorRight,
    FolderOpen,
    GridAll,
    Cube3d,
    Reset,
    Help,
    Crosshair,
    Labels,
    Invert,
    Maximize,
    Restore,
    Copy,
    Check,
    ChevronLeft,
    ChevronRight,
    Volume3d,
    Stack2d,
    ReportDoc,
    AlertCircle,
    WarningTriangle,
    Close,
    Skull,
}

#[derive(Clone, Copy)]
pub enum SegmentMark {
    Icon(Icon),
    Dot(Color32),
}

#[derive(Clone, Copy)]
pub enum HeaderLead {
    Bar(Color32),
    Icon(Icon),
}

/// Paints a crisp vector icon inside `rect`.
pub fn paint_icon(painter: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let s = rect.width().min(rect.height());
    let o = rect.center() - vec2(s * 0.5, s * 0.5);
    let p = |x: f32, y: f32| pos2(o.x + x * s, o.y + y * s);
    let stroke = Stroke::new((s * 0.095).clamp(1.25, 2.0), color);

    match icon {
        Icon::BrandMark => {
            // Axial CT brain slice in a skull ring with linked MPR crosshairs and an amber focal
            // dot, matching assets/icon.png. Coordinates are those of the logo's 512-unit SVG.
            let k = s / 420.0;
            let q = |x: f32, y: f32| p(0.5 + (x - 256.0) / 420.0, 0.5 + (y - 256.0) / 420.0);
            let ellipse = |rx: f32, ry: f32, steps: usize| -> Vec<Pos2> {
                (0..steps)
                    .map(|i| {
                        let a = std::f32::consts::TAU * (i as f32) / (steps as f32);
                        q(256.0 + rx * a.cos(), 256.0 + ry * a.sin())
                    })
                    .collect()
            };
            let capped = |a: Pos2, b: Pos2, width: f32, color: Color32| {
                painter.line_segment([a, b], Stroke::new(width, color));
                painter.circle_filled(a, width * 0.5, color);
                painter.circle_filled(b, width * 0.5, color);
            };

            painter.add(Shape::convex_polygon(
                ellipse(102.0, 130.0, 32),
                Color32::from_rgb(0x70, 0x85, 0xa3),
                Stroke::NONE,
            ));
            painter.add(Shape::convex_polygon(
                ellipse(44.0, 54.0, 20),
                theme::BACKGROUND,
                Stroke::NONE,
            ));
            painter.add(Shape::closed_line(
                ellipse(132.0, 160.0, 40),
                Stroke::new((28.0 * k).max(1.2), theme::TEXT),
            ));

            // Each arm starts clear of the dot and runs past the skull ring, cut out by a halo.
            let coronal = theme::plane_color(Plane::Coronal);
            let sagittal = theme::plane_color(Plane::Sagittal);
            let arms = [
                (q(97.0, 256.0), q(211.0, 256.0), coronal),
                (q(301.0, 256.0), q(415.0, 256.0), coronal),
                (q(256.0, 69.0), q(256.0, 211.0), sagittal),
                (q(256.0, 301.0), q(256.0, 443.0), sagittal),
            ];
            let arm = (22.0 * k).max(1.0);
            let halo = arm + (24.0 * k).max(1.0);
            for (a, b, _) in arms {
                capped(a, b, halo, theme::BACKGROUND);
            }
            for (a, b, color) in arms {
                capped(a, b, arm, color);
            }
            let center = q(256.0, 256.0);
            painter.circle_filled(center, (34.0 * k).max(1.5), theme::BACKGROUND);
            painter.circle_filled(
                center,
                (22.0 * k).max(1.0),
                theme::plane_color(Plane::Axial),
            );
        }
        Icon::SidebarLeft => {
            let box_rect = Rect::from_min_max(p(0.12, 0.18), p(0.88, 0.82));
            painter.rect_stroke(box_rect, 2.0, stroke, StrokeKind::Inside);
            let split_x = o.x + 0.38 * s;
            painter.line_segment(
                [
                    pos2(split_x, box_rect.top()),
                    pos2(split_x, box_rect.bottom()),
                ],
                stroke,
            );
            let fill_rect = Rect::from_min_max(
                pos2(box_rect.left() + 2.0, box_rect.top() + 2.0),
                pos2(split_x - 1.0, box_rect.bottom() - 2.0),
            );
            painter.rect_filled(fill_rect, 0.5, color.gamma_multiply(0.35));
        }
        Icon::InspectorRight => {
            let box_rect = Rect::from_min_max(p(0.12, 0.18), p(0.88, 0.82));
            painter.rect_stroke(box_rect, 2.0, stroke, StrokeKind::Inside);
            let split_x = o.x + 0.62 * s;
            painter.line_segment(
                [
                    pos2(split_x, box_rect.top()),
                    pos2(split_x, box_rect.bottom()),
                ],
                stroke,
            );
            let fill_rect = Rect::from_min_max(
                pos2(split_x + 1.0, box_rect.top() + 2.0),
                pos2(box_rect.right() - 2.0, box_rect.bottom() - 2.0),
            );
            painter.rect_filled(fill_rect, 0.5, color.gamma_multiply(0.35));
        }
        Icon::FolderOpen => {
            let pts = vec![
                p(0.12, 0.24),
                p(0.40, 0.24),
                p(0.50, 0.34),
                p(0.88, 0.34),
                p(0.88, 0.80),
                p(0.12, 0.80),
            ];
            painter.add(Shape::closed_line(pts, stroke));
        }
        Icon::GridAll => {
            for (x0, x1) in [(0.14, 0.45), (0.55, 0.86)] {
                for (y0, y1) in [(0.14, 0.45), (0.55, 0.86)] {
                    painter.rect_stroke(
                        Rect::from_min_max(p(x0, y0), p(x1, y1)),
                        1.0,
                        stroke,
                        StrokeKind::Inside,
                    );
                }
            }
        }
        Icon::Cube3d => {
            let top = p(0.50, 0.12);
            let tr = p(0.84, 0.31);
            let br = p(0.84, 0.69);
            let bot = p(0.50, 0.88);
            let bl = p(0.16, 0.69);
            let tl = p(0.16, 0.31);
            let center = p(0.50, 0.50);
            painter.add(Shape::closed_line(vec![top, tr, br, bot, bl, tl], stroke));
            painter.line_segment([tl, center], stroke);
            painter.line_segment([tr, center], stroke);
            painter.line_segment([center, bot], stroke);
        }
        Icon::Reset => {
            let center = rect.center();
            let radius = s * 0.34;
            let segments = 16;
            let start = -std::f32::consts::FRAC_PI_2 - 0.35;
            let sweep = std::f32::consts::TAU * 0.74;
            let arc: Vec<Pos2> = (0..=segments)
                .map(|i| {
                    let angle = start + sweep * (i as f32 / segments as f32);
                    center + vec2(angle.cos(), angle.sin()) * radius
                })
                .collect();
            painter.add(Shape::line(arc, stroke));
            let tip = center + vec2(start.cos(), start.sin()) * radius;
            painter.line_segment([tip, tip + vec2(s * 0.18, -s * 0.04)], stroke);
            painter.line_segment([tip, tip + vec2(s * 0.04, s * 0.18)], stroke);
        }
        Icon::Help => {
            painter.circle_stroke(rect.center(), s * 0.39, stroke);
            painter.text(
                rect.center() + vec2(0.0, 0.5),
                Align2::CENTER_CENTER,
                "?",
                FontId::proportional((s * 0.62).max(10.0)),
                color,
            );
        }
        Icon::Crosshair => {
            let c = rect.center();
            let r_in = s * 0.14;
            let r_out = s * 0.40;
            painter.line_segment([pos2(c.x, c.y - r_out), pos2(c.x, c.y - r_in)], stroke);
            painter.line_segment([pos2(c.x, c.y + r_in), pos2(c.x, c.y + r_out)], stroke);
            painter.line_segment([pos2(c.x - r_out, c.y), pos2(c.x - r_in, c.y)], stroke);
            painter.line_segment([pos2(c.x + r_in, c.y), pos2(c.x + r_out, c.y)], stroke);
            painter.circle_stroke(c, s * 0.24, Stroke::new(1.0, color.gamma_multiply(0.75)));
        }
        Icon::Labels => {
            let c = rect.center();
            let d = s * 0.36;
            let t = s * 0.10;
            painter.line_segment([pos2(c.x - t, c.y - d), pos2(c.x + t, c.y - d)], stroke);
            painter.line_segment([pos2(c.x - t, c.y + d), pos2(c.x + t, c.y + d)], stroke);
            painter.line_segment([pos2(c.x - d, c.y - t), pos2(c.x - d, c.y + t)], stroke);
            painter.line_segment([pos2(c.x + d, c.y - t), pos2(c.x + d, c.y + t)], stroke);
            painter.rect_stroke(
                Rect::from_center_size(c, vec2(s * 0.36, s * 0.36)),
                1.0,
                Stroke::new(1.0, color.gamma_multiply(0.6)),
                StrokeKind::Inside,
            );
        }
        Icon::Invert => {
            let c = rect.center();
            let r = s * 0.36;
            painter.circle_stroke(c, r, stroke);
            let steps = 10;
            let half: Vec<Pos2> = (0..=steps)
                .map(|i| {
                    let a = -std::f32::consts::FRAC_PI_2
                        + std::f32::consts::PI * (i as f32 / steps as f32);
                    c + vec2(-a.cos(), a.sin()) * (r - 0.5)
                })
                .collect();
            painter.add(Shape::convex_polygon(half, color, Stroke::NONE));
        }
        Icon::Maximize => {
            // Top-right corner bracket + diagonal
            painter.line_segment([p(0.56, 0.18), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.82, 0.18), p(0.82, 0.44)], stroke);
            painter.line_segment([p(0.56, 0.44), p(0.82, 0.18)], stroke);
            // Bottom-left corner bracket + diagonal
            painter.line_segment([p(0.44, 0.82), p(0.18, 0.82)], stroke);
            painter.line_segment([p(0.18, 0.82), p(0.18, 0.56)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.18, 0.82)], stroke);
        }
        Icon::Restore => {
            // Top-right inward arrow
            painter.line_segment([p(0.56, 0.44), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.56, 0.22), p(0.56, 0.44)], stroke);
            painter.line_segment([p(0.56, 0.44), p(0.78, 0.44)], stroke);
            // Bottom-left inward arrow
            painter.line_segment([p(0.44, 0.56), p(0.18, 0.82)], stroke);
            painter.line_segment([p(0.22, 0.56), p(0.44, 0.56)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.44, 0.78)], stroke);
        }
        Icon::Copy => {
            painter.rect_stroke(
                Rect::from_min_max(p(0.34, 0.34), p(0.84, 0.84)),
                1.5,
                stroke,
                StrokeKind::Inside,
            );
            painter.add(Shape::line(
                vec![
                    p(0.34, 0.64),
                    p(0.18, 0.64),
                    p(0.18, 0.18),
                    p(0.64, 0.18),
                    p(0.64, 0.34),
                ],
                stroke,
            ));
        }
        Icon::Check => {
            painter.add(Shape::line(
                vec![p(0.18, 0.52), p(0.42, 0.74), p(0.84, 0.26)],
                stroke,
            ));
        }
        Icon::ChevronLeft => {
            painter.add(Shape::line(
                vec![p(0.62, 0.22), p(0.34, 0.50), p(0.62, 0.78)],
                stroke,
            ));
        }
        Icon::ChevronRight => {
            painter.add(Shape::line(
                vec![p(0.38, 0.22), p(0.66, 0.50), p(0.38, 0.78)],
                stroke,
            ));
        }
        Icon::Volume3d => {
            // Compact 3-layer stack symbol for 3D volumes in the series list.
            painter.add(Shape::closed_line(
                vec![p(0.50, 0.14), p(0.86, 0.32), p(0.50, 0.50), p(0.14, 0.32)],
                stroke,
            ));
            painter.add(Shape::line(
                vec![p(0.14, 0.52), p(0.50, 0.70), p(0.86, 0.52)],
                stroke,
            ));
            painter.add(Shape::line(
                vec![p(0.14, 0.70), p(0.50, 0.88), p(0.86, 0.70)],
                stroke,
            ));
        }
        Icon::Stack2d => {
            painter.rect_stroke(
                Rect::from_min_max(p(0.14, 0.18), p(0.86, 0.82)),
                1.5,
                stroke,
                StrokeKind::Inside,
            );
            painter.circle_filled(p(0.36, 0.40), s * 0.07, color);
            painter.add(Shape::line(
                vec![p(0.20, 0.74), p(0.44, 0.54), p(0.60, 0.66), p(0.80, 0.46)],
                Stroke::new(1.1, color),
            ));
        }
        Icon::ReportDoc => {
            painter.add(Shape::closed_line(
                vec![
                    p(0.22, 0.12),
                    p(0.62, 0.12),
                    p(0.80, 0.30),
                    p(0.80, 0.88),
                    p(0.22, 0.88),
                ],
                stroke,
            ));
            painter.line_segment([p(0.34, 0.48), p(0.68, 0.48)], Stroke::new(1.1, color));
            painter.line_segment([p(0.34, 0.66), p(0.60, 0.66)], Stroke::new(1.1, color));
        }
        Icon::AlertCircle => {
            painter.circle_stroke(rect.center(), s * 0.39, stroke);
            painter.line_segment([p(0.50, 0.28), p(0.50, 0.56)], stroke);
            painter.circle_filled(p(0.50, 0.70), (s * 0.065).max(1.0), color);
        }
        Icon::WarningTriangle => {
            painter.add(Shape::closed_line(
                vec![p(0.50, 0.14), p(0.88, 0.82), p(0.12, 0.82)],
                stroke,
            ));
            painter.line_segment([p(0.50, 0.38), p(0.50, 0.60)], stroke);
            painter.circle_filled(p(0.50, 0.71), (s * 0.06).max(1.0), color);
        }
        Icon::Close => {
            painter.line_segment([p(0.24, 0.24), p(0.76, 0.76)], stroke);
            painter.line_segment([p(0.76, 0.24), p(0.24, 0.76)], stroke);
        }
        Icon::Skull => {
            // Geometric skull outline: rounded cranium dome, twin orbits, nasal notch, teeth.
            let mut contour = Vec::with_capacity(18);
            let steps = 10usize;
            for i in 0..=steps {
                let a = std::f32::consts::PI * (1.0 - i as f32 / steps as f32);
                contour.push(p(0.50 + 0.34 * a.cos(), 0.44 - 0.31 * a.sin()));
            }
            contour.extend([
                p(0.80, 0.58),
                p(0.70, 0.67),
                p(0.68, 0.86),
                p(0.32, 0.86),
                p(0.30, 0.67),
                p(0.20, 0.58),
            ]);
            painter.add(Shape::closed_line(contour, stroke));
            let eye_r = (s * 0.085).clamp(1.2, 2.0);
            painter.circle_filled(p(0.36, 0.46), eye_r, color);
            painter.circle_filled(p(0.64, 0.46), eye_r, color);
            let detail = Stroke::new((s * 0.08).clamp(1.0, 1.5), color);
            painter.line_segment([p(0.50, 0.56), p(0.50, 0.65)], detail);
            painter.line_segment([p(0.44, 0.74), p(0.44, 0.86)], detail);
            painter.line_segment([p(0.56, 0.74), p(0.56, 0.86)], detail);
        }
    }
}

/// Square flat icon button (28x28) with crisp hover, active and focus states.
pub fn icon_button(ui: &mut Ui, icon: Icon, label: &str, active: bool, tooltip: &str) -> Response {
    let (rect, response) = ui.allocate_exact_size(vec2(28.0, 28.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, active, label));
    let (fill, border, fg) = if active {
        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
    } else if response.hovered() {
        (theme::HOVERED, theme::BORDER, theme::TEXT)
    } else {
        (Color32::TRANSPARENT, Color32::TRANSPARENT, theme::MUTED)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
    paint_icon(
        painter,
        Rect::from_center_size(rect.center(), vec2(15.0, 15.0)),
        icon,
        fg,
    );
    response.on_hover_text(tooltip)
}

/// Text button with optional leading vector icon and optional trailing shortcut badge.
pub fn action_button(
    ui: &mut Ui,
    icon: Option<Icon>,
    label: &str,
    active: bool,
    shortcut: Option<&str>,
) -> Response {
    let font = FontId::proportional(12.5);
    let galley = ui.painter().layout_no_wrap(label.into(), font, theme::TEXT);
    let icon_w = if icon.is_some() { 18.0 } else { 0.0 };
    let key_galley = shortcut.map(|text| {
        ui.painter()
            .layout_no_wrap(text.into(), FontId::monospace(10.5), theme::MUTED)
    });
    let key_w = key_galley.as_ref().map_or(0.0, |g| g.size().x + 10.0 + 8.0);
    let width = (galley.size().x + icon_w + key_w + 18.0).ceil();
    let (rect, response) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, active, label));

    let (fill, border, fg) = match (active, response.hovered()) {
        (true, false) => (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT),
        (true, true) => (theme::SELECTED, theme::TEXT_SECONDARY, theme::TEXT),
        (false, true) => (theme::HOVERED, theme::BORDER, theme::TEXT),
        (false, false) => (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT),
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
    let mut x = rect.left() + 9.0;
    if let Some(icon) = icon {
        let icon_rect = Rect::from_center_size(pos2(x + 7.0, rect.center().y), vec2(14.0, 14.0));
        paint_icon(painter, icon_rect, icon, fg);
        x += icon_w;
    }
    painter.galley(pos2(x, rect.center().y - galley.size().y * 0.5), galley, fg);
    if let Some(key_galley) = key_galley {
        let kw = key_galley.size().x + 10.0;
        let key_rect = Rect::from_center_size(
            pos2(rect.right() - 7.0 - kw * 0.5, rect.center().y),
            vec2(kw, 18.0),
        );
        painter.rect(
            key_rect,
            theme::RADIUS_SM,
            theme::WELL,
            Stroke::new(1.0, theme::BORDER),
            StrokeKind::Inside,
        );
        painter.galley(
            key_rect.center() - key_galley.size() * 0.5,
            key_galley,
            theme::MUTED,
        );
    }
    response
}

/// Interactive flat card row for launching the built-in example scan from the empty state.
pub fn example_card(
    ui: &mut Ui,
    title: &str,
    badge_text: &str,
    badge_colors: (Color32, Color32, Color32),
    subtitle: &str,
) -> Response {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(width, 58.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, title));

    let (fill, border, chevron_color) = if response.hovered() {
        (theme::HOVERED, theme::BORDER, theme::TEXT)
    } else {
        (theme::CONTROL, theme::BORDER_SUBTLE, theme::MUTED)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }

    let well = Rect::from_min_size(
        pos2(rect.left() + 11.0, rect.center().y - 18.0),
        vec2(36.0, 36.0),
    );
    painter.rect(
        well,
        theme::RADIUS_SM,
        theme::WELL,
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    paint_icon(
        painter,
        Rect::from_center_size(well.center(), vec2(20.0, 20.0)),
        Icon::Skull,
        theme::TEXT,
    );

    let chevron =
        Rect::from_center_size(pos2(rect.right() - 16.0, rect.center().y), vec2(14.0, 14.0));
    paint_icon(painter, chevron, Icon::ChevronRight, chevron_color);

    let text_x = well.right() + 11.0;
    let max_text_w = (chevron.left() - 8.0 - text_x).max(40.0);

    let title_galley =
        painter.layout_no_wrap(title.into(), FontId::proportional(13.0), theme::TEXT);
    let title_y = rect.top() + 19.0;
    painter.galley(
        pos2(text_x, title_y - title_galley.size().y * 0.5),
        title_galley.clone(),
        theme::TEXT,
    );

    let (fg, bg, bdr) = badge_colors;
    let badge_galley = painter.layout_no_wrap(badge_text.into(), FontId::monospace(10.5), fg);
    let badge_w = badge_galley.size().x + 10.0;
    let badge_x = text_x + title_galley.size().x + 7.0;
    if badge_x + badge_w <= chevron.left() - 6.0 {
        let badge_rect =
            Rect::from_center_size(pos2(badge_x + badge_w * 0.5, title_y), vec2(badge_w, 17.0));
        painter.rect(
            badge_rect,
            theme::RADIUS_SM,
            bg,
            Stroke::new(1.0, bdr),
            StrokeKind::Inside,
        );
        painter.galley(
            badge_rect.center() - badge_galley.size() * 0.5,
            badge_galley,
            fg,
        );
    }

    let mut sub_job = egui::text::LayoutJob::simple_singleline(
        subtitle.into(),
        FontId::proportional(11.5),
        theme::MUTED,
    );
    sub_job.wrap = egui::text::TextWrapping::truncate_at_width(max_text_w);
    let sub_galley = painter.layout_job(sub_job);
    painter.galley(
        pos2(text_x, rect.top() + 39.0 - sub_galley.size().y * 0.5),
        sub_galley,
        theme::MUTED,
    );

    response
}

/// Recessed segmented switcher for viewport layouts, with color dots or icons per segment.
pub fn layout_segments<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    choices: &[(T, &str, SegmentMark)],
) {
    egui::Frame::new()
        .fill(theme::WELL)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(theme::RADIUS)
        .inner_margin(1.0)
        .show(ui, |ui| {
            // Rows are at least as tall as a control, which would pad the segments.
            ui.spacing_mut().interact_size.y = 24.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for &(choice, name, mark) in choices {
                    let selected = *value == choice;
                    let font = FontId::proportional(12.5);
                    let galley = ui.painter().layout_no_wrap(name.into(), font, theme::TEXT);
                    let mark_w = match mark {
                        SegmentMark::Dot(_) => 11.0,
                        SegmentMark::Icon(_) => 16.0,
                    };
                    let width = (galley.size().x + mark_w + 14.0).ceil();
                    let (rect, response) =
                        ui.allocate_exact_size(vec2(width, 24.0), Sense::click());
                    response.widget_info(|| {
                        egui::WidgetInfo::selected(egui::Role::Button, true, selected, name)
                    });
                    let (fill, border, fg) = if selected {
                        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
                    } else if response.hovered() {
                        (theme::HOVERED, Color32::TRANSPARENT, theme::TEXT)
                    } else {
                        (
                            Color32::TRANSPARENT,
                            Color32::TRANSPARENT,
                            theme::TEXT_SECONDARY,
                        )
                    };
                    let painter = ui.painter();
                    painter.rect(
                        rect,
                        theme::RADIUS_SM,
                        fill,
                        Stroke::new(1.0, border),
                        StrokeKind::Inside,
                    );
                    if response.has_focus() {
                        painter.rect_stroke(
                            rect,
                            theme::RADIUS_SM,
                            Stroke::new(2.0, theme::FOCUS),
                            StrokeKind::Inside,
                        );
                    }
                    let mut x = rect.left() + 7.0;
                    match mark {
                        SegmentMark::Dot(color) => {
                            painter.circle_filled(pos2(x + 3.0, rect.center().y), 3.0, color);
                            x += mark_w;
                        }
                        SegmentMark::Icon(icon) => {
                            paint_icon(
                                painter,
                                Rect::from_center_size(
                                    pos2(x + 6.0, rect.center().y),
                                    vec2(12.0, 12.0),
                                ),
                                icon,
                                fg,
                            );
                            x += mark_w;
                        }
                    }
                    painter.galley(pos2(x, rect.center().y - galley.size().y * 0.5), galley, fg);
                    if response.clicked() {
                        *value = choice;
                    }
                }
            });
        });
}

/// Clearly separated inspector section with uppercase header and flat raised card.
pub fn inspector_section(
    ui: &mut Ui,
    title: &str,
    right: impl FnOnce(&mut Ui),
    body: impl FnOnce(&mut Ui),
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.horizontal(|ui| {
            ui.label(RichText::new(title).size(10.5).color(theme::MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), right);
        });
        egui::Frame::new()
            .fill(theme::RAISED)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(theme::RADIUS)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                body(ui);
            });
    });
}

/// Quiet clickable micro-link used in section headers (e.g., per-section Reset).
pub fn micro_action(ui: &mut Ui, text: &str, accessible_label: &str) -> Response {
    let font = FontId::proportional(11.0);
    let galley = ui.painter().layout_no_wrap(text.into(), font, theme::MUTED);
    let (rect, response) =
        ui.allocate_exact_size(vec2(galley.size().x + 8.0, 18.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, accessible_label));
    let color = if response.hovered() {
        theme::TEXT
    } else {
        theme::MUTED
    };
    if response.hovered() {
        ui.painter()
            .rect_filled(rect, theme::RADIUS_SM, theme::CONTROL);
    }
    if response.has_focus() {
        ui.painter().rect_stroke(
            rect,
            theme::RADIUS_SM,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, color);
    response
}

/// Selectable 2D window preset chip with optional monospace shortcut keycap on the right.
pub fn window_preset_button(
    ui: &mut Ui,
    name: &str,
    shortcut: Option<&str>,
    selected: bool,
) -> Response {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(width, 26.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, selected, name));
    let (fill, border, fg) = if selected {
        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
    } else if response.hovered() {
        (theme::HOVERED, theme::BORDER, theme::TEXT)
    } else {
        (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT_SECONDARY)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS_SM,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }

    let key_space = if shortcut.is_some() { 20.0 } else { 0.0 };
    let mut job =
        egui::text::LayoutJob::simple_singleline(name.into(), FontId::proportional(11.5), fg);
    job.wrap =
        egui::text::TextWrapping::truncate_at_width((rect.width() - 10.0 - key_space).max(20.0));
    let galley = painter.layout_job(job);
    painter.galley(
        pos2(rect.left() + 6.0, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );

    if let Some(key) = shortcut {
        let key_rect =
            Rect::from_center_size(pos2(rect.right() - 12.0, rect.center().y), vec2(16.0, 16.0));
        painter.rect(
            key_rect,
            3.0,
            if selected {
                theme::BACKGROUND
            } else {
                theme::WELL
            },
            Stroke::new(1.0, theme::BORDER),
            StrokeKind::Inside,
        );
        painter.text(
            key_rect.center(),
            Align2::CENTER_CENTER,
            key,
            FontId::monospace(10.0),
            if selected { theme::TEXT } else { theme::MUTED },
        );
    }
    response
}

/// Selectable 3D rendering preset chip with a live color-ramp bar sampled from the transfer table.
pub fn volume_preset_button(ui: &mut Ui, name: &str, selected: bool, ramp: &[Color32]) -> Response {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(width, 32.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, selected, name));
    let (fill, border, fg) = if selected {
        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
    } else if response.hovered() {
        (theme::HOVERED, theme::BORDER, theme::TEXT)
    } else {
        (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT_SECONDARY)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS_SM,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }

    let mut job =
        egui::text::LayoutJob::simple_singleline(name.into(), FontId::proportional(11.5), fg);
    job.wrap = egui::text::TextWrapping::truncate_at_width((rect.width() - 12.0).max(20.0));
    let galley = painter.layout_job(job);
    painter.galley(pos2(rect.left() + 7.0, rect.top() + 5.0), galley, fg);

    if !ramp.is_empty() {
        let bar = Rect::from_min_max(
            pos2(rect.left() + 7.0, rect.bottom() - 6.5),
            pos2(rect.right() - 7.0, rect.bottom() - 3.5),
        );
        painter.rect_filled(bar, 1.5, theme::CANVAS);
        let step = bar.width() / ramp.len() as f32;
        for (i, &color) in ramp.iter().enumerate() {
            let seg = Rect::from_min_max(
                pos2(bar.left() + i as f32 * step, bar.top()),
                pos2(bar.left() + (i + 1) as f32 * step + 0.5, bar.bottom()),
            );
            painter.rect_filled(seg, 0.0, color);
        }
    }
    response
}

/// Visualizes the active 2D Window/Level ramp across a reference intensity range.
pub fn window_range_bar(ui: &mut Ui, window: Window, bounds: [f64; 2], inverted: bool) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 12.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 3.0, theme::WELL);

    let span = bounds[1] - bounds[0];
    let inner = rect.shrink(1.0);
    let steps = 36usize;
    let step_w = inner.width() / steps as f32;
    let (gain, bias) = window.gain_bias();
    for i in 0..steps {
        let frac = (i as f64 + 0.5) / steps as f64;
        let value = bounds[0] + frac * span;
        let mut gray = (value * gain + bias).clamp(0.0, 1.0);
        if inverted {
            gray = 1.0 - gray;
        }
        let g = (gray * 230.0).round() as u8;
        let seg = Rect::from_min_max(
            pos2(inner.left() + i as f32 * step_w, inner.top()),
            pos2(
                (inner.left() + (i + 1) as f32 * step_w + 0.5).min(inner.right()),
                inner.bottom(),
            ),
        );
        painter.rect_filled(seg, 0.0, Color32::from_gray(g));
    }

    // Mark window center position if inside bounds.
    let center_t = ((window.center - bounds[0]) / span).clamp(0.0, 1.0) as f32;
    let cx = inner.left() + center_t * inner.width();
    painter.vline(cx, inner.y_range(), Stroke::new(1.5, theme::TEXT));
    painter.rect_stroke(
        rect,
        3.0,
        Stroke::new(1.0, theme::BORDER),
        StrokeKind::Inside,
    );
}

/// Custom flat threshold slider with a visible zero-center tick mark.
pub fn threshold_slider(ui: &mut Ui, shift: &mut f64, range: f64) -> Response {
    let width = ui.available_width();
    let (rect, mut response) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click_and_drag());
    response.widget_info(|| egui::WidgetInfo::slider(true, *shift, "3D threshold"));

    let track_inset = 7.0;
    let track_left = rect.left() + track_inset;
    let track_right = rect.right() - track_inset;
    let track_w = (track_right - track_left).max(1.0);
    let cy = rect.center().y;

    if (response.dragged() || response.clicked())
        && let Some(pointer) = response.interact_pointer_pos()
    {
        let t = ((pointer.x - track_left) / track_w).clamp(0.0, 1.0);
        *shift = (f64::from(t) * 2.0 - 1.0) * range;
        response.mark_changed();
    }
    if response.double_clicked() {
        *shift = 0.0;
        response.mark_changed();
    }
    if response.has_focus() {
        let filter = egui::EventFilter {
            horizontal_arrows: true,
            ..Default::default()
        };
        ui.memory_mut(|memory| memory.set_focus_lock_filter(response.id, filter));
        let steps = ui.input(|input| {
            input.num_presses(egui::Key::ArrowRight) as f64
                - input.num_presses(egui::Key::ArrowLeft) as f64
        });
        if steps != 0.0 {
            *shift = (*shift + steps * range / 100.0).clamp(-range, range);
            response.mark_changed();
        }
    }

    let t = ((*shift / range.max(1e-6)) * 0.5 + 0.5).clamp(0.0, 1.0) as f32;
    let handle_x = track_left + t * track_w;
    let mid_x = track_left + 0.5 * track_w;

    let painter = ui.painter();
    let track = Rect::from_min_max(pos2(track_left, cy - 2.5), pos2(track_right, cy + 2.5));
    painter.rect_filled(track, 2.5, theme::WELL);
    painter.rect_stroke(
        track,
        2.5,
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    // Fill between neutral zero and current handle.
    let fill = Rect::from_min_max(
        pos2(mid_x.min(handle_x), cy - 2.5),
        pos2(mid_x.max(handle_x), cy + 2.5),
    );
    painter.rect_filled(fill, 2.5, theme::BORDER_STRONG);

    // Neutral zero tick mark.
    painter.vline(
        mid_x,
        (cy - 5.0)..=(cy + 5.0),
        Stroke::new(1.0, theme::MUTED),
    );

    // Handle knob.
    let active = response.dragged() || response.hovered();
    painter.circle(
        pos2(handle_x, cy),
        if active { 6.5 } else { 5.5 },
        if active {
            theme::TEXT
        } else {
            theme::TEXT_SECONDARY
        },
        Stroke::new(1.5, theme::BACKGROUND),
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS_SM,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
    response
}

/// Compact row toggle with icon, label, shortcut keycap and clear on/off indicator.
pub fn display_toggle(
    ui: &mut Ui,
    icon: Icon,
    label: &str,
    shortcut: &str,
    active: &mut bool,
) -> Response {
    let width = ui.available_width();
    let (rect, mut response) = ui.allocate_exact_size(vec2(width, 25.0), Sense::click());
    if response.clicked() {
        *active = !*active;
        response.mark_changed();
    }
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, *active, label));

    let (fill, border, fg) = if *active {
        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
    } else if response.hovered() {
        (theme::HOVERED, theme::BORDER, theme::TEXT)
    } else {
        (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT_SECONDARY)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS_SM,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }

    paint_icon(
        painter,
        Rect::from_center_size(pos2(rect.left() + 15.0, rect.center().y), vec2(13.0, 13.0)),
        icon,
        fg,
    );
    let mut job =
        egui::text::LayoutJob::simple_singleline(label.into(), FontId::proportional(12.0), fg);
    job.wrap = egui::text::TextWrapping::truncate_at_width((rect.width() - 62.0).max(20.0));
    let galley = painter.layout_job(job);
    painter.galley(
        pos2(rect.left() + 27.0, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );

    let key_rect =
        Rect::from_center_size(pos2(rect.right() - 14.0, rect.center().y), vec2(17.0, 17.0));
    painter.rect(
        key_rect,
        3.0,
        if *active {
            theme::BACKGROUND
        } else {
            theme::WELL
        },
        Stroke::new(1.0, theme::BORDER),
        StrokeKind::Inside,
    );
    painter.text(
        key_rect.center(),
        Align2::CENTER_CENTER,
        shortcut,
        FontId::monospace(10.0),
        if *active { theme::TEXT } else { theme::MUTED },
    );
    response
}

/// Compact orientation preset button (e.g. A / P / L / R / H) inside a flat strip.
pub fn compact_chip_button(ui: &mut Ui, label: &str, active: bool, tooltip: &str) -> Response {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(width, 24.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, active, tooltip));
    let (fill, border, fg) = if active {
        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
    } else if response.hovered() {
        (theme::HOVERED, theme::BORDER, theme::TEXT)
    } else {
        (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT_SECONDARY)
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            theme::RADIUS_SM,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::monospace(11.5),
        fg,
    );
    response.on_hover_text(tooltip)
}

/// Equal-width recessed segmented selector for mutually exclusive options in the inspector.
pub fn segmented_toggle<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: &mut T,
    choices: &[(T, &str, &str)],
) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .fill(theme::WELL)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(theme::RADIUS)
        .inner_margin(1.0)
        .show(ui, |ui| {
            // Rows are at least as tall as a control, which would pad the segments.
            ui.spacing_mut().interact_size.y = 24.0;
            let gap = 2.0;
            let count = choices.len().max(1) as f32;
            let seg_w = ((ui.available_width() - gap * (count - 1.0)) / count).max(24.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for &(choice, label, tooltip) in choices {
                    let selected = *value == choice;
                    let (rect, response) =
                        ui.allocate_exact_size(vec2(seg_w, 24.0), Sense::click());
                    response.widget_info(|| {
                        egui::WidgetInfo::selected(egui::Role::Button, true, selected, label)
                    });
                    let (fill, border, fg) = if selected {
                        (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
                    } else if response.hovered() {
                        (theme::HOVERED, Color32::TRANSPARENT, theme::TEXT)
                    } else {
                        (
                            Color32::TRANSPARENT,
                            Color32::TRANSPARENT,
                            theme::TEXT_SECONDARY,
                        )
                    };
                    let painter = ui.painter();
                    painter.rect(
                        rect,
                        theme::RADIUS_SM,
                        fill,
                        Stroke::new(1.0, border),
                        StrokeKind::Inside,
                    );
                    if response.has_focus() {
                        painter.rect_stroke(
                            rect,
                            theme::RADIUS_SM,
                            Stroke::new(2.0, theme::FOCUS),
                            StrokeKind::Inside,
                        );
                    }
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(11.5),
                        fg,
                    );
                    if response.on_hover_text(tooltip).clicked() && !selected {
                        *value = choice;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// Flat monospace badge (e.g. modality tag `CT`, `MR`, `DX`, `SR` or status badge).
pub fn badge(ui: &mut Ui, text: &str, fg: Color32, bg: Color32, border: Color32) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.into(), FontId::monospace(10.5), fg);
    let size = vec2(galley.size().x + 10.0, 18.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect(
        rect,
        theme::RADIUS_SM,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, fg);
}

/// Flat monospace keyboard shortcut keycap for the Controls modal.
pub fn keycap(ui: &mut Ui, text: &str) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.into(), FontId::monospace(11.0), theme::TEXT);
    let size = vec2((galley.size().x + 12.0).max(22.0), 22.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect(
        rect,
        theme::RADIUS_SM,
        theme::WELL,
        Stroke::new(1.0, theme::BORDER),
        StrokeKind::Inside,
    );
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, theme::TEXT);
}

/// Semantic status bar pill with leading icon and truncated label + full tooltip.
pub fn status_pill(ui: &mut Ui, is_error: bool, text: &str) {
    let (fg, bg, border, icon) = if is_error {
        (
            theme::ERROR,
            theme::ERROR_BG,
            theme::ERROR_BORDER,
            Icon::AlertCircle,
        )
    } else {
        (
            theme::WARNING,
            theme::WARNING_BG,
            theme::WARNING_BORDER,
            Icon::WarningTriangle,
        )
    };
    let max_w = ui.available_width().clamp(80.0, 420.0);
    let mut job =
        egui::text::LayoutJob::simple_singleline(text.into(), FontId::proportional(11.5), fg);
    job.wrap = egui::text::TextWrapping::truncate_at_width((max_w - 26.0).max(40.0));
    let galley = ui.painter().layout_job(job);
    let width = (galley.size().x + 26.0).min(max_w);
    let (rect, response) = ui.allocate_exact_size(vec2(width, 20.0), Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, text));
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    paint_icon(
        painter,
        Rect::from_center_size(pos2(rect.left() + 10.0, rect.center().y), vec2(11.0, 11.0)),
        icon,
        fg,
    );
    painter.galley(
        pos2(rect.left() + 19.0, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
    response.on_hover_text(text);
}

/// Translucent dark viewport title chip in the top-left corner of a pane. Returns its rect.
pub fn viewport_header_chip(
    painter: &Painter,
    pane_rect: Rect,
    name: &str,
    detail: &str,
    lead: HeaderLead,
) -> Rect {
    let name_color = match lead {
        HeaderLead::Bar(color) => color,
        HeaderLead::Icon(_) => theme::TEXT,
    };
    let name_galley = painter.layout_no_wrap(name.into(), FontId::proportional(12.5), name_color);
    let detail_galley = (!detail.is_empty()).then(|| {
        painter.layout_no_wrap(
            detail.into(),
            FontId::monospace(11.5),
            theme::TEXT_SECONDARY,
        )
    });
    let lead_w = match lead {
        HeaderLead::Bar(_) => 9.0,
        HeaderLead::Icon(_) => 17.0,
    };
    let sep_w = if detail_galley.is_some() { 10.0 } else { 0.0 };
    let detail_w = detail_galley.as_ref().map_or(0.0, |g| g.size().x);
    let width = (lead_w + name_galley.size().x + sep_w + detail_w + 14.0).ceil();
    let chip = Rect::from_min_size(pane_rect.min + vec2(8.0, 8.0), vec2(width, 24.0));

    painter.rect(
        chip,
        theme::RADIUS_SM,
        theme::OVERLAY_BG,
        Stroke::new(1.0, theme::OVERLAY_BORDER),
        StrokeKind::Inside,
    );

    let mut x = chip.left() + 7.0;
    match lead {
        HeaderLead::Bar(color) => {
            painter.rect_filled(
                Rect::from_center_size(pos2(x + 1.5, chip.center().y), vec2(3.0, 12.0)),
                1.5,
                color,
            );
            x += lead_w;
        }
        HeaderLead::Icon(icon) => {
            paint_icon(
                painter,
                Rect::from_center_size(pos2(x + 6.0, chip.center().y), vec2(12.0, 12.0)),
                icon,
                theme::TEXT_SECONDARY,
            );
            x += lead_w;
        }
    }

    painter.galley(
        pos2(x, chip.center().y - name_galley.size().y * 0.5),
        name_galley,
        name_color,
    );
    if let Some(detail_galley) = detail_galley {
        let dx = chip.right() - 7.0 - detail_galley.size().x;
        painter.vline(
            dx - 5.0,
            (chip.top() + 6.0)..=(chip.bottom() - 6.0),
            Stroke::new(1.0, theme::BORDER),
        );
        painter.galley(
            pos2(dx, chip.center().y - detail_galley.size().y * 0.5),
            detail_galley,
            theme::TEXT_SECONDARY,
        );
    }
    chip
}

/// Top-right viewport Maximize / Restore button.
pub fn viewport_maximize_button(
    ui: &mut Ui,
    pane_rect: Rect,
    maximized: bool,
    pane_name: &str,
) -> Response {
    let rect = Rect::from_min_size(
        pos2(pane_rect.right() - 32.0, pane_rect.top() + 8.0),
        vec2(24.0, 24.0),
    )
    .round_to_pixels(ui.pixels_per_point());
    let label = if maximized {
        format!("Restore {pane_name} view")
    } else {
        format!("Maximize {pane_name} view")
    };
    let tooltip = if maximized {
        "Restore 4-pane grid (Space)"
    } else {
        "Maximize view (Space)"
    };
    let response = ui
        .scope_builder(UiBuilder::new().max_rect(rect), |ui| {
            let (btn_rect, response) = ui.allocate_exact_size(rect.size(), Sense::click());
            response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &label));
            let (fill, border, fg) = if response.hovered() {
                (theme::HOVERED, theme::BORDER_STRONG, theme::TEXT)
            } else {
                (theme::OVERLAY_BG, theme::OVERLAY_BORDER, theme::MUTED)
            };
            let painter = ui.painter();
            painter.rect(
                btn_rect,
                theme::RADIUS_SM,
                fill,
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            );
            if response.has_focus() {
                painter.rect_stroke(
                    btn_rect,
                    theme::RADIUS_SM,
                    Stroke::new(2.0, theme::FOCUS),
                    StrokeKind::Inside,
                );
            }
            paint_icon(
                painter,
                Rect::from_center_size(btn_rect.center(), vec2(12.0, 12.0)),
                if maximized {
                    Icon::Restore
                } else {
                    Icon::Maximize
                },
                fg,
            );
            response
        })
        .inner;
    response.on_hover_text(tooltip)
}

/// Readable anatomical orientation letter backed by a soft translucent chip.
pub fn orientation_chip(painter: &Painter, at: Pos2, align: Align2, text: &str) {
    if text.is_empty() {
        return;
    }
    let galley =
        painter.layout_no_wrap(text.into(), FontId::monospace(11.5), theme::TEXT_SECONDARY);
    let size = galley.size() + vec2(8.0, 3.0);
    let rect = align.anchor_size(at, size);
    painter.rect_filled(rect, 3.0, theme::OVERLAY_CHIP_BG);
    painter.galley(
        rect.center() - galley.size() * 0.5,
        galley,
        theme::TEXT_SECONDARY,
    );
}

/// Interactive right-edge vertical slice scrubber for 2D planes and multi-frame stacks.
/// Returns the one-based slice when clicked or dragged.
pub fn slice_scrubber(
    ui: &mut Ui,
    lane: Rect,
    current_1based: usize,
    total: usize,
    color: Color32,
    label: &str,
) -> Option<usize> {
    if total < 2 || lane.height() < 32.0 {
        return None;
    }
    let response = ui
        .scope_builder(UiBuilder::new().max_rect(lane), |ui| {
            // Tab skips it, because the arrow keys already change slices in the pane itself.
            let (_, response) = ui.allocate_exact_size(lane.size(), Sense::CLICK | Sense::DRAG);
            response.widget_info(|| {
                egui::WidgetInfo::slider(
                    true,
                    current_1based as f64,
                    format!("{label} slice {current_1based} of {total}"),
                )
            });
            response
        })
        .inner;

    let active = response.hovered() || response.dragged();
    let track_w = if active { 5.0 } else { 3.0 };
    let cx = lane.right() - 5.5;
    let track = Rect::from_min_max(
        pos2(cx - track_w * 0.5, lane.top()),
        pos2(cx + track_w * 0.5, lane.bottom()),
    );
    let painter = ui.painter();
    painter.rect_filled(
        track,
        track_w * 0.5,
        Color32::from_rgba_unmultiplied(255, 255, 255, if active { 46 } else { 28 }),
    );

    let frac = (current_1based.saturating_sub(1) as f32 / (total - 1) as f32).clamp(0.0, 1.0);
    let thumb_h = (track.height() / total as f32).clamp(16.0, 44.0);
    let travel = (track.height() - thumb_h).max(0.0);
    let thumb_top = track.top() + frac * travel;
    let thumb = Rect::from_min_size(pos2(track.left(), thumb_top), vec2(track_w, thumb_h));
    painter.rect_filled(thumb, track_w * 0.5, color);

    if (response.clicked() || response.dragged())
        && let Some(pointer) = response.interact_pointer_pos()
    {
        let t = ((pointer.y - track.top()) / track.height().max(1.0)).clamp(0.0, 1.0);
        Some((t * (total - 1) as f32).round() as usize + 1)
    } else {
        None
    }
}

/// Draws a quiet key-value metadata row inside an inspector card.
pub fn info_row(ui: &mut Ui, key: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(key).size(11.5).color(theme::MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::Label::new(
                    RichText::new(value)
                        .font(FontId::monospace(11.5))
                        .color(theme::TEXT_SECONDARY),
                )
                .truncate(),
            );
        });
    });
}

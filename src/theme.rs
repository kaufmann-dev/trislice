//! Fonts and colours: dark, flat and monochrome, with colour only on the three plane lines.

use std::sync::Arc;

use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Shadow, Stroke};

use crate::geometry::Plane;

pub const BACKGROUND: Color32 = Color32::from_rgb(13, 14, 17);
pub const RAISED: Color32 = Color32::from_rgb(24, 26, 30);
pub const CONTROL: Color32 = Color32::from_rgb(34, 36, 41);
pub const HOVERED: Color32 = Color32::from_rgb(47, 50, 56);
pub const BORDER: Color32 = Color32::from_rgb(44, 47, 53);
pub const TEXT: Color32 = Color32::from_rgb(235, 236, 239);
pub const MUTED: Color32 = Color32::from_rgb(160, 164, 172);
pub const SPACING: f32 = 8.0;

pub fn plane_color(plane: Plane) -> Color32 {
    match plane {
        Plane::Axial => Color32::from_rgb(242, 190, 72),
        Plane::Coronal => Color32::from_rgb(86, 196, 222),
        Plane::Sagittal => Color32::from_rgb(232, 124, 176),
    }
}

pub fn apply(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::empty();
    for (name, family, data) in [
        (
            "Inter",
            FontFamily::Proportional,
            &include_bytes!("../assets/fonts/Inter.ttf")[..],
        ),
        (
            "JetBrains Mono",
            FontFamily::Monospace,
            &include_bytes!("../assets/fonts/JetBrainsMono.ttf")[..],
        ),
    ] {
        fonts
            .font_data
            .insert(name.into(), Arc::new(FontData::from_static(data)));
        fonts.families.insert(family, vec![name.into()]);
    }
    ctx.set_fonts(fonts);
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        style.animation_time = 0.0;
        style.spacing.item_spacing = egui::vec2(SPACING, SPACING);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 28.0;
        style.spacing.slider_width = 140.0;
        style.interaction.selectable_labels = false;

        let radius = CornerRadius::same(6);
        let visuals = &mut style.visuals;
        visuals.panel_fill = BACKGROUND;
        visuals.window_fill = RAISED;
        visuals.window_stroke = Stroke::new(1.0, BORDER);
        visuals.window_shadow = Shadow::NONE;
        visuals.popup_shadow = Shadow::NONE;
        visuals.window_corner_radius = radius;
        visuals.menu_corner_radius = radius;
        visuals.extreme_bg_color = RAISED;
        visuals.weak_text_color = Some(MUTED);
        visuals.selection.bg_fill = TEXT;
        visuals.selection.stroke = Stroke::new(1.0, BACKGROUND);
        visuals.slider_trailing_fill = true;

        let widgets = &mut visuals.widgets;
        for (state, fill, border) in [
            (&mut widgets.noninteractive, BACKGROUND, BORDER),
            (&mut widgets.inactive, CONTROL, Color32::TRANSPARENT),
            (&mut widgets.hovered, HOVERED, Color32::TRANSPARENT),
            (&mut widgets.active, HOVERED, TEXT),
            (&mut widgets.open, HOVERED, Color32::TRANSPARENT),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::new(1.0, border);
            state.fg_stroke = Stroke::new(1.0, TEXT);
            state.corner_radius = radius;
            state.expansion = 0.0;
        }
    });
}

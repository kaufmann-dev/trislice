//! The 2D view for images that do not form a volume: X-rays, localizers, colour images.

use egui::{Color32, ColorImage, TextureHandle, TextureOptions};
use rayon::prelude::*;

use crate::{
    loader::{Image, Pixels},
    volume::Window,
};

pub struct Stack {
    pub images: Vec<Option<Image>>,
    pub index: usize,
    /// The window chosen by the user. Every image starts with its own.
    pub window: Option<Window>,
    /// User toggle that flips grayscale polarity relative to the image default.
    pub inverted: bool,
    pub zoom: f32,
    pub pan: egui::Vec2,
    shown: Option<(usize, Option<Window>, bool, TextureHandle)>,
}

impl Stack {
    pub fn new(count: usize) -> Self {
        Self {
            images: vec![None; count],
            index: 0,
            window: None,
            inverted: false,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            shown: None,
        }
    }

    pub fn image(&self) -> Option<&Image> {
        self.images[self.index].as_ref()
    }

    pub fn loaded(&self) -> usize {
        self.images.iter().flatten().count()
    }

    /// The window that the image itself comes with.
    pub fn start_window(&self) -> Option<Window> {
        match self.image()?.pixels {
            Pixels::Gray { window, .. } => Some(window),
            Pixels::Rgb(_) => None,
        }
    }

    pub fn window(&self) -> Option<Window> {
        self.start_window()
            .map(|start| self.window.unwrap_or(start))
    }

    pub fn value(&self, column: usize, row: usize) -> Option<f64> {
        let image = self.image()?;
        match &image.pixels {
            Pixels::Gray { values, scale, .. } => values
                .get(row * image.columns + column)
                .map(|&value| scale.to_real(value)),
            Pixels::Rgb(_) => None,
        }
    }

    pub fn step(&mut self, steps: i32) {
        self.index = self
            .index
            .saturating_add_signed(steps as isize)
            .min(self.images.len() - 1);
    }

    pub fn reset(&mut self) {
        self.window = None;
        self.inverted = false;
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
    }

    /// The current image, converted again only when the image, window or polarity has changed.
    pub fn texture(&mut self, ctx: &egui::Context) -> Option<&TextureHandle> {
        let image = self.images[self.index].as_ref()?;
        let current = matches!(&self.shown, Some((index, window, inverted, _))
            if *index == self.index && *window == self.window && *inverted == self.inverted);
        if !current {
            let limit = ctx.input(|input| input.max_texture_side);
            let texture = ctx.load_texture(
                "stack",
                convert(image, self.window, self.inverted, limit),
                TextureOptions::LINEAR,
            );
            self.shown = Some((self.index, self.window, self.inverted, texture));
        }
        self.shown.as_ref().map(|(.., texture)| texture)
    }
}

/// Converts to display colours. Images above the texture limit are thinned out.
fn convert(
    image: &Image,
    window: Option<Window>,
    invert_override: bool,
    limit: usize,
) -> ColorImage {
    let every = image.columns.max(image.rows).div_ceil(limit.max(1));
    let (width, height) = (image.columns.div_ceil(every), image.rows.div_ceil(every));
    let source = |index: usize| (index / width) * every * image.columns + (index % width) * every;
    let mut pixels: Vec<Color32> = match &image.pixels {
        Pixels::Gray {
            values,
            scale,
            window: own,
            inverted,
        } => {
            let (gain, bias) = window.unwrap_or(*own).gain_bias();
            let gain_stored = gain * scale.scale;
            let bias = gain * scale.offset + bias;
            let flip = *inverted ^ invert_override;
            (0..width * height)
                .into_par_iter()
                .map(|index| {
                    let gray = f64::from(values[source(index)]) * gain_stored + bias;
                    let gray = (gray.clamp(0.0, 1.0) * 255.0).round() as u8;
                    Color32::from_gray(if flip { 255 - gray } else { gray })
                })
                .collect()
        }
        Pixels::Rgb(rgb) => (0..width * height)
            .into_par_iter()
            .map(|index| {
                let at = source(index) * 3;
                Color32::from_rgb(rgb[at], rgb[at + 1], rgb[at + 2])
            })
            .collect(),
    };
    if let Some(overlay) = &image.overlay {
        for (index, pixel) in pixels.iter_mut().enumerate() {
            if overlay[source(index)] {
                *pixel = Color32::WHITE;
            }
        }
    }
    ColorImage::new([width, height], pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::Scale;

    fn image(inverted: bool) -> Image {
        Image {
            columns: 4,
            rows: 2,
            aspect: 1.0,
            pixels: Pixels::Gray {
                values: vec![0, 10, 20, 30, 40, 50, 60, 100].into(),
                scale: Scale {
                    scale: 1.0,
                    offset: 0.0,
                },
                window: Window {
                    center: 50.5,
                    width: 101.0,
                },
                inverted,
            },
            overlay: None,
        }
    }

    #[test]
    fn overlays_are_drawn_on_top() {
        let mut image = image(false);
        image.overlay = Some([true, false, false, false, false, false, false, false].into());
        let picture = convert(&image, None, false, 100);
        assert_eq!(picture.pixels()[0], Color32::WHITE);
        assert_ne!(picture.pixels()[1], Color32::WHITE);
    }

    #[test]
    fn window_and_inversion_are_applied() {
        let normal = convert(&image(false), None, false, 100);
        assert_eq!(normal.pixels()[0], Color32::BLACK);
        assert_eq!(normal.pixels()[7], Color32::WHITE);
        assert_eq!(
            convert(&image(true), None, false, 100).pixels()[0],
            Color32::WHITE
        );
        assert_eq!(
            convert(&image(false), None, true, 100).pixels()[0],
            Color32::WHITE
        );
        assert_eq!(
            convert(&image(true), None, true, 100).pixels()[0],
            Color32::BLACK
        );
    }

    #[test]
    fn oversized_images_are_thinned_out() {
        let small = convert(&image(false), None, false, 2);
        assert_eq!(small.resolution(), [2, 1]);
        assert_eq!(small.pixels().len(), 2);
    }
}

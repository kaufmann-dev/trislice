//! Colour and opacity of the 3D view.

use crate::volume::Window;

/// Entries in the colour table that the shader reads.
pub const TABLE_SIZE: usize = 2048;

/// A value in real units with its opacity per millimetre and its colour.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Point(f64, f32, [f32; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Bone,
    SoftTissue,
    Vessels,
    Automatic,
    Projection,
}

impl Preset {
    /// Only CT values have a fixed meaning. Other scans get a preset based on their window.
    pub fn choices(is_ct: bool) -> &'static [Self] {
        if is_ct {
            &[
                Self::Bone,
                Self::SoftTissue,
                Self::Vessels,
                Self::Projection,
            ]
        } else {
            &[Self::Automatic, Self::Projection]
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bone => "Bone",
            Self::SoftTissue => "Soft tissue",
            Self::Vessels => "Vessels",
            Self::Automatic => "Default",
            Self::Projection => "MIP",
        }
    }

    fn points(self, window: Window) -> Vec<Point> {
        match self {
            Self::Bone => vec![
                Point(150.0, 0.0, [0.60, 0.33, 0.22]),
                Point(350.0, 0.35, [0.83, 0.66, 0.50]),
                Point(700.0, 0.85, [0.95, 0.90, 0.80]),
                Point(2500.0, 0.95, [1.0, 0.99, 0.96]),
            ],
            Self::SoftTissue => vec![
                Point(-500.0, 0.0, [0.62, 0.36, 0.26]),
                Point(-200.0, 0.45, [0.86, 0.62, 0.49]),
                Point(100.0, 0.75, [0.93, 0.74, 0.62]),
                Point(500.0, 0.95, [0.98, 0.93, 0.86]),
            ],
            Self::Vessels => vec![
                Point(120.0, 0.0, [0.55, 0.08, 0.05]),
                Point(220.0, 0.40, [0.80, 0.18, 0.12]),
                Point(400.0, 0.75, [0.93, 0.55, 0.38]),
                Point(900.0, 0.95, [1.0, 0.95, 0.88]),
            ],
            Self::Automatic | Self::Projection => {
                let at = |part: f64| window.center + window.width * (part - 0.5);
                vec![
                    Point(at(0.25), 0.0, [0.40, 0.36, 0.34]),
                    Point(at(0.55), 0.12, [0.72, 0.64, 0.58]),
                    Point(at(1.0), 0.60, [0.95, 0.92, 0.88]),
                    Point(at(1.6), 0.90, [1.0, 1.0, 1.0]),
                ]
            }
        }
    }

    /// Builds the table, with everything moved by `shift` real units.
    pub fn table(self, window: Window, shift: f64) -> Table {
        let points = self.points(window);
        let (low, high) = (points[0].0, points[points.len() - 1].0);
        let entries = (0..TABLE_SIZE)
            .map(|index| {
                let value = low + (high - low) * index as f64 / (TABLE_SIZE - 1) as f64;
                let after = points
                    .iter()
                    .position(|point| point.0 >= value)
                    .unwrap_or(points.len() - 1)
                    .max(1);
                let (a, b) = (points[after - 1], points[after]);
                let part = ((value - a.0) / (b.0 - a.0)) as f32;
                let mix = |a: f32, b: f32| ((a + (b - a) * part) * 255.0).round() as u8;
                [
                    mix(a.2[0], b.2[0]),
                    mix(a.2[1], b.2[1]),
                    mix(a.2[2], b.2[2]),
                    mix(a.1, b.1),
                ]
            })
            .collect();
        Table {
            low: low + shift,
            high: high + shift,
            entries,
        }
    }

    /// How far the threshold can be moved in both directions.
    pub fn shift_range(self, window: Window) -> f64 {
        match self {
            Self::Automatic | Self::Projection => window.width,
            _ => 1000.0,
        }
    }
}

/// Evenly spaced RGBA entries between two real values.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub low: f64,
    pub high: f64,
    pub entries: Vec<[u8; 4]>,
}

impl Table {
    /// The lowest real value that is not fully transparent.
    pub fn first_visible(&self) -> f64 {
        let index = self
            .entries
            .iter()
            .position(|entry| entry[3] > 0)
            .unwrap_or(self.entries.len());
        // One entry earlier, because the shader interpolates between entries.
        let index = index.saturating_sub(1) as f64;
        self.low + (self.high - self.low) * index / (TABLE_SIZE - 1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: Window = Window {
        center: 500.0,
        width: 1000.0,
    };

    #[test]
    fn tables_start_transparent_and_get_denser() {
        for preset in Preset::choices(true).iter().chain(Preset::choices(false)) {
            let table = preset.table(WINDOW, 0.0);
            assert_eq!(table.entries.len(), TABLE_SIZE);
            assert_eq!(table.entries[0][3], 0);
            assert!(table.entries.is_sorted_by_key(|entry| entry[3]));
        }
    }

    #[test]
    fn shift_moves_the_threshold() {
        let before = Preset::Bone.table(WINDOW, 0.0).first_visible();
        let after = Preset::Bone.table(WINDOW, 200.0).first_visible();
        assert!((150.0..160.0).contains(&before));
        assert!((after - before - 200.0).abs() < 1e-9);
    }
}

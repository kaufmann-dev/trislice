//! Voxel storage: 16-bit values plus the scale back to real units such as HU.

use std::sync::Arc;

use rayon::prelude::*;

use crate::geometry::Grid;

/// Edge length in voxels of the blocks used to skip empty space in 3D.
pub const BRICK: usize = 8;

/// Converts between stored 16-bit values and real units: `real = stored * scale + offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    pub scale: f64,
    pub offset: f64,
}

impl Scale {
    /// Covers a range of real values with all 16 bits.
    pub fn covering(low: f64, high: f64) -> Self {
        let scale = ((high - low) / 65534.0).max(f64::MIN_POSITIVE);
        Self {
            scale: if scale.is_finite() { scale } else { 1.0 },
            offset: (low + high) / 2.0,
        }
    }

    pub fn to_real(self, stored: i16) -> f64 {
        f64::from(stored) * self.scale + self.offset
    }

    pub fn to_stored(self, real: f64) -> i16 {
        ((real - self.offset) / self.scale).round() as i16
    }
}

/// Display window in real units, as in DICOM Window Center and Window Width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub center: f64,
    pub width: f64,
}

impl Window {
    /// The DICOM linear function as `gray = value * gain + bias`, with gray from 0 to 1.
    ///
    /// DICOM counts whole steps, which needs a width of at least 1. Maps of fractions, such as
    /// diffusion anisotropy, have narrower windows, which cover exactly their width.
    pub fn gain_bias(self) -> (f64, f64) {
        if self.width < 1.0 {
            let gain = 1.0 / self.width.max(f64::MIN_POSITIVE);
            return (gain, 0.5 - self.center * gain);
        }
        let gain = 1.0 / (self.width - 1.0).max(1e-6);
        (gain, 0.5 - (self.center - 0.5) * gain)
    }

    /// The smallest width to offer when an image starts with this window.
    pub fn narrowest(self) -> f64 {
        if self.width < 1.0 {
            self.width / 100.0
        } else {
            1.0
        }
    }

    /// Covers the 1st to 99th percentile of the values, ignoring the padding value.
    pub fn automatic(values: &[i16], scale: Scale, padding: Option<i16>) -> Self {
        let mut counts = vec![0u32; 65536];
        let mut total = 0u64;
        for &value in values.iter().filter(|&&value| Some(value) != padding) {
            counts[(i32::from(value) + 32768) as usize] += 1;
            total += 1;
        }
        let percentile = |part: f64| {
            let target = (total as f64 * part) as u64;
            let mut seen = 0;
            let index = counts.iter().position(|&count| {
                seen += u64::from(count);
                seen > target
            });
            scale.to_real((index.unwrap_or(32768) as i32 - 32768) as i16)
        };
        let (low, high) = (percentile(0.01), percentile(0.99));
        Self {
            center: (low + high) / 2.0,
            width: (high - low).max(scale.scale),
        }
    }
}

pub type Slice = Arc<[i16]>;

/// A volume that fills in slice by slice while it loads.
pub struct Volume {
    pub grid: Grid,
    pub scale: Scale,
    pub slices: Vec<Option<Slice>>,
}

impl Volume {
    pub fn new(grid: Grid, scale: Scale) -> Self {
        Self {
            slices: vec![None; grid.dims[2]],
            grid,
            scale,
        }
    }

    pub fn value(&self, voxel: [usize; 3]) -> Option<f64> {
        let slice = self.slices[voxel[2]].as_ref()?;
        Some(
            self.scale
                .to_real(slice[voxel[1] * self.grid.dims[0] + voxel[0]]),
        )
    }

    /// The unbroken run of loaded slices around the middle, as a half-open range.
    pub fn loaded_range(&self) -> [usize; 2] {
        let middle = self.slices.len() / 2;
        if self.slices[middle].is_none() {
            return [middle, middle];
        }
        let before = self.slices[..middle]
            .iter()
            .rev()
            .take_while(|slice| slice.is_some())
            .count();
        let after = self.slices[middle..]
            .iter()
            .take_while(|slice| slice.is_some())
            .count();
        [middle - before, middle + after]
    }
}

/// Lowest and highest value of each block, including the neighbours that interpolation reads.
pub struct Bricks {
    pub dims: [usize; 3],
    pub ranges: Vec<[i16; 2]>,
}

impl Bricks {
    pub fn new(dims: [usize; 3], slices: &[Slice]) -> Self {
        let bricks = dims.map(|size| size.div_ceil(BRICK));
        let mut ranges = vec![[i16::MAX, i16::MIN]; bricks[0] * bricks[1] * bricks[2]];
        ranges
            .par_chunks_mut(bricks[0] * bricks[1])
            .enumerate()
            .for_each(|(brick_z, layer)| {
                let span = |brick: usize, size: usize| {
                    (brick * BRICK).saturating_sub(1)..((brick + 1) * BRICK + 1).min(size)
                };
                for slice in &slices[span(brick_z, dims[2])] {
                    for (index, range) in layer.iter_mut().enumerate() {
                        let columns = span(index % bricks[0], dims[0]);
                        for row in span(index / bricks[0], dims[1]) {
                            let start = row * dims[0];
                            let values = &slice[start + columns.start..start + columns.end];
                            let (low, high) = values
                                .iter()
                                .fold((i16::MAX, i16::MIN), |(low, high), &value| {
                                    (low.min(value), high.max(value))
                                });
                            *range = [range[0].min(low), range[1].max(high)];
                        }
                    }
                }
            });
        Self {
            dims: bricks,
            ranges,
        }
    }

    /// Lowest and highest value of the whole volume.
    pub fn range(&self) -> [i16; 2] {
        self.ranges
            .iter()
            .fold([i16::MAX, i16::MIN], |total, range| {
                [total[0].min(range[0]), total[1].max(range[1])]
            })
    }
}

/// Interpolates depth-sorted slices at uneven positions onto `count` evenly spaced ones.
pub fn resample(slices: &[Slice], depths: &[f64], count: usize) -> Vec<Slice> {
    let (first, last) = (depths[0], depths[depths.len() - 1]);
    (0..count)
        .into_par_iter()
        .map(|index| {
            let depth = first + (last - first) * index as f64 / (count - 1) as f64;
            let after = depths
                .partition_point(|&other| other < depth)
                .clamp(1, depths.len() - 1);
            let (low, high) = (depths[after - 1], depths[after]);
            let part = (((depth - low) / (high - low)).clamp(0.0, 1.0) * 256.0).round() as i32;
            slices[after - 1]
                .iter()
                .zip(slices[after].iter())
                .map(|(&a, &b)| ((i32::from(a) * (256 - part) + i32::from(b) * part) >> 8) as i16)
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: Scale = Scale {
        scale: 1.0,
        offset: 0.0,
    };

    #[test]
    fn scale_covers_its_range() {
        let scale = Scale::covering(-100.0, 5000.0);
        for real in [-100.0, 0.0, 1234.5, 5000.0] {
            assert!((scale.to_real(scale.to_stored(real)) - real).abs() <= scale.scale);
        }
    }

    #[test]
    fn automatic_window_ignores_padding() {
        let mut values = vec![-32768i16; 5000];
        values.extend((0..1000).map(|value| value as i16));
        let window = Window::automatic(&values, IDENTITY, Some(-32768));
        assert!((window.center - 500.0).abs() < 2.0);
        assert!((window.width - 980.0).abs() < 2.0);
        assert!(Window::automatic(&[7; 10], IDENTITY, None).width > 0.0);
    }

    #[test]
    fn window_follows_the_dicom_linear_function() {
        let (gain, bias) = Window {
            center: 40.0,
            width: 400.0,
        }
        .gain_bias();
        assert!((-160.0 * gain + bias).abs() < 1e-9);
        assert!((239.0 * gain + bias - 1.0).abs() < 1e-9);
    }

    #[test]
    fn windows_of_fractions_cover_their_width() {
        let (gain, bias) = Window {
            center: 0.4,
            width: 0.8,
        }
        .gain_bias();
        assert!(bias.abs() < 1e-9);
        assert!((0.8 * gain + bias - 1.0).abs() < 1e-9);
    }

    #[test]
    fn bricks_include_neighbouring_voxels() {
        let dims = [20, 9, 10];
        let mut data = vec![vec![0i16; 20 * 9]; 10];
        data[8][0] = 500;
        let slices: Vec<Slice> = data.into_iter().map(Into::into).collect();
        let bricks = Bricks::new(dims, &slices);
        assert_eq!(bricks.dims, [3, 2, 2]);
        assert_eq!(bricks.ranges[0], [0, 500]);
        assert_eq!(bricks.ranges[1], [0, 0]);
        assert_eq!(bricks.ranges[6], [0, 500]);
        assert_eq!(bricks.range(), [0, 500]);
    }

    #[test]
    fn resampling_interpolates_missing_slices() {
        let slices: Vec<Slice> = [0i16, 10, 30].map(|value| vec![value; 4].into()).into();
        let even = resample(&slices, &[0.0, 1.0, 3.0], 4);
        let values: Vec<i16> = even.iter().map(|slice| slice[0]).collect();
        assert_eq!(values, [0, 10, 20, 30]);
    }
}

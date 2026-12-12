//! Patient-space geometry. Coordinates are DICOM LPS in millimetres: +x left, +y posterior,
//! +z head.

use glam::{DAffine3, DMat3, DVec2, DVec3};

/// Relative gap deviation that still counts as even spacing.
const EVEN_TOLERANCE: f64 = 0.01;
/// Largest gap, as a multiple of the median, that is bridged by interpolation.
const MAX_GAP: f64 = 3.0;

/// Position and orientation of one image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Centre of the first pixel.
    pub position: DVec3,
    /// Direction of increasing column index.
    pub row: DVec3,
    /// Direction of increasing row index.
    pub col: DVec3,
}

impl Pose {
    /// Returns `None` when the orientation vectors are not two perpendicular directions.
    pub fn new(position: [f64; 3], orientation: [f64; 6]) -> Option<Self> {
        let row = DVec3::from_slice(&orientation[..3]).try_normalize()?;
        let col = DVec3::from_slice(&orientation[3..]).try_normalize()?;
        if row.dot(col).abs() > 0.01 || !DVec3::from(position).is_finite() {
            return None;
        }
        Some(Self {
            position: position.into(),
            row,
            col,
        })
    }

    pub fn normal(&self) -> DVec3 {
        self.row.cross(self.col)
    }

    /// Distance along the slice normal, the only reliable slice order.
    pub fn depth(&self) -> f64 {
        self.position.dot(self.normal())
    }

    pub fn same_orientation(&self, other: &Self) -> bool {
        (self.row - other.row).length() < 2e-3 && (self.col - other.col).length() < 2e-3
    }
}

/// How the slices of a volume are spaced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spacing {
    Even,
    /// Uneven, but close enough to resample onto this many evenly spaced slices.
    Uneven {
        slices: usize,
    },
}

/// Checks whether depth-sorted slices form one block. The error is a reason to show the user.
pub fn check_spacing(poses: &[Pose], pixel: f64) -> Result<Spacing, &'static str> {
    let (first, last) = (poses[0], poses[poses.len() - 1]);
    let span = last.depth() - first.depth();
    let gaps: Vec<f64> = poses
        .windows(2)
        .map(|p| p[1].depth() - p[0].depth())
        .collect();
    let mut sorted = gaps.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];

    // A tilted gantry shifts every slice along one straight line. Anything else is not a block.
    let shift = last.position - first.position;
    let aligned = poses.iter().all(|pose| {
        let expected = first.position + shift * ((pose.depth() - first.depth()) / span);
        (pose.position - expected).length() <= pixel.max(0.1)
    });
    if !aligned {
        return Err("Slices are not aligned, so 3D views are unavailable");
    }
    let tolerance = (median * EVEN_TOLERANCE).max(0.01);
    if gaps.iter().all(|gap| (gap - median).abs() <= tolerance) {
        return Ok(Spacing::Even);
    }
    if sorted[sorted.len() - 1] > median * MAX_GAP {
        return Err("Slices have large gaps, so 3D views are unavailable");
    }
    Ok(Spacing::Uneven {
        // Never fewer than there are, so that no detail is lost.
        slices: ((span / median).round() as usize + 1).max(poses.len()),
    })
}

/// A regular voxel grid in patient space. The axes may be sheared (tilted gantry).
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub dims: [usize; 3],
    /// Maps voxel indices (voxel centres at whole numbers) to patient millimetres.
    pub to_patient: DAffine3,
    pub to_voxel: DAffine3,
    pub frame: Frame,
}

impl Grid {
    /// `spacing` is DICOM Pixel Spacing: distance between rows, then between columns.
    pub fn new(
        columns: usize,
        rows: usize,
        slices: usize,
        spacing: [f64; 2],
        first: Pose,
        last: Pose,
    ) -> Self {
        let step = (last.position - first.position) / (slices - 1) as f64;
        let to_patient = DAffine3 {
            matrix3: DMat3::from_cols(first.row * spacing[1], first.col * spacing[0], step),
            translation: first.position,
        };
        let dims = [columns, rows, slices];
        Self {
            dims,
            to_patient,
            to_voxel: to_patient.inverse(),
            frame: Frame::new(dims, to_patient, first),
        }
    }

    /// The voxel containing a patient position.
    pub fn voxel_at(&self, patient: DVec3) -> Option<[usize; 3]> {
        let voxel = self.to_voxel.transform_point3(patient).round();
        let inside = voxel.cmpge(DVec3::ZERO).all()
            && voxel.x < self.dims[0] as f64
            && voxel.y < self.dims[1] as f64
            && voxel.z < self.dims[2] as f64;
        inside.then_some([voxel.x as usize, voxel.y as usize, voxel.z as usize])
    }

    /// Smallest distance between neighbouring voxels.
    pub fn finest_spacing(&self) -> f64 {
        let axes = self.to_patient.matrix3;
        axes.x_axis
            .length()
            .min(axes.y_axis.length())
            .min(axes.z_axis.length())
    }
}

/// The three display axes: perpendicular, parallel to the acquired images and named after the
/// nearest anatomical direction. Frame coordinates are millimetres along (left, posterior, head).
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// Columns are the left, posterior and head axes. Always a rotation, so views never mirror.
    pub axes: DMat3,
    pub min: DVec3,
    pub max: DVec3,
    /// Frame coordinate of one slice centre per axis, and the distance to the next.
    origin: DVec3,
    pub step: DVec3,
}

impl Frame {
    fn new(dims: [usize; 3], to_patient: DAffine3, pose: Pose) -> Self {
        let source = [pose.row, pose.col, pose.normal()];
        let (axes, assignment) = nearest_rotation(source);
        let to_frame = axes.transpose();

        let mut min = DVec3::INFINITY;
        let mut max = DVec3::NEG_INFINITY;
        for corner in 0..8 {
            let pick = |axis: usize| {
                if corner >> axis & 1 == 0 {
                    -0.5
                } else {
                    dims[axis] as f64 - 0.5
                }
            };
            let point = DVec3::new(pick(0), pick(1), pick(2));
            let point = to_frame * to_patient.transform_point3(point);
            min = min.min(point);
            max = max.max(point);
        }

        let matrix = to_patient.matrix3;
        let spacing = [
            matrix.x_axis.length(),
            matrix.y_axis.length(),
            matrix.z_axis.dot(source[2]).abs(),
        ];
        let step = DVec3::from_array(assignment.map(|axis| spacing[axis]));
        Self {
            axes,
            min,
            max,
            origin: to_frame * to_patient.translation,
            step,
        }
    }

    pub fn center(&self) -> DVec3 {
        self.snap((self.min + self.max) / 2.0)
    }

    pub fn to_patient(&self, point: DVec3) -> DVec3 {
        self.axes * point
    }

    /// Moves a point to the nearest slice centres, inside the volume.
    pub fn snap(&self, point: DVec3) -> DVec3 {
        let low = ((self.min - self.origin) / self.step + 0.5 - 1e-6).ceil();
        let high = ((self.max - self.origin) / self.step - 0.5 + 1e-6).floor();
        let index = ((point - self.origin) / self.step).round();
        self.origin + index.max(low).min(high.max(low)) * self.step
    }

    /// One-based slice number and slice count along an axis.
    pub fn slice_number(&self, point: DVec3, axis: usize) -> (usize, usize) {
        let count = ((self.max - self.min)[axis] / self.step[axis]).round();
        let number = ((point - self.min)[axis] / self.step[axis] + 0.5).round();
        (number.clamp(1.0, count.max(1.0)) as usize, count as usize)
    }
}

/// Reorders and flips three perpendicular directions into the rotation closest to the patient
/// axes. Also returns which source direction each result came from.
fn nearest_rotation(source: [DVec3; 3]) -> (DMat3, [usize; 3]) {
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut best = (f64::NEG_INFINITY, DMat3::IDENTITY, ORDERS[0]);
    for order in ORDERS {
        for signs in 0..8 {
            let sign = |axis: usize| if signs >> axis & 1 == 0 { 1.0 } else { -1.0 };
            let matrix = DMat3::from_cols(
                source[order[0]] * sign(0),
                source[order[1]] * sign(1),
                source[order[2]] * sign(2),
            );
            let score = matrix.x_axis.x + matrix.y_axis.y + matrix.z_axis.z;
            if matrix.determinant() > 0.0 && score > best.0 {
                best = (score, matrix, order);
            }
        }
    }
    (best.1, best.2)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plane {
    Axial,
    Coronal,
    Sagittal,
}

impl Plane {
    pub const ALL: [Self; 3] = [Self::Axial, Self::Coronal, Self::Sagittal];

    pub fn name(self) -> &'static str {
        match self {
            Self::Axial => "Axial",
            Self::Coronal => "Coronal",
            Self::Sagittal => "Sagittal",
        }
    }

    /// Frame axis perpendicular to this plane.
    pub fn axis(self) -> usize {
        match self {
            Self::Axial => 2,
            Self::Coronal => 1,
            Self::Sagittal => 0,
        }
    }

    /// Screen right and screen down in frame coordinates, in the radiological convention.
    pub fn screen_axes(self) -> (DVec3, DVec3) {
        match self {
            Self::Axial => (DVec3::X, DVec3::Y),
            Self::Coronal => (DVec3::X, DVec3::NEG_Z),
            Self::Sagittal => (DVec3::Y, DVec3::NEG_Z),
        }
    }

    /// Screen coordinates in millimetres (right, down) of a frame point.
    pub fn project(self, point: DVec3) -> DVec2 {
        let (right, down) = self.screen_axes();
        DVec2::new(point.dot(right), point.dot(down))
    }

    /// Replaces the two in-plane coordinates of `point`.
    pub fn unproject(self, screen: DVec2, point: DVec3) -> DVec3 {
        let (right, down) = self.screen_axes();
        let normal = right.cross(down).abs();
        right * screen.x + down * screen.y + normal * point.dot(normal)
    }
}

/// Anatomical letters for a patient direction, strongest first, e.g. `L` or `LA`.
pub fn direction_label(direction: DVec3) -> String {
    let mut parts = [
        (direction.x, 'L', 'R'),
        (direction.y, 'P', 'A'),
        (direction.z, 'H', 'F'),
    ];
    parts.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    parts
        .iter()
        .filter(|(value, ..)| value.abs() > 0.25)
        .take(2)
        .map(|&(value, positive, negative)| if value > 0.0 { positive } else { negative })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const AXIAL: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    fn stack(depths: &[f64]) -> Vec<Pose> {
        depths
            .iter()
            .map(|&z| Pose::new([0.0, 0.0, z], AXIAL).unwrap())
            .collect()
    }

    #[test]
    fn spacing_is_classified() {
        assert_eq!(
            check_spacing(&stack(&[0.0, 2.0, 4.0, 6.0]), 1.0),
            Ok(Spacing::Even)
        );
        assert_eq!(
            check_spacing(&stack(&[0.0, 2.0, 6.0, 8.0]), 1.0),
            Ok(Spacing::Uneven { slices: 5 })
        );
        assert!(check_spacing(&stack(&[0.0, 2.0, 4.0, 90.0]), 1.0).is_err());
        let mut shifted = stack(&[0.0, 2.0, 4.0, 6.0]);
        shifted[1].position.x += 20.0;
        assert!(check_spacing(&shifted, 1.0).is_err());
    }

    #[test]
    fn rejects_unusable_orientations() {
        assert!(Pose::new([0.0; 3], [0.0; 6]).is_none());
        assert!(Pose::new([0.0; 3], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).is_none());
        assert!(Pose::new([f64::NAN, 0.0, 0.0], AXIAL).is_none());
    }

    #[test]
    fn axial_grid_maps_to_patient_space() {
        let poses = stack(&[10.0, 13.0, 16.0]);
        let grid = Grid::new(4, 5, 3, [0.5, 0.7], poses[0], poses[2]);
        let patient = grid.to_patient.transform_point3(DVec3::new(2.0, 3.0, 1.0));
        assert!((patient - DVec3::new(1.4, 1.5, 13.0)).length() < 1e-9);
        assert_eq!(grid.voxel_at(patient), Some([2, 3, 1]));
        assert_eq!(grid.voxel_at(DVec3::new(-5.0, 0.0, 10.0)), None);
        assert_eq!(grid.frame.axes, DMat3::IDENTITY);
        assert!((grid.frame.step - DVec3::new(0.7, 0.5, 3.0)).length() < 1e-9);
    }

    #[test]
    fn sagittal_acquisition_keeps_patient_axes() {
        let orientation = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
        let first = Pose::new([-30.0, -100.0, 80.0], orientation).unwrap();
        let mut last = first;
        last.position += first.normal() * 8.0;
        let grid = Grid::new(64, 64, 5, [1.0, 1.0], first, last);
        assert!((grid.frame.axes - DMat3::IDENTITY).abs_diff_eq(DMat3::ZERO, 1e-9));
        assert!((grid.frame.step - DVec3::new(2.0, 1.0, 1.0)).length() < 1e-9);
    }

    #[test]
    fn frame_is_never_mirrored() {
        for seed in 0..200 {
            let turn = glam::DQuat::from_euler(
                glam::EulerRot::XYZ,
                seed as f64 * 0.37,
                seed as f64 * 0.71,
                seed as f64 * 1.13,
            );
            let (axes, _) = nearest_rotation([turn * DVec3::X, turn * DVec3::Y, turn * DVec3::Z]);
            assert!((axes.determinant() - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn tilted_gantry_is_sheared_not_rotated() {
        let tilt = 20f64.to_radians();
        let orientation = [1.0, 0.0, 0.0, 0.0, tilt.cos(), tilt.sin()];
        let first = Pose::new([0.0; 3], orientation).unwrap();
        let mut last = first;
        last.position.z += 30.0;
        let grid = Grid::new(8, 8, 11, [1.0, 1.0], first, last);
        let patient = grid.to_patient.transform_point3(DVec3::new(0.0, 0.0, 10.0));
        assert!((patient - DVec3::new(0.0, 0.0, 30.0)).length() < 1e-9);
        assert!((grid.frame.step.z - 3.0 * tilt.cos()).abs() < 1e-9);
    }

    #[test]
    fn snapping_stays_on_slice_centres() {
        let poses = stack(&[0.0, 2.0, 4.0, 6.0]);
        let frame = Grid::new(4, 4, 4, [1.0, 1.0], poses[0], poses[3]).frame;
        let snapped = frame.snap(DVec3::new(-50.0, 1.4, 99.0));
        assert!((snapped - DVec3::new(0.0, 1.0, 6.0)).length() < 1e-9);
        assert_eq!(frame.slice_number(snapped, 2), (4, 4));
        assert_eq!(frame.slice_number(snapped, 0), (1, 4));
    }

    #[test]
    fn planes_round_trip_and_follow_radiological_convention() {
        let point = DVec3::new(3.0, -4.0, 5.0);
        for plane in Plane::ALL {
            let moved = plane.unproject(plane.project(point), point);
            assert!((moved - point).length() < 1e-9);
        }
        let labels = |plane: Plane| {
            let (right, down) = plane.screen_axes();
            (direction_label(right), direction_label(down))
        };
        assert_eq!(labels(Plane::Axial), ("L".into(), "P".into()));
        assert_eq!(labels(Plane::Coronal), ("L".into(), "F".into()));
        assert_eq!(labels(Plane::Sagittal), ("P".into(), "F".into()));
        assert_eq!(direction_label(DVec3::new(0.8, -0.6, 0.0)), "LA");
    }
}

//! Draws a small phantom on whatever GPU is available, including software rendering in CI.

use glam::{DQuat, DVec2, DVec3};
use trislice::{
    geometry::{Grid, Plane, Pose},
    render::{GpuVolume, PlaneView, Renderer, SolidView, VIEW_FORMAT, wanted_features},
    transfer::Preset,
    volume::{Bricks, Scale, Slice, Window},
};

const WINDOW: Window = Window {
    center: 500.0,
    width: 1001.0,
};
const SIZE: u32 = 160;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
}

impl Gpu {
    /// `exact` picks the 16-bit integer voxel format over the half-float fallback.
    fn new(exact: bool) -> Self {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("a GPU or software renderer is needed");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: if exact {
                wanted_features(&adapter)
            } else {
                wgpu::Features::empty()
            },
            ..Default::default()
        }))
        .unwrap();
        Self {
            renderer: Renderer::new(&device, &queue),
            device,
            queue,
        }
    }

    fn read(&self, texture: &wgpu::Texture) -> Picture {
        let (width, height) = (texture.width(), texture.height());
        let row = (width * 4).next_multiple_of(256);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = slice.get_mapped_range().unwrap();
        let pixels = data
            .chunks(row as usize)
            .flat_map(|line| line[..width as usize * 4].as_chunks().0.to_vec())
            .collect();
        Picture { width, pixels }
    }

    fn plane(&self, volume: &GpuVolume, view: &PlaneView) -> Picture {
        let target = self.renderer.create_target(SIZE, SIZE);
        self.renderer.draw_plane(volume, view, &target);
        self.read(&target)
    }

    fn solid(&self, volume: &GpuVolume, view: &SolidView) -> Picture {
        let target = self.renderer.create_target(SIZE, SIZE);
        assert!(self.renderer.draw_solid(volume, view, &target));
        self.read(&target)
    }
}

struct Picture {
    width: u32,
    pixels: Vec<[u8; 4]>,
}

impl Picture {
    fn at(&self, x: f64, y: f64) -> u8 {
        self.pixels[y as usize * self.width as usize + x as usize][0]
    }

    /// Middle of everything brighter than `level`.
    fn bright_center(&self, level: u8) -> DVec2 {
        let mut sum = DVec2::ZERO;
        let mut count = 0.0;
        for (index, pixel) in self.pixels.iter().enumerate() {
            if pixel[0] > level {
                let index = index as u32;
                sum += DVec2::new((index % self.width).into(), (index / self.width).into()) + 0.5;
                count += 1.0;
            }
        }
        assert!(count > 0.0, "nothing is brighter than {level}");
        sum / count
    }

    fn mean(&self) -> f64 {
        let sum: f64 = self.pixels.iter().map(|pixel| f64::from(pixel[0])).sum();
        sum / self.pixels.len() as f64
    }
}

/// A block of 100 with one bright ball of 1000 at `marker` in patient coordinates.
fn phantom(gpu: &Gpu, grid: &Grid, marker: DVec3) -> GpuVolume {
    let scale = Scale {
        scale: 1.0,
        offset: -24.0,
    };
    let [width, height, depth] = grid.dims;
    let slices: Vec<Slice> = (0..depth)
        .map(|z| {
            (0..height * width)
                .map(|i| {
                    let voxel = DVec3::new((i % width) as f64, (i / width) as f64, z as f64);
                    let patient = grid.to_patient.transform_point3(voxel);
                    let value = if patient.distance(marker) < 6.0 {
                        1000.0
                    } else {
                        100.0
                    };
                    scale.to_stored(value)
                })
                .collect()
        })
        .collect();
    let mut volume = gpu.renderer.create_volume(grid, scale).unwrap();
    for (index, slice) in slices.iter().enumerate() {
        gpu.renderer.upload_slice(&volume, index, slice);
    }
    gpu.renderer
        .finish_volume(&mut volume, Bricks::new(grid.dims, &slices));
    volume
}

fn grid(orientation: [f64; 6], step: DVec3) -> Grid {
    let first = Pose::new([-30.0, -40.0, 100.0], orientation).unwrap();
    let slices = 40;
    let mut last = first;
    last.position += step * (slices - 1) as f64;
    Grid::new(50, 60, slices, [1.5, 1.2], first, last)
}

fn grids() -> [(&'static str, Grid); 3] {
    let tilt = 15f64.to_radians();
    [
        (
            "axial",
            grid([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], DVec3::Z * 2.0),
        ),
        (
            "sagittal",
            grid([0.0, 1.0, 0.0, 0.0, 0.0, -1.0], DVec3::NEG_X * 2.0),
        ),
        (
            "tilted gantry",
            grid([1.0, 0.0, 0.0, 0.0, tilt.cos(), tilt.sin()], DVec3::Z * 2.0),
        ),
    ]
}

/// A marker that is off-centre in every direction, so that any flip moves it.
fn marker(grid: &Grid) -> DVec3 {
    let [x, y, z] = grid.dims.map(|size| size as f64);
    grid.to_patient
        .transform_point3(DVec3::new(x * 0.65, y * 0.35, z * 0.7))
}

#[test]
fn planes_show_the_marker_where_it_is() {
    for exact in [true, false] {
        let gpu = Gpu::new(exact);
        for (name, grid) in grids() {
            let marker = marker(&grid);
            let volume = phantom(&gpu, &grid, marker);
            let frame = &grid.frame;
            let in_frame = frame.axes.transpose() * marker;
            let middle = (frame.min + frame.max) / 2.0;
            for plane in Plane::ALL {
                let view = PlaneView {
                    plane,
                    cut: in_frame,
                    center: plane.project(middle),
                    mm_per_pixel: 1.0,
                    window: WINDOW,
                    inverted: false,
                    loaded: [0, grid.dims[2]],
                };
                let picture = gpu.plane(&volume, &view);
                let expected = plane.project(in_frame - middle) + f64::from(SIZE) / 2.0;
                let found = picture.bright_center(180);
                assert!(
                    found.distance(expected) < 1.0,
                    "{name} {plane:?}: expected {expected}, found {found}"
                );
                // 1000 is the top of the window, 100 is a tenth, outside is black.
                assert!(picture.at(expected.x, expected.y) >= 253);
                let background = plane.project(DVec3::ZERO) + f64::from(SIZE) / 2.0;
                let value = picture.at(background.x, background.y);
                assert!((24..=27).contains(&value), "{name} {plane:?}: {value}");
                assert_eq!(picture.at(0.0, 0.0), 0);
            }
        }
    }
}

#[test]
fn slices_that_are_not_loaded_stay_black() {
    let gpu = Gpu::new(true);
    let (_, grid) = grids().into_iter().next().unwrap();
    let volume = phantom(&gpu, &grid, marker(&grid));
    let frame = &grid.frame;
    let middle = (frame.min + frame.max) / 2.0;
    let picture = gpu.plane(
        &volume,
        &PlaneView {
            plane: Plane::Coronal,
            cut: middle,
            center: Plane::Coronal.project(middle),
            mm_per_pixel: 1.0,
            window: WINDOW,
            inverted: false,
            loaded: [20, 40],
        },
    );
    let center = f64::from(SIZE) / 2.0;
    assert!(
        picture.at(center, center - 10.0) > 0,
        "the upper half is loaded"
    );
    assert_eq!(picture.at(center, center + 10.0), 0);
}

#[test]
fn the_3d_view_is_not_mirrored() {
    let gpu = Gpu::new(true);
    for (name, grid) in grids() {
        let marker = marker(&grid);
        let mut volume = phantom(&gpu, &grid, marker);
        let table = Preset::Bone.table(WINDOW, 0.0);
        gpu.renderer.set_table(&mut volume, &table);
        let frame = &grid.frame;
        let offset = frame.axes.transpose() * marker - (frame.min + frame.max) / 2.0;
        let orientations = [
            ("front", DQuat::IDENTITY),
            ("angled", SolidView::from_yaw_pitch(1.1, 0.4)),
            ("tilted", SolidView::from_yaw_pitch(-2.5, -0.9)),
            (
                "free rolled",
                SolidView::roll(SolidView::orbit_free(DQuat::IDENTITY, 0.6, 2.2), 0.9),
            ),
        ];
        for (pose, orientation) in orientations {
            for projection in [None, Some(WINDOW)] {
                let view = SolidView {
                    orientation,
                    pan: DVec2::ZERO,
                    mm_per_pixel: 1.0,
                    coarseness: 1.0,
                    projection,
                    inverted: false,
                };
                let [right, up, _] = view.directions();
                let expected =
                    DVec2::new(offset.dot(right), -offset.dot(up)) + f64::from(SIZE) / 2.0;
                let found = gpu.solid(&volume, &view).bright_center(60);
                assert!(
                    found.distance(expected) < 1.5,
                    "{name} {pose}: expected {expected}, found {found}"
                );
            }
        }
    }
    // From the front, the patient's left is on the right.
    let front = SolidView {
        orientation: DQuat::IDENTITY,
        pan: DVec2::ZERO,
        mm_per_pixel: 1.0,
        coarseness: 1.0,
        projection: None,
        inverted: false,
    };
    assert_eq!(front.directions(), [DVec3::X, DVec3::Z, DVec3::Y]);
}

#[test]
fn faster_sampling_keeps_the_brightness() {
    let gpu = Gpu::new(true);
    let (_, grid) = grids().into_iter().next().unwrap();
    let mut volume = phantom(&gpu, &grid, marker(&grid));
    gpu.renderer
        .set_table(&mut volume, &Preset::Automatic.table(WINDOW, -250.0));
    let mean = |coarseness| {
        gpu.solid(
            &volume,
            &SolidView {
                orientation: SolidView::from_yaw_pitch(0.5, 0.3),
                pan: DVec2::ZERO,
                mm_per_pixel: 1.0,
                coarseness,
                projection: None,
                inverted: false,
            },
        )
        .mean()
    };
    let (fine, coarse) = (mean(1.0), mean(2.0));
    assert!(fine > 5.0);
    assert!((fine - coarse).abs() / fine < 0.05, "{fine} and {coarse}");
}

#[test]
fn oversized_volumes_are_refused() {
    let gpu = Gpu::new(true);
    let limit = gpu.device.limits().max_texture_dimension_3d as usize;
    let first = Pose::new([0.0; 3], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let mut last = first;
    last.position.z = 9.0;
    let grid = Grid::new(limit + 1, 4, 10, [1.0, 1.0], first, last);
    let scale = Scale {
        scale: 1.0,
        offset: 0.0,
    };
    assert!(gpu.renderer.create_volume(&grid, scale).is_err());
    assert_eq!(VIEW_FORMAT, wgpu::TextureFormat::Rgba8Unorm);
}

/// Draws the same views with and without information about empty space.
#[test]
fn skipping_empty_space_changes_nothing() {
    let gpu = Gpu::new(true);
    for (name, grid) in grids() {
        let scale = Scale {
            scale: 1.0,
            offset: 0.0,
        };
        let [width, height, depth] = grid.dims;
        // Thin shells and speckles are the hardest case for skipping.
        let slices: Vec<Slice> = (0..depth)
            .map(|z| {
                (0..height * width)
                    .map(|i| {
                        let (x, y) = (i % width, i / width);
                        let radius = ((x as f64 - 25.0) / 22.0)
                            .hypot((y as f64 - 30.0) / 27.0)
                            .hypot((z as f64 - 20.0) / 18.0);
                        let speckle = (x * 7 + y * 13 + z * 29) % 331 == 0;
                        if (0.9..0.97).contains(&radius) || speckle {
                            900 + (x * y * z % 100) as i16
                        } else {
                            0
                        }
                    })
                    .collect()
            })
            .collect();
        let draw = |bricks: Bricks| -> Vec<Vec<[u8; 4]>> {
            let mut volume = gpu.renderer.create_volume(&grid, scale).unwrap();
            for (index, slice) in slices.iter().enumerate() {
                gpu.renderer.upload_slice(&volume, index, slice);
            }
            gpu.renderer.finish_volume(&mut volume, bricks);
            gpu.renderer
                .set_table(&mut volume, &Preset::Bone.table(WINDOW, 0.0));
            [(0.0, 0.0), (0.7, 0.5), (-1.9, -1.2)]
                .into_iter()
                .flat_map(|(yaw, pitch)| {
                    [None, Some(WINDOW)].map(|projection| SolidView {
                        orientation: SolidView::from_yaw_pitch(yaw, pitch),
                        pan: DVec2::ZERO,
                        mm_per_pixel: 0.7,
                        coarseness: 0.5,
                        projection,
                        inverted: false,
                    })
                })
                .map(|view| gpu.solid(&volume, &view).pixels)
                .collect()
        };
        let real = Bricks::new(grid.dims, &slices);
        let full = Bricks {
            dims: real.dims,
            ranges: vec![real.range(); real.ranges.len()],
        };
        for (view, (skipped, complete)) in draw(real).iter().zip(draw(full)).enumerate() {
            let worst = skipped
                .iter()
                .zip(&complete)
                .map(|(a, b)| a[0].abs_diff(b[0]))
                .max()
                .unwrap();
            let wrong = skipped
                .iter()
                .zip(&complete)
                .filter(|(a, b)| a[0].abs_diff(b[0]) > 2)
                .count();
            assert!(
                wrong == 0,
                "{name}, view {view}: {wrong} pixels differ, by up to {worst}"
            );
        }
    }
}

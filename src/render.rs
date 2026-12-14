//! Draws planes and the 3D view into textures. Knows nothing about the user interface.

use std::f64::consts::FRAC_PI_2;

use bytemuck::{Pod, Zeroable};
use glam::{DAffine3, DMat3, DQuat, DVec2, DVec3};

use crate::{
    geometry::{Grid, Plane},
    transfer::{TABLE_SIZE, Table},
    volume::{BRICK, Bricks, Scale, Window},
};

/// Format of every drawn view. Values are already display values, as egui expects.
pub const VIEW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Stored values are read by the GPU as fractions of this.
const TEXEL_RANGE: f64 = 32767.0;

/// The optional GPU features worth asking for.
pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
}

/// Everything that decides how a plane looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneView {
    pub plane: Plane,
    /// Frame coordinates that this plane passes through.
    pub cut: DVec3,
    /// Plane coordinates in millimetres at the middle of the view.
    pub center: DVec2,
    pub mm_per_pixel: f64,
    pub window: Window,
    pub inverted: bool,
    pub loaded: [usize; 2],
}

/// How dragging rotates the 3D volume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RotationMode {
    /// Orbits around the head axis with pitch clamped so the patient stays upright.
    #[default]
    Upright,
    /// Rotates freely around the current screen axes (3-DOF trackball).
    Free,
}

/// Everything that decides how the 3D view looks, apart from the colour table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidView {
    /// Rotation from the Anterior camera basis (right +X, up +Z, forward +Y) into frame space.
    pub orientation: DQuat,
    /// Offset of the view in millimetres on screen.
    pub pan: DVec2,
    pub mm_per_pixel: f64,
    /// Distance between samples as a multiple of the voxel size.
    pub coarseness: f64,
    /// Maximum intensity projection with this window, instead of shading.
    pub projection: Option<Window>,
    pub inverted: bool,
}

impl SolidView {
    /// Normalises a quaternion and picks a deterministic hemisphere so identical rotations match.
    pub fn canonical(orientation: DQuat) -> DQuat {
        let q = orientation.normalize();
        let flip = q.w < 0.0
            || (q.w == 0.0
                && (q.x < 0.0 || (q.x == 0.0 && (q.y < 0.0 || (q.y == 0.0 && q.z < 0.0)))));
        if flip { -q } else { q }
    }

    /// Upright orientation starting in front of the patient and turning around the head axis.
    pub fn from_yaw_pitch(yaw: f64, pitch: f64) -> DQuat {
        Self::canonical(DQuat::from_rotation_z(-yaw) * DQuat::from_rotation_x(-pitch))
    }

    /// Angular distance in radians between two orientations, independent of quaternion sign.
    pub fn angle_between(a: DQuat, b: DQuat) -> f64 {
        2.0 * a.dot(b).abs().min(1.0).acos()
    }

    /// Rotates around the head axis with pitch clamped to `[-π/2, π/2]`.
    pub fn orbit_upright(orientation: DQuat, delta_yaw: f64, delta_pitch: f64) -> DQuat {
        let right = orientation * DVec3::X;
        let up = orientation * DVec3::Z;
        let forward = orientation * DVec3::Y;
        let yaw = (-right.y).atan2(right.x);
        let pitch = (-forward.z).atan2(up.z.max(0.0));
        Self::from_yaw_pitch(
            yaw + delta_yaw,
            (pitch + delta_pitch).clamp(-FRAC_PI_2, FRAC_PI_2),
        )
    }

    /// Rotates freely around the current screen axes without polar clamping.
    pub fn orbit_free(orientation: DQuat, delta_x: f64, delta_y: f64) -> DQuat {
        let axis_angle = DVec3::new(-delta_y, 0.0, -delta_x);
        let angle = axis_angle.length();
        if angle == 0.0 {
            return orientation;
        }
        Self::canonical(orientation * DQuat::from_axis_angle(axis_angle / angle, angle))
    }

    /// Rolls in-plane around the viewing direction; positive `angle` rolls clockwise on screen.
    pub fn roll(orientation: DQuat, angle: f64) -> DQuat {
        if angle == 0.0 {
            return orientation;
        }
        Self::canonical(orientation * DQuat::from_rotation_y(-angle))
    }

    /// Projects an arbitrary orientation to the nearest upright orientation with the same view ray.
    pub fn level(orientation: DQuat) -> DQuat {
        let right = orientation * DVec3::X;
        let forward = orientation * DVec3::Y;
        let horiz = forward.x.hypot(forward.y);
        let pitch = (-forward.z).atan2(horiz);
        let yaw = if horiz > 1e-6 {
            forward.x.atan2(forward.y)
        } else {
            (-right.y).atan2(right.x)
        };
        Self::from_yaw_pitch(yaw, pitch)
    }

    /// Screen right, screen up and viewing direction in frame coordinates.
    pub fn directions(&self) -> [DVec3; 3] {
        [
            self.orientation * DVec3::X,
            self.orientation * DVec3::Z,
            self.orientation * DVec3::Y,
        ]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlaneUniform {
    origin: [f32; 4],
    right: [f32; 4],
    down: [f32; 4],
    loaded: [f32; 2],
    gain: f32,
    bias: f32,
    inverted: f32,
    padding: [f32; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SolidUniform {
    origin: [f32; 4],
    right: [f32; 4],
    down: [f32; 4],
    direction: [f32; 4],
    to_frame: [[f32; 4]; 3],
    light: [f32; 4],
    dims: [f32; 4],
    bricks: [f32; 4],
    length: f32,
    step: f32,
    table_gain: f32,
    table_bias: f32,
    window_gain: f32,
    window_bias: f32,
    brick_low: f32,
    brick_high: f32,
    projection: f32,
    inverted: f32,
    padding: [f32; 2],
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    voxel_format: wgpu::TextureFormat,
    sampler: wgpu::Sampler,
    table: wgpu::Texture,
    plane_pipeline: wgpu::RenderPipeline,
    plane_uniform: wgpu::Buffer,
    solid_pipeline: wgpu::RenderPipeline,
    solid_uniform: wgpu::Buffer,
}

/// A volume in GPU memory.
pub struct GpuVolume {
    texture: wgpu::Texture,
    plane_group: wgpu::BindGroup,
    grid: Grid,
    scale: Scale,
    /// Frame millimetres to texture coordinates.
    to_texture: DAffine3,
    solid: Option<Solid>,
}

/// What the 3D view needs in addition. Available once all slices are loaded.
struct Solid {
    group: wgpu::BindGroup,
    info: wgpu::Texture,
    bricks: Bricks,
    range: [i16; 2],
    table: Option<Table>,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let voxel_format = if device
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            wgpu::TextureFormat::R16Snorm
        } else {
            wgpu::TextureFormat::R16Float
        };
        let pipeline = |label, source: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    targets: &[Some(VIEW_FORMAT.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let uniform = |size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            voxel_format,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            table: device.create_texture(&wgpu::TextureDescriptor {
                label: Some("colour table"),
                size: wgpu::Extent3d {
                    width: TABLE_SIZE as u32,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            }),
            plane_pipeline: pipeline("plane", include_str!("shaders/mpr.wgsl")),
            plane_uniform: uniform(size_of::<PlaneUniform>()),
            solid_pipeline: pipeline("volume", include_str!("shaders/volume.wgsl")),
            solid_uniform: uniform(size_of::<SolidUniform>()),
            device: device.clone(),
            queue: queue.clone(),
        }
    }

    /// Creates a texture that views are drawn into.
    pub fn create_target(&self, width: u32, height: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("view"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VIEW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Reserves GPU memory. The error is a message for the user.
    pub fn create_volume(&self, grid: &Grid, scale: Scale) -> Result<GpuVolume, String> {
        let limit = self.device.limits().max_texture_dimension_3d as usize;
        if grid.dims.iter().any(|&size| size > limit) {
            return Err(format!(
                "This volume is too large for the graphics card ({} × {} × {}, limit {limit})",
                grid.dims[0], grid.dims[1], grid.dims[2]
            ));
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let texture = self.texture_3d("volume", grid.dims, self.voxel_format);
        if pollster::block_on(scope.pop()).is_some() {
            return Err("Not enough graphics memory for this volume".into());
        }
        let plane_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("plane"),
            layout: &self.plane_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.plane_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &texture.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let dims = DVec3::from_array(grid.dims.map(|size| size as f64));
        let to_texture = DAffine3::from_scale(1.0 / dims)
            * DAffine3::from_translation(DVec3::splat(0.5))
            * grid.to_voxel
            * DAffine3::from_mat3(grid.frame.axes);
        Ok(GpuVolume {
            texture,
            plane_group,
            grid: grid.clone(),
            scale,
            to_texture,
            solid: None,
        })
    }

    pub fn upload_slice(&self, volume: &GpuVolume, index: usize, values: &[i16]) {
        let [width, height, _] = volume.grid.dims;
        let converted: Vec<u16>;
        let bytes: &[u8] = if self.voxel_format == wgpu::TextureFormat::R16Snorm {
            bytemuck::cast_slice(values)
        } else {
            converted = values
                .iter()
                .map(|&value| half::f16::from_f32(f32::from(value) / TEXEL_RANGE as f32).to_bits())
                .collect();
            bytemuck::cast_slice(&converted)
        };
        self.write_3d(
            &volume.texture,
            [0, 0, index as u32],
            [width, height, 1],
            2,
            &bytes[..width * height * 2],
        );
    }

    /// Makes the 3D view available. All slices must have been uploaded.
    pub fn finish_volume(&self, volume: &mut GpuVolume, bricks: Bricks) {
        let info = self.texture_3d("bricks", bricks.dims, wgpu::TextureFormat::Rg8Unorm);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume"),
            layout: &self.solid_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.solid_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &volume.texture.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &info.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        &self.table.create_view(&Default::default()),
                    ),
                },
            ],
        });
        volume.solid = Some(Solid {
            group,
            info,
            range: bricks.range(),
            bricks,
            table: None,
        });
    }

    /// Sets the colours of the 3D view and marks which bricks they make visible.
    pub fn set_table(&self, volume: &mut GpuVolume, table: &Table) {
        let scale = volume.scale;
        let Some(solid) = &mut volume.solid else {
            return;
        };
        if solid.table.as_ref() == Some(table) {
            return;
        }
        self.queue.write_texture(
            self.table.as_image_copy(),
            bytemuck::cast_slice(&table.entries),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TABLE_SIZE as u32 * 4),
                rows_per_image: None,
            },
            self.table.size(),
        );
        let visible = table.first_visible();
        let [low, high] = solid.range.map(f64::from);
        let info: Vec<[u8; 2]> = solid
            .bricks
            .ranges
            .iter()
            .map(|range| {
                let real = range.map(|stored| scale.to_real(stored));
                let highest = (f64::from(range[1]) - low) / (high - low).max(1.0);
                [
                    if real[0].max(real[1]) >= visible {
                        255
                    } else {
                        0
                    },
                    (highest * 255.0).ceil() as u8,
                ]
            })
            .collect();
        self.write_3d(
            &solid.info,
            [0; 3],
            solid.bricks.dims,
            2,
            bytemuck::cast_slice(&info),
        );
        solid.table = Some(table.clone());
    }

    pub fn draw_plane(&self, volume: &GpuVolume, view: &PlaneView, target: &wgpu::Texture) {
        let size = DVec2::new(target.width().into(), target.height().into());
        let (right, down) = view.plane.screen_axes();
        let corner = view.center - (size - 1.0) / 2.0 * view.mm_per_pixel;
        let origin = view.plane.unproject(corner, view.cut);
        let (gain, bias) = window_factors(view.window, volume.scale);
        let depth = volume.grid.dims[2] as f32;
        let to_texture = volume.to_texture;
        let uniform = PlaneUniform {
            origin: vector(to_texture.transform_point3(origin)),
            right: vector(to_texture.transform_vector3(right * view.mm_per_pixel)),
            down: vector(to_texture.transform_vector3(down * view.mm_per_pixel)),
            loaded: view.loaded.map(|slice| slice as f32 / depth),
            gain,
            bias,
            inverted: f32::from(u8::from(view.inverted)),
            padding: [0.0; 7],
        };
        self.draw(
            &self.plane_pipeline,
            &self.plane_uniform,
            bytemuck::bytes_of(&uniform),
            &volume.plane_group,
            target,
        );
    }

    /// Returns `false` while the volume is still loading.
    pub fn draw_solid(&self, volume: &GpuVolume, view: &SolidView, target: &wgpu::Texture) -> bool {
        let Some(solid) = &volume.solid else {
            return false;
        };
        let Some(table) = &solid.table else {
            return false;
        };
        let frame = &volume.grid.frame;
        let scale = volume.scale;
        let size = DVec2::new(target.width().into(), target.height().into());
        let [right, up, forward] = view.directions();
        let radius = (frame.max - frame.min).length() / 2.0;
        let corner = (size - 1.0) / 2.0 * view.mm_per_pixel + view.pan;
        let origin =
            (frame.min + frame.max) / 2.0 - right * corner.x + up * corner.y - forward * radius;

        let to_texture = volume.to_texture;
        let to_frame: DMat3 = to_texture.matrix3.transpose();
        // Slightly above and beside the viewer, so that surfaces facing the viewer have relief.
        let light = (-forward + up * 0.35 - right * 0.25).normalize();
        let table_span = (table.high - table.low) / (TABLE_SIZE - 1) as f64 * TABLE_SIZE as f64;
        let table_low = table.low - table_span * 0.5 / TABLE_SIZE as f64;
        let (window_gain, window_bias) = view
            .projection
            .map_or((1.0, 0.0), |window| window_factors(window, scale));
        let [low, high] = solid
            .range
            .map(|stored| (f64::from(stored) / TEXEL_RANGE) as f32);
        let uniform = SolidUniform {
            origin: vector(to_texture.transform_point3(origin)),
            right: vector(to_texture.transform_vector3(right * view.mm_per_pixel)),
            down: vector(to_texture.transform_vector3(-up * view.mm_per_pixel)),
            direction: vector(to_texture.transform_vector3(forward)),
            to_frame: [to_frame.x_axis, to_frame.y_axis, to_frame.z_axis].map(vector),
            light: vector(light),
            dims: vector(DVec3::from_array(volume.grid.dims.map(|size| size as f64))),
            bricks: [BRICK as f32; 4],
            length: (radius * 2.0) as f32,
            step: (volume.grid.finest_spacing() * view.coarseness) as f32,
            table_gain: (TEXEL_RANGE * scale.scale / table_span) as f32,
            table_bias: ((scale.offset - table_low) / table_span) as f32,
            window_gain,
            window_bias,
            brick_low: low,
            brick_high: high,
            projection: f32::from(u8::from(view.projection.is_some())),
            inverted: f32::from(u8::from(view.inverted)),
            padding: [0.0; 2],
        };
        self.draw(
            &self.solid_pipeline,
            &self.solid_uniform,
            bytemuck::bytes_of(&uniform),
            &solid.group,
            target,
        );
        true
    }

    fn draw(
        &self,
        pipeline: &wgpu::RenderPipeline,
        buffer: &wgpu::Buffer,
        uniform: &[u8],
        group: &wgpu::BindGroup,
        target: &wgpu::Texture,
    ) {
        self.queue.write_buffer(buffer, 0, uniform);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        self.queue.submit([encoder.finish()]);
    }

    fn texture_3d(
        &self,
        label: &str,
        dims: [usize; 3],
        format: wgpu::TextureFormat,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent(dims),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn write_3d(
        &self,
        texture: &wgpu::Texture,
        [x, y, z]: [u32; 3],
        dims: [usize; 3],
        texel_bytes: usize,
        bytes: &[u8],
    ) {
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d { x, y, z },
                ..texture.as_image_copy()
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((dims[0] * texel_bytes) as u32),
                rows_per_image: Some(dims[1] as u32),
            },
            extent(dims),
        );
    }
}

/// Factors that turn a texel directly into a gray value.
fn window_factors(window: Window, scale: Scale) -> (f32, f32) {
    let (gain, bias) = window.gain_bias();
    (
        (gain * scale.scale * TEXEL_RANGE) as f32,
        (gain * scale.offset + bias) as f32,
    )
}

fn extent(dims: [usize; 3]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: dims[0] as u32,
        height: dims[1] as u32,
        depth_or_array_layers: dims[2] as u32,
    }
}

fn vector(value: DVec3) -> [f32; 4] {
    value.as_vec3().extend(0.0).to_array()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn directions(orientation: DQuat) -> [DVec3; 3] {
        SolidView {
            orientation,
            pan: DVec2::ZERO,
            mm_per_pixel: 1.0,
            coarseness: 1.0,
            projection: None,
            inverted: false,
        }
        .directions()
    }

    #[test]
    fn yaw_pitch_matches_upright_basis() {
        for (yaw, pitch) in [
            (0.0_f64, 0.0_f64),
            (1.1, 0.4),
            (-2.5, -0.9),
            (0.7, FRAC_PI_2),
            (-0.7, -FRAC_PI_2),
        ] {
            let (ys, yc) = yaw.sin_cos();
            let (ps, pc) = pitch.sin_cos();
            let expected_right = DVec3::new(yc, -ys, 0.0);
            let expected_forward = DVec3::new(ys * pc, yc * pc, -ps);
            let expected_up = expected_right.cross(expected_forward);
            let [right, up, forward] = directions(SolidView::from_yaw_pitch(yaw, pitch));
            assert!((right - expected_right).length() < 1e-12);
            assert!((up - expected_up).length() < 1e-12);
            assert!((forward - expected_forward).length() < 1e-12);
        }
    }

    #[test]
    fn upright_orbit_clamps_poles_and_turns_cleanly_at_top() {
        let top = SolidView::orbit_upright(DQuat::IDENTITY, 0.0, 10.0);
        let [_, _, forward] = directions(top);
        assert!((forward - DVec3::NEG_Z).length() < 1e-12);

        let turned = SolidView::orbit_upright(top, FRAC_PI_2, 0.0);
        let [right, up, forward] = directions(turned);
        assert!((right - DVec3::NEG_Y).length() < 1e-12);
        assert!((up - DVec3::X).length() < 1e-12);
        assert!((forward - DVec3::NEG_Z).length() < 1e-12);
    }

    #[test]
    fn free_orbit_tumbles_past_poles_and_rolls_around_view_ray() {
        // Tumbling 180° vertically flips over the top to an upside-down posterior view.
        let flipped = SolidView::orbit_free(DQuat::IDENTITY, 0.0, PI);
        let [right, up, forward] = directions(flipped);
        assert!((right - DVec3::X).length() < 1e-12);
        assert!((up - DVec3::NEG_Z).length() < 1e-12);
        assert!((forward - DVec3::NEG_Y).length() < 1e-12);

        // Positive roll turns clockwise on screen: head (+Z) moves toward +right.
        let rolled = SolidView::roll(DQuat::IDENTITY, FRAC_PI_2);
        let [right, up, forward] = directions(rolled);
        assert!((right - DVec3::Z).length() < 1e-12);
        assert!((up - DVec3::NEG_X).length() < 1e-12);
        assert!((forward - DVec3::Y).length() < 1e-12);
    }

    #[test]
    fn level_preserves_upright_poses_and_removes_roll_and_inversion() {
        for (yaw, pitch) in [(0.0, 0.0), (1.2, -0.4), (0.0, FRAC_PI_2), (0.8, FRAC_PI_2)] {
            let upright = SolidView::from_yaw_pitch(yaw, pitch);
            assert!(SolidView::angle_between(SolidView::level(upright), upright) < 1e-12);
        }

        let rolled_front = SolidView::roll(DQuat::IDENTITY, 0.7);
        assert!(SolidView::angle_between(SolidView::level(rolled_front), DQuat::IDENTITY) < 1e-12);

        // Upside-down posterior levels to upright posterior (yaw = PI, pitch = 0).
        let upside_down_back = SolidView::orbit_free(DQuat::IDENTITY, 0.0, PI);
        let leveled = SolidView::level(upside_down_back);
        let expected_back = SolidView::from_yaw_pitch(PI, 0.0);
        assert!(SolidView::angle_between(leveled, expected_back) < 1e-12);
    }
}

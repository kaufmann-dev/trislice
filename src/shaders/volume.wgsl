// Casts parallel rays through the volume. Positions are texture coordinates (0 to 1), distances
// along a ray are millimetres.

struct Camera {
    origin: vec4f,          // ray start of the top-left pixel
    right: vec4f,           // step per pixel
    down: vec4f,
    direction: vec4f,       // step per millimetre
    to_frame_x: vec4f,      // columns that turn a texture gradient into a patient direction
    to_frame_y: vec4f,
    to_frame_z: vec4f,
    light: vec4f,
    dims: vec4f,            // voxels per axis
    bricks: vec4f,          // voxels per brick
    length: f32,            // longest possible ray
    step: f32,
    table_gain: f32,        // value to position in the colour table
    table_bias: f32,
    window_gain: f32,
    window_bias: f32,
    brick_low: f32,         // value range of the brick maxima
    brick_high: f32,
    projection: f32,        // 1 for maximum intensity, 0 for shaded
    inverted: f32,
    _padding: vec2f,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var volume: texture_3d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var bricks: texture_3d<f32>; // r: visible, g: highest value
@group(0) @binding(4) var table: texture_2d<f32>;

const BACKGROUND = vec4f(0.0, 0.0, 0.0, 1.0);

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn value_at(at: vec3f) -> f32 {
    return textureSampleLevel(volume, linear, at, 0.0).r;
}

// Spreads the sampling error, which would otherwise show as rings.
fn noise(pixel: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
}

@fragment
fn fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = position.xy - 0.5;
    let start = camera.origin.xyz + pixel.x * camera.right.xyz + pixel.y * camera.down.xyz;

    // A ray parallel to a face would divide by zero, so give every direction some slope.
    var direction = camera.direction.xyz;
    let tiny = vec3f(1e-9);
    direction = select(direction, tiny, abs(direction) < tiny);
    let inverse = 1.0 / direction;
    let to_low = -start * inverse;
    let to_high = (1.0 - start) * inverse;
    let near = min(to_low, to_high);
    let far = max(to_low, to_high);
    let enter = max(max(near.x, near.y), max(near.z, 0.0));
    let leave = min(min(far.x, far.y), min(far.z, camera.length));
    if enter >= leave {
        return BACKGROUND;
    }

    let voxel = 1.0 / camera.dims.xyz;
    let per_brick = camera.bricks.xyz * voxel;
    let last_brick = vec3i(textureDimensions(bricks)) - 1;
    let forward = step(vec3f(0.0), direction);
    var along = enter + camera.step * noise(position.xy);
    var highest = -1.0;
    var color = vec3f(0.0);
    var opacity = 0.0;

    loop {
        if along >= leave || opacity > 0.98 {
            break;
        }
        let at = start + direction * along;
        let brick = clamp(vec3i(floor(at / per_brick)), vec3i(0), last_brick);
        let info = textureLoad(bricks, brick, 0).rg;
        let brick_highest = mix(camera.brick_low, camera.brick_high, info.g);
        let empty = select(info.r == 0.0, brick_highest <= highest, camera.projection > 0.5);
        if empty {
            // Jump past the brick in whole steps, so that skipping never moves the samples.
            let exits = ((vec3f(brick) + forward) * per_brick - at) * inverse;
            let exit = max(min(exits.x, min(exits.y, exits.z)), 0.0);
            along += camera.step * max(ceil(exit / camera.step), 1.0);
            continue;
        }

        let value = value_at(at);
        if camera.projection > 0.5 {
            highest = max(highest, value);
            along += camera.step;
            continue;
        }

        let entry = textureSampleLevel(
            table, linear, vec2f(value * camera.table_gain + camera.table_bias, 0.5), 0.0);
        if entry.a > 0.0 {
            let gradient = vec3f(
                value_at(at + vec3f(voxel.x, 0.0, 0.0)) - value_at(at - vec3f(voxel.x, 0.0, 0.0)),
                value_at(at + vec3f(0.0, voxel.y, 0.0)) - value_at(at - vec3f(0.0, voxel.y, 0.0)),
                value_at(at + vec3f(0.0, 0.0, voxel.z)) - value_at(at - vec3f(0.0, 0.0, voxel.z)),
            ) * camera.dims.xyz;
            let normal = camera.to_frame_x.xyz * gradient.x
                + camera.to_frame_y.xyz * gradient.y
                + camera.to_frame_z.xyz * gradient.z;
            let size = length(normal);
            var shade = 1.0;
            var shine = 0.0;
            if size > 1e-6 {
                let facing = abs(dot(normal / size, camera.light.xyz));
                shade = 0.25 + 0.75 * facing;
                shine = 0.15 * pow(facing, 32.0);
            }
            // Opacity is defined per millimetre, so the step length never changes the look.
            let covered = 1.0 - pow(1.0 - min(entry.a, 0.999), camera.step);
            color += (1.0 - opacity) * covered * (entry.rgb * shade + shine);
            opacity += (1.0 - opacity) * covered;
        }
        along += camera.step;
    }

    if camera.projection > 0.5 {
        if highest < -0.99999 {
            return BACKGROUND;
        }
        let gray = clamp(highest * camera.window_gain + camera.window_bias, 0.0, 1.0);
        return vec4f(vec3f(mix(gray, 1.0 - gray, camera.inverted)), 1.0);
    }
    return vec4f(color, 1.0);
}

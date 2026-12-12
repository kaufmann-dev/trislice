// Draws one plane through the volume. All positions are texture coordinates (0 to 1).

struct Plane {
    origin: vec4f,     // centre of the top-left pixel
    right: vec4f,      // step per pixel
    down: vec4f,
    loaded: vec2f,     // loaded part along the slice axis
    gain: f32,
    bias: f32,
    inverted: f32,
    _padding: vec3f,
}

@group(0) @binding(0) var<uniform> plane: Plane;
@group(0) @binding(1) var volume: texture_3d<f32>;
@group(0) @binding(2) var linear: sampler;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = position.xy - 0.5;
    let at = plane.origin.xyz + pixel.x * plane.right.xyz + pixel.y * plane.down.xyz;
    let value = textureSampleLevel(volume, linear, at, 0.0).r;
    let inside = all(at >= vec3f(0.0)) && all(at <= vec3f(1.0))
        && at.z >= plane.loaded.x && at.z <= plane.loaded.y;
    if !inside {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let gray = clamp(value * plane.gain + plane.bias, 0.0, 1.0);
    return vec4f(vec3f(mix(gray, 1.0 - gray, plane.inverted)), 1.0);
}

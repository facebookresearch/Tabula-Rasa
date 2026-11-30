// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

// Standalone variant of noise.wgsl: 16 PCG samples per pixel, 16 pixels per workgroup.
enable subgroups;

struct Params {
    resolutionX: f32,
    resolutionY: f32,
    fieldResolution: f32,
    sampleCount: f32,
    seed: f32,
    outputMode: f32,      // 0 = Final Noise; 3-9 select a G-buffer channel
    fieldType: f32,       // 0 = White, 1 = Blended Adaptive, 2 = Adaptive
    rngType: f32,         // 0 = Threefry (JAX-compatible), 1 = PCG (fast)
    estimatorMode: f32,   // 0 = Biased (N samples), 1 = Unbiased (2N samples)
    histogramBinCount: f32,     // Number of bins for the weighted histogram (1-256)
    meshScale: f32,
    // Mesh normalization, so skinned vertices land in the same space as static ones
    meshNormCenterX: f32,
    meshNormCenterY: f32,
    meshNormCenterZ: f32,
    meshNormScale: f32,
    centerBackgroundCube: f32, // Whether background geometry is centered within field cells
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var outputTexture: texture_storage_2d<rgba32float, write>;      // Noise channels 0-3
@group(0) @binding(2) var positionTexture: texture_2d<f32>;    // From rasterizer: XY = warped pos, ZW = original pos
@group(0) @binding(3) var footprintTexture: texture_2d<f32>;   // From rasterizer: X = footprint, YZW = derivatives
@group(0) @binding(7) var outputTexture1: texture_storage_2d<rgba32float, write>;     // Noise channels 4-7
@group(0) @binding(8) var outputTexture2: texture_storage_2d<rgba32float, write>;     // Noise channels 8-11
@group(0) @binding(9) var outputTexture3: texture_storage_2d<rgba32float, write>;     // Noise channels 12-15

const PI: f32 = 3.14159265359;

// Value type for 16-channel noise (stored as 4 vec4s for efficiency)
struct Value16 {
    v0: vec4<f32>,  // channels 0-3
    v1: vec4<f32>,  // channels 4-7
    v2: vec4<f32>,  // channels 8-11
    v3: vec4<f32>,  // channels 12-15
}

fn value16Lerp(a: Value16, b: Value16, t: f32) -> Value16 {
    var v: Value16;
    v.v0 = mix(a.v0, b.v0, t);
    v.v1 = mix(a.v1, b.v1, t);
    v.v2 = mix(a.v2, b.v2, t);
    v.v3 = mix(a.v3, b.v3, t);
    return v;
}

// =============================================================================
// PCG 32-bit hash
// =============================================================================
// Copyright (c) 2014 M. E. O'Neill / pcg-random.org
// Licensed under the Apache License, Version 2.0. A copy is included at
// third_party_licenses/Apache-2.0.txt; you may also obtain one at
// https://www.apache.org/licenses/LICENSE-2.0
//
// MODIFIED: translated from GLSL to WGSL and renamed from `pcg` to `pcgHash`.
// Constants, shift schedule and operation order are unchanged.
//
// See THIRD_PARTY_NOTICES.md §2.
//
// ~6 ops per call, sufficient statistical quality for graphics.
// =============================================================================

fn pcgHash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Generate two 32-bit random values from seed

// PCG-based key generation
fn pcgKey(seed: u32) -> vec2<u32> {
    return vec2<u32>(pcgHash(seed), pcgHash(seed ^ 0x9E3779B9u));
}

// PCG fold-in: mix additional data into key
fn pcgFoldIn(key: vec2<u32>, data: u32) -> vec2<u32> {
    let mixed = pcgHash(key.x ^ data);
    return vec2<u32>(mixed, pcgHash(mixed ^ key.y));
}

// PCG random bits from state
fn pcgRandomBits(key: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(pcgHash(key.x ^ key.y), pcgHash(key.y ^ (key.x * 1664525u)));
}

fn boxMuller(u: vec2<f32>) -> vec2<f32> {
    let r = sqrt(-2.0 * log(max(u.x, 1e-10)));
    let theta = 2.0 * PI * u.y;
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

// Convert footprint (Jacobian determinant) to LOD level
// Matches: footprint = 16 / sqrt(footprint); level = log2(footprint)
fn footprintToLevel(footprint: f32) -> f32 {
    let scaledFootprint = 16.0 / sqrt(max(footprint, 0.0001));
    return log2(max(scaledFootprint, 1.0));
}

fn boxFilter(sample: vec2<f32>, filterSize: vec2<f32>) -> vec2<f32> {
    return sample * filterSize;
}

var<workgroup> nextShufflePixel: atomic<u32>;

fn shuffleGridKey(grid: vec3<f32>) -> u32 {
    let cell = vec3<u32>(vec3<i32>(floor(grid)));
    let xy = pcgFoldIn(pcgFoldIn(pcgKey(0u), cell.x), cell.y);
    return pcgRandomBits(pcgFoldIn(xy, cell.z)).x % (1u << 30u);
}

fn shufflePair(key: vec2<u32>, pair: u32) -> vec2<f32> {
    let bits = pcgRandomBits(pcgFoldIn(key, pair));
    return boxMuller(vec2<f32>(bits) * 2.3283064365386963e-10);
}

fn shuffleLevelValue(pos: vec3<f32>, level: i32, scale: f32) -> Value16 {
    let grid = ((pos * scale / 4.0 + 1.0) * 0.5) * params.fieldResolution;
    let key = pcgFoldIn(pcgFoldIn(pcgKey(shuffleGridKey(grid)), u32(level)), bitcast<u32>(params.seed));
    return Value16(
        vec4<f32>(shufflePair(key, 0u), shufflePair(key, 1u)),
        vec4<f32>(shufflePair(key, 2u), shufflePair(key, 3u)),
        vec4<f32>(shufflePair(key, 4u), shufflePair(key, 5u)),
        vec4<f32>(shufflePair(key, 6u), shufflePair(key, 7u))
    );
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>,
             @builtin(subgroup_invocation_id) lane: u32,
             @builtin(subgroup_size) wave: u32) {
    // Subgroup lanes need not be ordered like local invocation IDs.
    var first = 0u;
    if (lane == 0u) {
        first = atomicAdd(&nextShufflePixel, wave / 16u);
    }
    let x = 16u * group.x + subgroupBroadcastFirst(first) + lane / 16u;
    let size = vec2<f32>(params.resolutionX, params.resolutionY);
    let pixel = vec2<i32>(i32(min(x, u32(size.x) - 1u)), i32(group.y));
    let sample = lane % 16u;
    let h = vec2<f32>(f32(sample), f32(reverseBits(sample) >> 28u)) / 16.0;
    let jitter = vec2<f32>(pixel) + boxFilter(h * 2.0 - 1.0, 1.0 / size) * size * 0.5;
    let base = vec2<i32>(floor(jitter));
    let last = vec2<i32>(size) - 1;
    let lo = clamp(base, vec2<i32>(0), last);
    let hi = clamp(base + 1, vec2<i32>(0), last);
    let f = fract(jitter);
    let pos = mix(
        mix(textureLoad(positionTexture, lo, 0).xyz, textureLoad(positionTexture, vec2(hi.x, lo.y), 0).xyz, f.x),
        mix(textureLoad(positionTexture, vec2(lo.x, hi.y), 0).xyz, textureLoad(positionTexture, hi, 0).xyz, f.x), f.y);

    let level = footprintToLevel(textureLoad(footprintTexture, pixel, 0).x);
    let l0 = clamp(i32(floor(level)), 0, 8);
    let l1 = clamp(i32(floor(level)) + 1, 0, 8);
    let scales = pow(vec2<f32>(2.0), vec2<f32>(f32(l0), f32(l1)));
    let t = fract(level);
    let v0 = shuffleLevelValue(pos, l0, scales.x);
    var v1 = v0;
    if (l0 != l1) {
        v1 = shuffleLevelValue(pos, l1, scales.y);
    }
    var sum = value16Lerp(v0, v1, t);

    // Reconstruct each occupied bin's mass from its 16 lanes instead of clearing a histogram.
    let grid = ((pos / 4.0 + 1.0) * 0.5) * params.fieldResolution;
    let own = vec4<u32>(shuffleGridKey(grid * scales.x) % 64u, shuffleGridKey(grid * scales.y) % 64u,
                        u32((1.0 - t) * 1024.0), u32(t * 1024.0));
    var mass = vec2<u32>(0u);
    for (var k = 0u; k < 16u; k++) {
        let other = subgroupShuffle(own, (lane & ~15u) + k);
        mass += select(vec2<u32>(0u), other.zw, own.xy == other.xy);
    }
    var q = own.z * mass.x + own.w * mass.y;
    for (var mask = 1u; mask < 16u; mask *= 2u) {
        q += subgroupShuffleXor(q, mask);
        sum.v0 += subgroupShuffleXor(sum.v0, mask);
        sum.v1 += subgroupShuffleXor(sum.v1, mask);
        sum.v2 += subgroupShuffleXor(sum.v2, mask);
        sum.v3 += subgroupShuffleXor(sum.v3, mask);
    }
    if (sample == 0u && x < u32(size.x)) {
        let correction = 1.0 / sqrt(f32(q) / (16.0 * 1024.0 * 16.0 * 1024.0));
        textureStore(outputTexture, pixel, (sum.v0 / 16.0) * correction);
        textureStore(outputTexture1, pixel, (sum.v1 / 16.0) * correction);
        textureStore(outputTexture2, pixel, (sum.v2 / 16.0) * correction);
        textureStore(outputTexture3, pixel, (sum.v3 / 16.0) * correction);
    }
}

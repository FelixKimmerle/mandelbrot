#version 450

// One instance per contour segment. Each instance is a 4-vertex triangle strip
// expanded here into a screen-space quad of constant pixel width. The quad is
// also extended by half the width past both endpoints (square caps), so
// neighbouring segments always overlap. Vulkan line primitives drop segments
// shorter than a pixel, which leaves gaps at full resolution.

layout(location = 0) in vec2 inP0;     // segment start, NDC
layout(location = 1) in vec4 inColor;  // R8G8B8A8_UNORM
layout(location = 2) in vec2 inP1;     // segment end, NDC

layout(push_constant) uniform PushConstants {
    vec2 viewport;    // framebuffer size in pixels
    float halfWidth;  // pixels
} pc;

layout(location = 0) out vec4 vColor;

void main() {
    vec2 a = (inP0 * 0.5 + 0.5) * pc.viewport;
    vec2 b = (inP1 * 0.5 + 0.5) * pc.viewport;
    vec2 d = b - a;
    float len = length(d);
    vec2 dir = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    vec2 normal = vec2(-dir.y, dir.x);

    // Strip order: 0 = start/left, 1 = start/right, 2 = end/left, 3 = end/right.
    int i = gl_VertexIndex;
    vec2 p = (i < 2) ? a - dir * pc.halfWidth : b + dir * pc.halfWidth;
    p += normal * pc.halfWidth * (((i & 1) == 0) ? -1.0 : 1.0);

    gl_Position = vec4(p / pc.viewport * 2.0 - 1.0, 0.0, 1.0);
    vColor = inColor;
}

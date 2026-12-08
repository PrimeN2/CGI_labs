#version 450
#extension GL_GOOGLE_include_directive : require

#include "lighting_uniforms.glsl"

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
#if !CGI_LAB2_LIGHTING_ONLY
layout(location = 2) in vec2 uv;
layout(location = 2) out vec2 objectUv;
#endif
#if CGI_LAB3_EXTRAS
layout(location = 3) out vec3 localPosition;
layout(location = 4) out vec3 localNormal;
#endif

void main() {
    vec4 world = object.model * vec4(position, 1.0);
    worldPosition = world.xyz;
    worldNormal = mat3(object.normalMatrix) * normal;
#if !CGI_LAB2_LIGHTING_ONLY
    objectUv = uv;
#endif
#if CGI_LAB3_EXTRAS
    localPosition = position;
    localNormal = normal;
#endif
    gl_Position = scene.viewProjection * world;
}

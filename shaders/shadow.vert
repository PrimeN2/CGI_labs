#version 450
#extension GL_GOOGLE_include_directive : require

#include "lighting_uniforms.glsl"

layout(location = 0) in vec3 position;

void main() {
    gl_Position = scene.lightViewProjection * object.model * vec4(position, 1.0);
}

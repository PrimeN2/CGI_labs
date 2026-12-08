#version 450

layout(location = 0) in vec3 local_position;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 face = abs(local_position);
    if (face.x >= face.y && face.x >= face.z) {
        out_color = local_position.x >= 0.0
            ? vec4(0.96, 0.32, 0.20, 1.0)
            : vec4(0.75, 0.19, 0.30, 1.0);
    } else if (face.y >= face.z) {
        out_color = local_position.y >= 0.0
            ? vec4(0.27, 0.78, 0.48, 1.0)
            : vec4(0.17, 0.55, 0.37, 1.0);
    } else {
        out_color = local_position.z >= 0.0
            ? vec4(0.25, 0.56, 0.96, 1.0)
            : vec4(0.19, 0.38, 0.75, 1.0);
    }
}

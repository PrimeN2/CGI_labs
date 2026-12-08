layout(std140, set = 0, binding = 0) uniform SceneUniform {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 cameraForward;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    vec4 ambientColorStrength;
    uvec4 lightCounts;
#if CGI_LAB4_SHADOWS
    mat4 lightViewProjection;
    uint shadowsEnabled;
#endif
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    mat4 normalMatrix;
    vec4 tint;
    vec4 specularShininess;
} object;

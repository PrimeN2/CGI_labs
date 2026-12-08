#version 450
#extension GL_GOOGLE_include_directive : require

#include "lighting_uniforms.glsl"

#if CGI_LOCAL_LIGHTS
struct PointLight {
    vec4 position;
    vec4 colorIntensity;
};

struct SpotLight {
    PointLight emitter;
    vec4 directionInnerCos;
    vec4 outerCos;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} points;

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight lights[];
} spots;
#endif

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
#if !CGI_LAB2_LIGHTING_ONLY
layout(location = 2) in vec2 objectUv;
layout(set = 1, binding = 1) uniform sampler2D albedoSampler;
#endif
#if CGI_LAB4_SHADOWS
layout(set = 0, binding = 3) uniform sampler2DShadow sunShadowMap;
#endif
#if CGI_LAB3_EXTRAS
layout(location = 3) in vec3 localPosition;
layout(location = 4) in vec3 localNormal;
layout(push_constant) uniform Sampling {
    uint mode;
    float scale;
    float sharpness;
    float padding;
} sampling;
#endif

layout(constant_id = 0) const bool encodeSrgb = false;
layout(location = 0) out vec4 out_color;

vec3 unitOrZero(vec3 v) {
    float lengthSquared = dot(v, v);
    return lengthSquared > 1e-12 ? v * inversesqrt(lengthSquared) : vec3(0.0);
}

#if !CGI_LAB2_LIGHTING_ONLY
vec3 sampleAlbedo() {
#if CGI_LAB3_EXTRAS
    if (sampling.mode != 0u) {
        vec3 weights = pow(abs(unitOrZero(localNormal)), vec3(sampling.sharpness));
        weights /= max(dot(weights, vec3(1.0)), 1e-6);
        vec3 p = localPosition * sampling.scale;
        vec3 x = texture(albedoSampler, vec2(p.z, -p.y)).rgb;
        vec3 y = texture(albedoSampler, vec2(p.x, p.z)).rgb;
        vec3 z = texture(albedoSampler, vec2(p.x, -p.y)).rgb;
        return x * weights.x + y * weights.y + z * weights.z;
    }
#endif
    return texture(albedoSampler, objectUv).rgb;
}
#endif

#if CGI_LAB4_SHADOWS
float sunVisibility(vec3 world) {
    vec4 lightClip = scene.lightViewProjection * vec4(world, 1.0);
    vec3 lightNdc = lightClip.xyz / lightClip.w;
    vec2 uv = lightNdc.xy * 0.5 + 0.5;
    if (lightNdc.z < 0.0 || lightNdc.z >= 1.0 ||
        any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) {
        return 1.0;
    }
    return textureLod(sunShadowMap, vec3(uv, lightNdc.z), 0.0);
}
#endif

vec3 blinnPhong(vec3 n, vec3 v, vec3 l, vec3 albedo, vec3 radiance) {
    float diffuse = max(dot(n, l), 0.0);
    if (diffuse == 0.0) {
        return vec3(0.0);
    }
    vec3 halfway = unitOrZero(l + v);
    float specular = pow(max(dot(n, halfway), 0.0), object.specularShininess.w);
    return radiance * (albedo * diffuse + object.specularShininess.rgb * specular);
}

#if CGI_LOCAL_LIGHTS
vec3 localRadiance(vec4 colorIntensity, vec3 toLight) {
    const float minDistance = 0.05;
    float distanceSquared = max(dot(toLight, toLight), minDistance * minDistance);
    return colorIntensity.rgb * (colorIntensity.w / distanceSquared);
}
#endif

void main() {
    vec3 n = unitOrZero(worldNormal);
    vec3 v = scene.cameraForward.w == 0.0
        ? unitOrZero(scene.cameraPosition.xyz - worldPosition)
        : -scene.cameraForward.xyz;
    vec3 albedo = object.tint.rgb;
#if !CGI_LAB2_LIGHTING_ONLY
    albedo *= sampleAlbedo();
#endif
    vec3 result = albedo * scene.ambientColorStrength.rgb * scene.ambientColorStrength.w;

    float visibility = 1.0;
#if CGI_LAB4_SHADOWS
    if (scene.shadowsEnabled != 0u && scene.lightColorIntensity.w > 0.0) {
        visibility = sunVisibility(worldPosition);
    }
#endif
    result += blinnPhong(n, v, -scene.lightDirection.xyz, albedo,
        scene.lightColorIntensity.rgb * (scene.lightColorIntensity.w * visibility));

#if CGI_LOCAL_LIGHTS
    for (uint i = 0; i < scene.lightCounts.x; ++i) {
        PointLight light = points.lights[i];
        vec3 toLight = light.position.xyz - worldPosition;
        result += blinnPhong(n, v, unitOrZero(toLight), albedo, localRadiance(light.colorIntensity, toLight));
    }
    for (uint i = 0; i < scene.lightCounts.y; ++i) {
        SpotLight light = spots.lights[i];
        vec3 toLight = light.emitter.position.xyz - worldPosition;
        vec3 l = unitOrZero(toLight);
        float cosAngle = dot(-l, light.directionInnerCos.xyz);
        float cone = smoothstep(light.outerCos.x, light.directionInnerCos.w, cosAngle);
        result += blinnPhong(n, v, l, albedo, cone * localRadiance(light.emitter.colorIntensity, toLight));
    }
#endif

    if (encodeSrgb) {
        result = clamp(result, 0.0, 1.0);
        result = mix(1.055 * pow(result, vec3(1.0 / 2.4)) - 0.055, result * 12.92,
            lessThanEqual(result, vec3(0.0031308)));
    }
    out_color = vec4(result, 1.0);
}

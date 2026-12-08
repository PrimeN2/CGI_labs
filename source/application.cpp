#include "application.hpp"
#include "gpu_upload.hpp"

#if CGI_LAB4_SHADOWS
#include "shadow_map.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

namespace application {

namespace {

using namespace graphics::upload;
using Vec3 = std::array<float, 3>;

constexpr float radians(float degrees) {
	return degrees * (std::numbers::pi_v<float> / 180.0f);
}

struct alignas(16) Mat4 {
	float values[16]{};
};

struct Vertex {
	Vec3 position;
	Vec3 normal;
	std::array<float, 2> uv;
};

struct Camera {
#if CGI_LAB4_SHADOWS
	Vec3 position{0.15f, 2.65f, 5.1f};
	float yaw = radians(2.0f);
	float pitch = radians(-28.0f);
	float ortho_half_height = 2.6f;
#else
#if CGI_LAB2_LIGHTING_ONLY
	Vec3 position{0.0f, 0.0f, 3.0f};
#else
	Vec3 position{0.0f, 0.0f, 4.3f};
#endif
	float yaw = 0.0f;
	float pitch = 0.0f;
	float ortho_half_height = 1.8f;
#endif
	float fov = radians(45.0f);
	float near_plane = 0.1f;
	float far_plane = 100.0f;
	bool perspective = true;
};

struct Transform {
	float rotation[3]{0.45f, 0.65f, 0.0f};
	float position[3]{0.0f, 0.0f, 0.0f};
	float scale = 1.0f;
	bool auto_rotate = true;
};

struct Material {
#if CGI_LAB2_LIGHTING_ONLY
	Vec3 tint{0.22f, 0.56f, 0.75f};
#else
	Vec3 tint{1.0f, 1.0f, 1.0f};
#endif
	Vec3 specular{1.0f, 1.0f, 1.0f};
	float shininess = 48.0f;
};

struct MeshRange {
	uint32_t first_index;
	uint32_t index_count;
};

#if CGI_LAB3_EXTRAS
struct Sampling {
	uint32_t mode = 0;
	float scale = 2.0f;
	float sharpness = 3.0f;
	float padding = 0.0f;
};
static_assert(sizeof(Sampling) == 16 && offsetof(Sampling, scale) == 4 &&
	offsetof(Sampling, sharpness) == 8 && offsetof(Sampling, padding) == 12);
#endif

struct SceneObject {
	const char* name;
	Transform transform{};
	Material material{};
	MeshRange mesh{};
#if CGI_LAB3_EXTRAS
	int texture_index = 0;
	Sampling sampling{};
#endif
};

struct DirectionalLight {
#if CGI_LAB4_SHADOWS
	float yaw = radians(123.0f);
	float pitch = radians(-43.0f);
#else
	float yaw = radians(38.0f);
	float pitch = radians(-32.0f);
#endif
	Vec3 color{1.0f, 0.95f, 0.88f};
	float intensity = 0.95f;
	bool enabled = true;
};

#if CGI_LAB4_SHADOWS
struct ShadowSettings {
	bool enabled = true;
	float half_extent = 3.6f;
	float constant_bias = 2.0f;
	float slope_bias = 1.5f;
};
#endif

#if CGI_LOCAL_LIGHTS
struct PointLight {
	Vec3 position{-1.2f, 0.8f, 1.6f};
	Vec3 color{1.0f, 0.38f, 0.18f};
	float intensity = 4.0f;
};

struct SpotLight {
	PointLight emitter{{1.0f, 0.9f, 2.0f}, {0.45f, 0.68f, 1.0f}, 8.0f};
	float yaw = radians(27.0f);
	float pitch = radians(-22.0f);
	float inner_angle = 10.0f;
	float outer_angle = 28.0f;
};
#endif

struct alignas(16) Float4 {
	float x, y, z, w;
};

struct SceneUniform {
	Mat4 view_projection;
	Float4 camera_position;
	Float4 camera_forward;
	Float4 light_direction;
	Float4 light_color_intensity;
	Float4 ambient_color_strength;
	alignas(16) std::array<uint32_t, 4> light_counts;
#if CGI_LAB4_SHADOWS
	Mat4 light_view_projection;
	alignas(16) uint32_t shadows_enabled;
#endif
};

struct ModelUniform {
	Mat4 model;
	Mat4 normal_matrix;
	Float4 tint;
	Float4 specular_shininess;
};

#if CGI_LOCAL_LIGHTS
struct PointGpu {
	Float4 position;
	Float4 color_intensity;
};

struct SpotGpu {
	PointGpu emitter;
	Float4 direction_inner_cos;
	Float4 outer_cos;
};
#endif

static_assert(sizeof(Mat4) == 64 && sizeof(Float4) == 16);
static_assert(offsetof(SceneUniform, camera_position) == 64 &&
	offsetof(SceneUniform, camera_forward) == 80 &&
	offsetof(SceneUniform, light_direction) == 96 &&
	offsetof(SceneUniform, light_color_intensity) == 112 &&
	offsetof(SceneUniform, ambient_color_strength) == 128 &&
	offsetof(SceneUniform, light_counts) == 144);
#if CGI_LAB4_SHADOWS
static_assert(offsetof(SceneUniform, light_view_projection) == 160 &&
	offsetof(SceneUniform, shadows_enabled) == 224 && sizeof(SceneUniform) == 240);
#else
static_assert(sizeof(SceneUniform) == 160);
#endif
static_assert(offsetof(ModelUniform, normal_matrix) == 64 && offsetof(ModelUniform, tint) == 128 &&
	offsetof(ModelUniform, specular_shininess) == 144 && sizeof(ModelUniform) == 160);
#if CGI_LOCAL_LIGHTS
static_assert(offsetof(PointGpu, color_intensity) == 16 && sizeof(PointGpu) == 32);
static_assert(offsetof(SpotGpu, direction_inner_cos) == 32 &&
	offsetof(SpotGpu, outer_cos) == 48 && sizeof(SpotGpu) == 64);
#endif


#if !CGI_LAB2_LIGHTING_ONLY
struct TextureAsset {
	const char* label;
	const char* path;
	Texture gpu{};
	VkDescriptorSet set = VK_NULL_HANDLE;
};
#endif

enum Binding : uint32_t { scene_binding, point_binding, spot_binding, shadow_binding };
#if CGI_LOCAL_LIGHTS
constexpr VkDeviceSize initial_light_capacity = 1;
#endif

Camera camera;
SceneObject objects[] = {
#if CGI_LAB4_SHADOWS
	{
		.name = "Cube",
		.transform = {.rotation = {0.0f, -0.36f, 0.0f}, .position = {0.0f, -0.23f, 0.0f}, .auto_rotate = false},
	},
#else
	{"Cube"},
#endif
#if !CGI_LAB2_LIGHTING_ONLY
	{
		.name = "Sphere",
#if CGI_LAB4_SHADOWS
		.transform = {.rotation = {}, .position = {1.43f, -0.33f, -0.28f}, .scale = 0.84f, .auto_rotate = false},
#else
		.transform = {.rotation = {}, .position = {1.43f, 0.0f, 0.0f}, .scale = 0.84f, .auto_rotate = false},
#endif
#if CGI_LAB3_EXTRAS
		.texture_index = 1,
		.sampling = {.mode = 1},
#endif
	},
#endif
#if CGI_LAB4_SHADOWS
	{
		.name = "Floor",
		.transform = {.rotation = {}, .position = {0.52f, -0.75f, -0.48f}, .auto_rotate = false},
		.material = {.tint = {0.89f, 0.91f, 0.95f}, .specular = {0.035f, 0.035f, 0.035f}},
#if CGI_LAB3_EXTRAS
		.texture_index = 2,
#endif
	},
#endif
};
#if CGI_LAB2_LIGHTING_ONLY
VkDescriptorSet solid_material_set = VK_NULL_HANDLE;
#else
TextureAsset textures[] = {
	{"UV grid", "assets/textures/uv-grid.png"},
#if CGI_LAB3_EXTRAS
	{"Ceramic tiles", "assets/textures/ceramic-tiles.png"},
#if CGI_LAB4_SHADOWS
	{"Stone floor", "assets/textures/stone-floor.png"},
#endif
#endif
};
int selected_object = 0;
VkSampler albedo_sampler = VK_NULL_HANDLE;
#endif
DirectionalLight directional;
#if CGI_LAB4_SHADOWS
ShadowSettings shadow_settings;
graphics::ShadowMap shadow_map;
#endif
Vec3 ambient_color{0.82f, 0.89f, 1.0f};
float ambient_strength = 0.17f;
#if CGI_LOCAL_LIGHTS
std::vector<PointLight> point_lights;
std::vector<SpotLight> spot_lights;
VkDeviceSize max_storage_range = 0;
#endif

VkDeviceSize model_stride = 0;

Buffer vertex_buffer;
Buffer index_buffer;
Buffer scene_uniform;
Buffer model_uniform;
#if CGI_LOCAL_LIGHTS
Buffer point_storage;
Buffer spot_storage;
#endif

VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;

Vec3 subtract(const Vec3& a, const Vec3& b) {
	return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

float dot(const Vec3& a, const Vec3& b) {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 cross(const Vec3& a, const Vec3& b) {
	return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0]};
}

Vec3 normalize(const Vec3& v) {
	const float length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	return {v[0] / length, v[1] / length, v[2] / length};
}

Vec3 forwardDirection(float yaw, float pitch) {
	const float cos_pitch = std::cos(pitch);
	return {-std::sin(yaw) * cos_pitch, std::sin(pitch), -std::cos(yaw) * cos_pitch};
}

Float4 pack(const Vec3& v, float w = 0.0f) {
	return {v[0], v[1], v[2], w};
}

#if CGI_LOCAL_LIGHTS
PointGpu gpuLight(const PointLight& light) {
	return {pack(light.position), pack(light.color, light.intensity)};
}

SpotGpu gpuLight(const SpotLight& light) {
	return {gpuLight(light.emitter),
		pack(forwardDirection(light.yaw, light.pitch), std::cos(radians(light.inner_angle))),
		{std::cos(radians(light.outer_angle)), 0.0f, 0.0f, 0.0f}};
}
#endif

Mat4 identity() {
	Mat4 result{};
	result.values[0] = 1.0f;
	result.values[5] = 1.0f;
	result.values[10] = 1.0f;
	result.values[15] = 1.0f;
	return result;
}

Mat4 multiply(const Mat4& lhs, const Mat4& rhs) {
	Mat4 result{};
	for (uint32_t column = 0; column < 4; ++column) {
		for (uint32_t row = 0; row < 4; ++row) {
			for (uint32_t index = 0; index < 4; ++index) {
				result.values[column * 4 + row] +=
					lhs.values[index * 4 + row] * rhs.values[column * 4 + index];
			}
		}
	}
	return result;
}

Mat4 translation(float x, float y, float z) {
	Mat4 result = identity();
	result.values[12] = x;
	result.values[13] = y;
	result.values[14] = z;
	return result;
}

Mat4 scaling(float scale) {
	Mat4 result = identity();
	result.values[0] = scale;
	result.values[5] = scale;
	result.values[10] = scale;
	return result;
}

Mat4 rotationX(float angle) {
	Mat4 result = identity();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result.values[5] = cosine;
	result.values[6] = sine;
	result.values[9] = -sine;
	result.values[10] = cosine;
	return result;
}

Mat4 rotationY(float angle) {
	Mat4 result = identity();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result.values[0] = cosine;
	result.values[2] = -sine;
	result.values[8] = sine;
	result.values[10] = cosine;
	return result;
}

Mat4 rotationZ(float angle) {
	Mat4 result = identity();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result.values[0] = cosine;
	result.values[1] = sine;
	result.values[4] = -sine;
	result.values[5] = cosine;
	return result;
}

Mat4 perspective(float aspect_ratio, float fov, float near_plane, float far_plane) {
	const float focal_length = 1.0f / std::tan(fov * 0.5f);

	Mat4 result{};
	result.values[0] = focal_length / aspect_ratio;
	result.values[5] = -focal_length;
	result.values[10] = far_plane / (near_plane - far_plane);
	result.values[11] = -1.0f;
	result.values[14] = (near_plane * far_plane) / (near_plane - far_plane);
	return result;
}

Mat4 orthographic(float aspect_ratio, float half_height, float near_plane, float far_plane) {
	const float half_width = half_height * aspect_ratio;

	Mat4 result = identity();
	result.values[0] = 1.0f / half_width;
	result.values[5] = -1.0f / half_height;
	result.values[10] = 1.0f / (near_plane - far_plane);
	result.values[14] = near_plane / (near_plane - far_plane);
	return result;
}

#if CGI_LAB4_SHADOWS
Mat4 lightViewProjection(const Vec3& ray) {
	constexpr Vec3 target{0.52f, -0.35f, -0.18f};
	constexpr float light_distance = 9.0f;
	const Vec3 eye{target[0] - ray[0] * light_distance, target[1] - ray[1] * light_distance,
		target[2] - ray[2] * light_distance};
	const Vec3 forward = normalize(subtract(target, eye));
	const Vec3 up_hint = std::abs(forward[1]) > 0.98f ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
	const Vec3 right = normalize(cross(forward, up_hint));
	const Vec3 up = cross(right, forward);
	const Mat4 view{{
		right[0], up[0], -forward[0], 0.0f,
		right[1], up[1], -forward[1], 0.0f,
		right[2], up[2], -forward[2], 0.0f,
		-dot(right, eye), -dot(up, eye), dot(forward, eye), 1.0f,
	}};
	return multiply(orthographic(1.0f, shadow_settings.half_extent, 0.1f, 19.0f), view);
}
#endif

void bindBuffer(Binding binding, VkDescriptorType type, const Buffer& buffer) {
	const VkDescriptorBufferInfo info{buffer.handle, 0, buffer.size};
	const VkWriteDescriptorSet write{
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = scene_set,
		.dstBinding = binding,
		.descriptorCount = 1,
		.descriptorType = type,
		.pBufferInfo = &info,
	};
	vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

bool createDescriptors(const VkPhysicalDeviceLimits& limits) {
	const auto& context = graphics::internal::context;
#if CGI_LOCAL_LIGHTS
	max_storage_range = limits.maxStorageBufferRange;
#endif

	const VkDeviceSize alignment = limits.minUniformBufferOffsetAlignment;
	model_stride = (sizeof(ModelUniform) + alignment - 1) / alignment * alignment;
	const VkDeviceSize last_offset = (std::size(objects) - 1) * model_stride;
	if (sizeof(ModelUniform) > limits.maxUniformBufferRange ||
		last_offset > std::numeric_limits<uint32_t>::max()) {
		std::cerr << "Model UBO exceeds Vulkan range or dynamic offset limits\n";
		return false;
	}

	const VkShaderStageFlags both_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
#if CGI_LAB4_SHADOWS
	const VkDescriptorImageInfo shadow_image = shadow_map.descriptor();
#endif
	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{scene_binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, both_stages},
#if CGI_LOCAL_LIGHTS
		{point_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
		{spot_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
#endif


#if CGI_LAB4_SHADOWS
		{shadow_binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
			&shadow_image.sampler},
#endif
	};
	const VkDescriptorSetLayoutBinding model_bindings[] = {
		{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both_stages},
#if !CGI_LAB2_LIGHTING_ONLY
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
#endif
	};
	const VkDescriptorSetLayoutCreateInfo scene_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = std::size(scene_bindings),
		.pBindings = scene_bindings,
	};
	const VkDescriptorSetLayoutCreateInfo model_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = std::size(model_bindings),
		.pBindings = model_bindings,
	};
#if CGI_LAB2_LIGHTING_ONLY
	constexpr uint32_t material_set_count = 1;
#else
	constexpr uint32_t material_set_count = std::size(textures);
#endif
	const VkDescriptorPoolSize pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
#if CGI_LOCAL_LIGHTS
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
#endif

		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, material_set_count},
#if !CGI_LAB2_LIGHTING_ONLY
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, material_set_count + CGI_LAB4_SHADOWS},
#endif
	};
	const VkDescriptorPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1 + material_set_count,
		.poolSizeCount = std::size(pool_sizes),
		.pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorSetLayout(context.device, &scene_info, nullptr, &scene_layout) != VK_SUCCESS ||
		vkCreateDescriptorSetLayout(context.device, &model_info, nullptr, &model_layout) != VK_SUCCESS ||
		vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create scene/model descriptor layouts or pool\n";
		return false;
	}
	VkDescriptorSetAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &scene_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &allocate_info, &scene_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate lighting descriptor set\n";
		return false;
	}
	if (!createBuffer(sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_uniform) ||
		!createBuffer(last_offset + sizeof(ModelUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, model_uniform)
#if CGI_LOCAL_LIGHTS
		||
		!createBuffer(initial_light_capacity * sizeof(PointGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_storage) ||
		!createBuffer(initial_light_capacity * sizeof(SpotGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_storage)
#endif
	) {
		return false;
	}
	bindBuffer(scene_binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_uniform);
#if CGI_LOCAL_LIGHTS
	bindBuffer(point_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, point_storage);
	bindBuffer(spot_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spot_storage);
#endif


#if CGI_LAB4_SHADOWS
	const VkWriteDescriptorSet shadow_write{
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = scene_set,
		.dstBinding = shadow_binding,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &shadow_image,
	};
	vkUpdateDescriptorSets(context.device, 1, &shadow_write, 0, nullptr);
#endif

	const VkDescriptorBufferInfo model_buffer_info{model_uniform.handle, 0, sizeof(ModelUniform)};
	allocate_info.pSetLayouts = &model_layout;
	auto allocate_material_set = [&](VkDescriptorSet& set, const VkDescriptorImageInfo* image_info) {
		if (vkAllocateDescriptorSets(context.device, &allocate_info, &set) != VK_SUCCESS) {
			std::cerr << "Failed to allocate material descriptor set\n";
			return false;
		}
		const VkWriteDescriptorSet writes[] = {
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = set,
				.dstBinding = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.pBufferInfo = &model_buffer_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = set,
				.dstBinding = 1,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = image_info,
			},
		};
		vkUpdateDescriptorSets(context.device, image_info ? 2 : 1, writes, 0, nullptr);
		return true;
	};
#if CGI_LAB2_LIGHTING_ONLY
	return allocate_material_set(solid_material_set, nullptr);
#else
	for (auto& texture : textures) {
		const VkDescriptorImageInfo image_info{albedo_sampler, texture.gpu.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		if (!allocate_material_set(texture.set, &image_info)) {
			return false;
		}
	}
	return true;
#endif
}

#if CGI_LOCAL_LIGHTS
template <typename Light>
bool uploadLights(const std::vector<Light>& lights, Binding binding, Buffer& buffer) {
	constexpr VkDeviceSize entry_size = sizeof(decltype(gpuLight(Light{})));
	const VkDeviceSize size = lights.size() * entry_size;
	if (size > buffer.size) {
		const VkDeviceSize capacity = std::max(VkDeviceSize(lights.size()),
			std::min(2 * (buffer.size / entry_size), max_storage_range / entry_size));
		Buffer replacement;
		if (!createBuffer(capacity * entry_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, replacement)) {
			return false;
		}
		bindBuffer(binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, replacement);
		destroyBuffer(buffer);
		buffer = replacement;
	}
	auto* destination = static_cast<std::byte*>(buffer.mapped);
	for (const auto& light : lights) {
		const auto entry = gpuLight(light);
		std::memcpy(destination, &entry, sizeof(entry));
		destination += sizeof(entry);
	}
	return size == 0 || flushBuffer(buffer, size);
}
#endif

VkShaderModule loadShader(const char* path) {
	auto& context = graphics::internal::context;
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const std::streamsize size = file.tellg();
	if (size <= 0 || size % static_cast<std::streamsize>(sizeof(uint32_t)) != 0) {
		std::cerr << "Invalid SPIR-V shader file: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(code.data()), size)) {
		std::cerr << "Failed to read shader file: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo shader_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = static_cast<size_t>(size),
		.pCode = code.data(),
	};
	VkShaderModule shader = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &shader_info, nullptr, &shader) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module: " << path << '\n';
		return VK_NULL_HANDLE;
	}
	return shader;
}

bool createCubePipeline() {
	auto& context = graphics::internal::context;
	VkShaderModule vertex_shader = loadShader(CUBE_SHADER_DIR "/cube.vert.spv");
	VkShaderModule fragment_shader = loadShader(CUBE_SHADER_DIR "/cube.frag.spv");
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		if (vertex_shader != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		}
		if (fragment_shader != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		}
		return false;
	}

	const VkDescriptorSetLayout layouts[] = {scene_layout, model_layout};
#if CGI_LAB3_EXTRAS
	const VkPushConstantRange sampling_range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Sampling)};
#endif
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = std::size(layouts),
		.pSetLayouts = layouts,
#if CGI_LAB3_EXTRAS
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &sampling_range,
#endif
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
							   &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create cube pipeline layout\n";
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		return false;
	}

	const VkFormat surface_format = context.swapchain_format;
	const VkBool32 encode_srgb = surface_format == VK_FORMAT_B8G8R8A8_UNORM ||
		surface_format == VK_FORMAT_R8G8B8A8_UNORM ||
		surface_format == VK_FORMAT_A8B8G8R8_UNORM_PACK32;
	const VkSpecializationMapEntry encode_entry{0, 0, sizeof(encode_srgb)};
	const VkSpecializationInfo fragment_options{1, &encode_entry, sizeof(encode_srgb), &encode_srgb};
	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
			.pSpecializationInfo = &fragment_options,
		},
	};
	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
		{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
#if !CGI_LAB2_LIGHTING_ONLY
		{2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
#endif
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = std::size(vertex_attributes),
		.pVertexAttributeDescriptions = vertex_attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendAttachmentState color_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
						  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_attachment,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};
	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = shader_stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
													  &pipeline_info, nullptr, &graphics_pipeline);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create cube graphics pipeline (VkResult "
				  << result << ")\n";
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
		return false;
	}
#if CGI_LAB4_SHADOWS
	const VkShaderModule shadow_shader = loadShader(CUBE_SHADER_DIR "/shadow.vert.spv");
	if (shadow_shader == VK_NULL_HANDLE) {
		return false;
	}
	const bool shadow_ready = shadow_map.createPipeline(shadow_shader, pipeline_layout,
		vertex_binding, vertex_attributes[0]);
	vkDestroyShaderModule(context.device, shadow_shader, nullptr);
	return shadow_ready;
#else
	return true;
#endif
}

MeshRange addCube(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	const auto first_index = static_cast<uint32_t>(indices.size());
	constexpr size_t face_count = 6;
	for (size_t face = 0; face < face_count; ++face) {
		const size_t axis = face / 2;
		const size_t u = (axis + 1) % 3;
		const size_t v = (axis + 2) % 3;
		const bool positive = face % 2 == 0;
		Vec3 corners[4]{};
		for (size_t i = 0; i < 4; ++i) {
			corners[i][axis] = positive ? 0.5f : -0.5f;
			corners[i][u] = (i == 1 || i == 2) ? 0.5f : -0.5f;
			corners[i][v] = (i >= 2) ? 0.5f : -0.5f;
		}
		if (!positive) {
			std::swap(corners[1], corners[3]);
		}
		const Vec3 normal = normalize(cross(subtract(corners[1], corners[0]), subtract(corners[2], corners[0])));
		const Vec3 up = axis == 1 ? Vec3{0, 0, positive ? -1.0f : 1.0f} : Vec3{0, 1, 0};
		const Vec3 right = cross(up, normal);
		const auto base = static_cast<uint16_t>(vertices.size());
		for (const auto& corner : corners) {
			vertices.push_back({corner, normal, {0.5f + dot(corner, right), 0.5f - dot(corner, up)}});
		}
		constexpr uint16_t quad_indices[] = {0, 1, 2, 0, 2, 3};
		for (const uint16_t index : quad_indices) {
			indices.push_back(static_cast<uint16_t>(base + index));
		}
	}
	return {first_index, face_count * 6};
}

#if !CGI_LAB2_LIGHTING_ONLY
MeshRange addSphere(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	const auto first_index = static_cast<uint32_t>(indices.size());
	const auto base_vertex = static_cast<uint16_t>(vertices.size());
	constexpr int slices = 32;
	constexpr int stacks = 24;
	constexpr int row = slices + 1;
	constexpr float pi = std::numbers::pi_v<float>;
	for (int y = 0; y <= stacks; ++y) {
		const float v = static_cast<float>(y) / stacks;
		const float latitude = pi * v;
		const float radius = (y == 0 || y == stacks) ? 0.0f : std::sin(latitude);
		for (int x = 0; x <= slices; ++x) {
			const float u = static_cast<float>(x) / slices;
			const float longitude = x == slices ? 0.0f : 2.0f * pi * u;
			const Vec3 n{radius * std::sin(longitude), std::cos(latitude), radius * std::cos(longitude)};
			vertices.push_back({{0.5f * n[0], 0.5f * n[1], 0.5f * n[2]}, n, {u, v}});
		}
	}
	for (int y = 0; y < stacks; ++y) {
		for (int x = 0; x < slices; ++x) {
			const auto a = static_cast<uint16_t>(base_vertex + y * row + x);
			const auto b = static_cast<uint16_t>(a + 1);
			const auto c = static_cast<uint16_t>(a + row);
			const auto d = static_cast<uint16_t>(c + 1);
			if (y > 0) {
				indices.insert(indices.end(), {a, c, b});
			}
			if (y + 1 < stacks) {
				indices.insert(indices.end(), {b, c, d});
			}
		}
	}
	return {first_index, static_cast<uint32_t>(indices.size()) - first_index};
}
#endif

#if CGI_LAB4_SHADOWS
MeshRange addFloor(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	const auto first_index = static_cast<uint32_t>(indices.size());
	const auto first_vertex = static_cast<uint16_t>(vertices.size());
	constexpr float half_size = 3.15f;
	constexpr float tiles = 4.0f;
	constexpr Vec3 normal{0.0f, 1.0f, 0.0f};
	vertices.insert(vertices.end(), {
		{{-half_size, 0.0f,  half_size}, normal, {0.0f, tiles}},
		{{ half_size, 0.0f,  half_size}, normal, {tiles, tiles}},
		{{ half_size, 0.0f, -half_size}, normal, {tiles, 0.0f}},
		{{-half_size, 0.0f, -half_size}, normal, {0.0f, 0.0f}},
	});
	for (const uint16_t index : {0, 1, 2, 0, 2, 3}) {
		indices.push_back(static_cast<uint16_t>(first_vertex + index));
	}
	return {first_index, 6};
}
#endif

bool uploadAssets([[maybe_unused]] const VkPhysicalDeviceLimits& limits) {
	std::vector<Vertex> vertices;
	std::vector<uint16_t> indices;
	objects[0].mesh = addCube(vertices, indices);
#if !CGI_LAB2_LIGHTING_ONLY
	objects[1].mesh = addSphere(vertices, indices);
#endif
#if CGI_LAB4_SHADOWS
	objects[2].mesh = addFloor(vertices, indices);
#endif
	Batch batch;
	if (!batch.begin() ||
		!batch.uploadGeometry(vertices.data(), vertices.size() * sizeof(Vertex),
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT, vertex_buffer) ||
		!batch.uploadGeometry(indices.data(), indices.size() * sizeof(uint16_t),
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_ACCESS_INDEX_READ_BIT, index_buffer)) {
		return false;
	}
#if !CGI_LAB2_LIGHTING_ONLY
	for (auto& texture : textures) {
		if (!batch.uploadPng(texture.path, limits.maxImageDimension2D, texture.gpu)) {
			return false;
		}
	}
#endif
	return batch.finish();
}

#if !CGI_LAB2_LIGHTING_ONLY
bool createAlbedoSampler() {
	const VkSamplerCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.compareEnable = VK_FALSE,
	};
	const auto device = graphics::internal::context.device;
	if (vkCreateSampler(device, &info, nullptr, &albedo_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create albedo sampler\n";
		return false;
	}
	return true;
}
#endif

bool uploadModels() {
	for (size_t i = 0; i < std::size(objects); ++i) {
		const auto& transform = objects[i].transform;
		const auto& material = objects[i].material;
		const Mat4 rotation = multiply(rotationZ(transform.rotation[2]),
			multiply(rotationY(transform.rotation[1]), rotationX(transform.rotation[0])));
		const ModelUniform model{
			.model = multiply(translation(transform.position[0], transform.position[1], transform.position[2]),
				multiply(rotation, scaling(transform.scale))),
			.normal_matrix = multiply(rotation, scaling(1.0f / transform.scale)),
			.tint = pack(material.tint),
			.specular_shininess = pack(material.specular, material.shininess),
		};
		auto* slot = static_cast<std::byte*>(model_uniform.mapped) + i * model_stride;
		std::memcpy(slot, &model, sizeof(model));
	}
	return flushBuffer(model_uniform, model_uniform.size);
}

bool uploadScene(const graphics::internal::FrameData& frame) {
	const float aspect = static_cast<float>(frame.extent.width) / static_cast<float>(frame.extent.height);
	const Mat4 projection = camera.perspective
		? perspective(aspect, camera.fov, camera.near_plane, camera.far_plane)
		: orthographic(aspect, camera.ortho_half_height, camera.near_plane, camera.far_plane);
	const Mat4 view = multiply(rotationX(-camera.pitch), multiply(rotationY(-camera.yaw),
		translation(-camera.position[0], -camera.position[1], -camera.position[2])));
	const Vec3 light_ray = forwardDirection(directional.yaw, directional.pitch);
	const SceneUniform scene{
		.view_projection = multiply(projection, view),
		.camera_position = pack(camera.position),
		.camera_forward = pack(forwardDirection(camera.yaw, camera.pitch), camera.perspective ? 0.0f : 1.0f),
		.light_direction = pack(light_ray),
		.light_color_intensity = pack(directional.color, directional.enabled ? directional.intensity : 0.0f),
		.ambient_color_strength = pack(ambient_color, ambient_strength),
#if CGI_LOCAL_LIGHTS
		.light_counts = {static_cast<uint32_t>(point_lights.size()), static_cast<uint32_t>(spot_lights.size()), 0, 0},
#endif


#if CGI_LAB4_SHADOWS
		.light_view_projection = lightViewProjection(light_ray),
		.shadows_enabled = shadow_settings.enabled ? 1u : 0u,
#endif
	};
	return
#if CGI_LOCAL_LIGHTS
		uploadLights(point_lights, point_binding, point_storage) &&
		uploadLights(spot_lights, spot_binding, spot_storage) &&
#endif
		writeBuffer(scene_uniform, &scene, sizeof(scene)) &&
		uploadModels();
}

#if CGI_LOCAL_LIGHTS
void editEmitter(PointLight& light) {
	ImGui::DragFloat3("Position", light.position.data(), 0.05f, -20.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::ColorEdit3("Color", light.color.data());
	ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 30.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
}
#endif

void editDirection(float& yaw, float& pitch) {
	ImGui::SliderAngle("Yaw", &yaw, -180.0f, 180.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderAngle("Pitch", &pitch, -89.0f, 89.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
}

#if CGI_LOCAL_LIGHTS
template <typename Light, typename Editor>
void editLights(const char* section, std::vector<Light>& lights, Editor edit) {
	if (!ImGui::CollapsingHeader(section)) {
		return;
	}
	ImGui::PushID(section);
	const bool at_limit = lights.size() >= max_storage_range / sizeof(decltype(gpuLight(Light{})));
	ImGui::BeginDisabled(at_limit);
	if (ImGui::Button("Add light")) {
		lights.emplace_back();
	}
	ImGui::EndDisabled();
	ImGui::SameLine();
	ImGui::Text("%zu active", lights.size());
	ImGui::BeginDisabled(lights.empty());
	ImGui::SameLine();
	if (ImGui::SmallButton("Clear")) {
		lights.clear();
	}
	ImGui::EndDisabled();

	for (size_t i = 0; i < lights.size(); ++i) {
		const bool open = ImGui::TreeNodeEx(reinterpret_cast<void*>(i + 1), 0, "Light %zu", i + 1);
		if (open) {
			edit(lights[i]);
			const bool remove = ImGui::Button("Remove light");
			ImGui::TreePop();
			if (remove) {
				lights.erase(lights.begin() + static_cast<std::ptrdiff_t>(i));
				break;
			}
		}
	}
	ImGui::PopID();
}
#endif

void drawScene(VkCommandBuffer commands, [[maybe_unused]] bool color_pass) {
	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(commands, 0, 1, &vertex_buffer.handle, &vertex_offset);
	vkCmdBindIndexBuffer(commands, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);
	vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		0, 1, &scene_set, 0, nullptr);
	for (size_t i = 0; i < std::size(objects); ++i) {
		const auto& object = objects[i];
		const uint32_t dynamic_offset = static_cast<uint32_t>(i * model_stride);
#if CGI_LAB2_LIGHTING_ONLY
		const VkDescriptorSet model_set = solid_material_set;
#elif CGI_LAB3_EXTRAS
		const VkDescriptorSet model_set = textures[object.texture_index].set;
		if (color_pass) {
			vkCmdPushConstants(commands, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
				0, sizeof(object.sampling), &object.sampling);
		}
#else
		const VkDescriptorSet model_set = textures[0].set;
#endif
		vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
			1, 1, &model_set, 1, &dynamic_offset);
		vkCmdDrawIndexed(commands, object.mesh.index_count, 1, object.mesh.first_index, 0, 0);
	}
}

}

bool initialize() {
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
	if (!uploadAssets(properties.limits) ||
#if !CGI_LAB2_LIGHTING_ONLY
		!createAlbedoSampler() ||
#endif
#if CGI_LAB4_SHADOWS
		!shadow_map.createImage() ||
#endif
		!createDescriptors(properties.limits) ||
		!createCubePipeline()) {
		shutdown();
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	if (context.device == VK_NULL_HANDLE) {
		return;
	}
	const VkResult idle_result = vkQueueWaitIdle(context.graphics_queue);
	if (idle_result != VK_SUCCESS) {
		std::cerr << "Failed to wait for graphics queue during application shutdown (VkResult "
				  << idle_result << ")\n";
	}
	if (graphics_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
		graphics_pipeline = VK_NULL_HANDLE;
	}
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	descriptor_pool = VK_NULL_HANDLE;
	scene_set = VK_NULL_HANDLE;
	vkDestroyDescriptorSetLayout(context.device, model_layout, nullptr);
	model_layout = VK_NULL_HANDLE;
	vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
	scene_layout = VK_NULL_HANDLE;
#if CGI_LAB4_SHADOWS
	shadow_map.destroy();
#endif
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	pipeline_layout = VK_NULL_HANDLE;
#if CGI_LAB2_LIGHTING_ONLY
	solid_material_set = VK_NULL_HANDLE;
#else
	vkDestroySampler(context.device, albedo_sampler, nullptr);
	albedo_sampler = VK_NULL_HANDLE;
	for (auto& texture : textures) {
		destroyTexture(texture.gpu);
		texture.set = VK_NULL_HANDLE;
	}
#endif
#if CGI_LOCAL_LIGHTS
	destroyBuffer(spot_storage);
	destroyBuffer(point_storage);
#endif

	destroyBuffer(model_uniform);
	destroyBuffer(scene_uniform);
	destroyBuffer(index_buffer);
	destroyBuffer(vertex_buffer);
}

void update(double time) {
	for (auto& object : objects) {
		if (object.transform.auto_rotate) {
			object.transform.rotation[1] = static_cast<float>(time) * 0.55f;
		}
	}

	ImGui::SetNextWindowPos({12.0f, 12.0f}, ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize({355.0f, 640.0f}, ImGuiCond_FirstUseEver);
#if CGI_LAB4_SHADOWS
	constexpr char panel_title[] = "Lab 4 | Shadow mapping";
#elif CGI_LAB2_LIGHTING_ONLY
	constexpr char panel_title[] = "Lab 2 | Camera and lighting";
#else
	constexpr char panel_title[] = "Lab 3 | Texture mapping";
#endif
	if (ImGui::Begin(panel_title)) {
		ImGui::TextUnformatted("Variant 12: Cube");
#if CGI_LAB4_SHADOWS
		if (ImGui::CollapsingHeader("Sun shadow", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::Checkbox("Apply shadow", &shadow_settings.enabled);
			constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
			ImGui::SliderFloat("Half extent", &shadow_settings.half_extent, 1.0f, 9.0f, "%.2f", clamp);
			ImGui::SetItemTooltip("Half width of the square covered by the sun's orthographic projection.");
			ImGui::SliderFloat("Constant bias", &shadow_settings.constant_bias, 0.0f, 24.0f, "%.2f", clamp);
			ImGui::SliderFloat("Slope bias", &shadow_settings.slope_bias, 0.0f, 8.0f, "%.2f", clamp);
			if (ImGui::Button("Reset shadow settings")) {
				shadow_settings = {};
			}
		}
#endif
#if CGI_LAB2_LIGHTING_ONLY
		auto& object = objects[0];
#else
		if (ImGui::BeginCombo("Object", objects[selected_object].name)) {
			for (int i = 0; i < static_cast<int>(std::size(objects)); ++i) {
				if (ImGui::Selectable(objects[i].name, i == selected_object)) {
					selected_object = i;
				}
			}
			ImGui::EndCombo();
		}
		auto& object = objects[selected_object];
		if (ImGui::CollapsingHeader("Texture", ImGuiTreeNodeFlags_DefaultOpen)) {
#if CGI_LAB3_EXTRAS
			if (ImGui::BeginCombo("Albedo texture", textures[object.texture_index].label)) {
				for (int i = 0; i < static_cast<int>(std::size(textures)); ++i) {
					if (ImGui::Selectable(textures[i].label, object.texture_index == i)) {
						object.texture_index = i;
					}
				}
				ImGui::EndCombo();
			}
			bool triplanar = object.sampling.mode != 0;
			if (ImGui::Checkbox("Triplanar mapping", &triplanar)) {
				object.sampling.mode = triplanar ? 1 : 0;
			}
			if (triplanar) {
				constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
				ImGui::SliderFloat("Tiling", &object.sampling.scale, 0.5f, 8.0f, "%.2f", clamp);
				ImGui::SliderFloat("Blend sharpness", &object.sampling.sharpness, 1.0f, 12.0f, "%.2f", clamp);
			}
#else
			ImGui::Text("Albedo texture: %s (UV)", textures[0].label);
#endif
		}
#endif
		if (ImGui::CollapsingHeader("Camera", CGI_LAB4_SHADOWS ? 0 : ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::DragFloat3("Camera position", camera.position.data(), 0.05f, -20.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			editDirection(camera.yaw, camera.pitch);
			if (ImGui::RadioButton("Perspective", camera.perspective)) camera.perspective = true;
			ImGui::SameLine();
			if (ImGui::RadioButton("Orthographic", !camera.perspective)) camera.perspective = false;
			if (camera.perspective) {
				ImGui::SliderAngle("Vertical FOV", &camera.fov, 15.0f, 120.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
			} else {
				ImGui::SliderFloat("Half height", &camera.ortho_half_height, 0.25f, 10.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			}
			constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
			ImGui::DragFloat("Near plane", &camera.near_plane, 0.01f, 0.01f, std::min(5.0f, camera.far_plane - 0.1f), "%.2f", clamp);
			ImGui::DragFloat("Far plane", &camera.far_plane, 0.5f, camera.near_plane + 0.1f, 500.0f, "%.2f", clamp);
			if (ImGui::Button("Reset camera")) camera = {};
		}
		if (ImGui::CollapsingHeader("Object transform")) {
			auto& transform = object.transform;
			ImGui::Text("%u triangles", object.mesh.index_count / 3);
			ImGui::Checkbox("Auto rotate", &transform.auto_rotate);
			ImGui::SliderAngle("Rotation X", &transform.rotation[0]);
			ImGui::SliderAngle("Rotation Y", &transform.rotation[1]);
			ImGui::SliderAngle("Rotation Z", &transform.rotation[2]);
			ImGui::SliderFloat3("Object position", transform.position, -3.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Scale", &transform.scale, 0.25f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		}
		if (ImGui::CollapsingHeader("Material")) {
			auto& material = object.material;
			ImGui::ColorEdit3(CGI_LAB2_LIGHTING_ONLY ? "Albedo" : "Albedo tint", material.tint.data());
			ImGui::ColorEdit3("Specular color", material.specular.data());
			ImGui::SliderFloat("Shininess", &material.shininess, 1.0f, 256.0f, "%.0f",
				ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
		}
		if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::PushID("Sun");
			ImGui::Checkbox("Enabled", &directional.enabled);
			editDirection(directional.yaw, directional.pitch);
			ImGui::ColorEdit3("Color", directional.color.data());
			ImGui::SliderFloat("Intensity", &directional.intensity, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::PopID();
		}
		if (ImGui::CollapsingHeader("Ambient light")) {
			ImGui::ColorEdit3("Ambient color", ambient_color.data());
			ImGui::SliderFloat("Ambient strength", &ambient_strength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		}
#if CGI_LOCAL_LIGHTS
		editLights("Point lights", point_lights, editEmitter);
		editLights("Spot lights", spot_lights, [](SpotLight& light) {
			editEmitter(light.emitter);
			editDirection(light.yaw, light.pitch);
			constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
			ImGui::SliderFloat("Inner angle", &light.inner_angle, 0.0f, light.outer_angle - 1.0f, "%.1f deg", clamp);
			ImGui::SliderFloat("Outer angle", &light.outer_angle, light.inner_angle + 1.0f, 89.0f, "%.1f deg", clamp);
		});
#endif

	}
	ImGui::End();
}

bool render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE || graphics_pipeline == VK_NULL_HANDLE) {
		return false;
	}

	const VkResult reset_result = vkResetCommandBuffer(fd.command_buffer, 0);
	if (reset_result != VK_SUCCESS) {
		std::cerr << "Failed to reset frame command buffer (VkResult "
				  << reset_result << ")\n";
		return false;
	}
	if (!uploadScene(fd)) {
		return false;
	}
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	const VkResult begin_result = vkBeginCommandBuffer(fd.command_buffer, &begin_info);
	if (begin_result != VK_SUCCESS) {
		std::cerr << "Failed to begin frame command buffer (VkResult "
				  << begin_result << ")\n";
		return false;
	}

#if CGI_LAB4_SHADOWS
	shadow_map.begin(fd.command_buffer, shadow_settings.constant_bias, shadow_settings.slope_bias);
	drawScene(fd.command_buffer, false);
	shadow_map.end(fd.command_buffer);
#endif

	const VkClearValue clear_values[] = {
		{ .color = { .float32 = {0.055f, 0.07f, 0.11f, 1.0f} } },
		{ .depthStencil = {1.0f, 0} },
	};
	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = fd.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = fd.extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(fd.extent.width),
		.height = static_cast<float>(fd.extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = { .extent = fd.extent };
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	drawScene(fd.command_buffer, true);
	vkCmdEndRenderPass(fd.command_buffer);

	const VkResult end_result = vkEndCommandBuffer(fd.command_buffer);
	if (end_result != VK_SUCCESS) {
		std::cerr << "Failed to end frame command buffer (VkResult "
				  << end_result << ")\n";
		return false;
	}
	return true;
}

}

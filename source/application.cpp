#include "application.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

namespace application {

namespace {

struct Mat4 {
	float values[16]{};
};

struct CubeVertex {
	float position[3];
};

struct Transform {
	float rotation[3]{0.45f, 0.65f, 0.0f};
	float position[3]{0.0f, 0.0f, 0.0f};
	float scale = 1.0f;
	bool perspective = true;
	bool auto_rotate = true;
};

Transform transform;
VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;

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

Mat4 perspective(float aspect_ratio) {
	constexpr float near_plane = 0.1f;
	constexpr float far_plane = 100.0f;
	constexpr float fov = 0.78539816339f;
	const float focal_length = 1.0f / std::tan(fov * 0.5f);

	Mat4 result{};
	result.values[0] = focal_length / aspect_ratio;
	result.values[5] = -focal_length;
	result.values[10] = far_plane / (near_plane - far_plane);
	result.values[11] = -1.0f;
	result.values[14] = (near_plane * far_plane) / (near_plane - far_plane);
	return result;
}

Mat4 orthographic(float aspect_ratio) {
	constexpr float half_height = 1.8f;
	constexpr float near_plane = 0.1f;
	constexpr float far_plane = 100.0f;
	const float half_width = half_height * aspect_ratio;

	Mat4 result = identity();
	result.values[0] = 1.0f / half_width;
	result.values[5] = -1.0f / half_height;
	result.values[10] = 1.0f / (near_plane - far_plane);
	result.values[14] = near_plane / (near_plane - far_plane);
	return result;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
				  VkBuffer& buffer, VmaAllocation& allocation) {
	auto& context = graphics::internal::context;
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
						&buffer, &allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create cube buffer\n";
		return false;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(context.allocator, allocation, &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map cube buffer memory\n";
		vmaDestroyBuffer(context.allocator, buffer, allocation);
		buffer = VK_NULL_HANDLE;
		allocation = VK_NULL_HANDLE;
		return false;
	}
	std::memcpy(mapped, data, static_cast<size_t>(size));
	const VkResult flush_result = vmaFlushAllocation(context.allocator, allocation, 0, size);
	vmaUnmapMemory(context.allocator, allocation);
	if (flush_result != VK_SUCCESS) {
		std::cerr << "Failed to flush cube buffer memory\n";
		vmaDestroyBuffer(context.allocator, buffer, allocation);
		buffer = VK_NULL_HANDLE;
		allocation = VK_NULL_HANDLE;
		return false;
	}
	return true;
}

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

	const VkPushConstantRange push_constant = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		.offset = 0,
		.size = sizeof(Mat4),
	};
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constant,
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
							   &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create cube pipeline layout\n";
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		return false;
	}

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
		},
	};
	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(CubeVertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription vertex_attribute = {
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(CubeVertex, position),
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &vertex_attribute,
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
	return true;
}

}

bool initialize() {
	constexpr std::array<CubeVertex, 8> vertices = {{
		{{-0.5f, -0.5f, -0.5f}},
		{{ 0.5f, -0.5f, -0.5f}},
		{{ 0.5f,  0.5f, -0.5f}},
		{{-0.5f,  0.5f, -0.5f}},
		{{-0.5f, -0.5f,  0.5f}},
		{{ 0.5f, -0.5f,  0.5f}},
		{{ 0.5f,  0.5f,  0.5f}},
		{{-0.5f,  0.5f,  0.5f}},
	}};
	constexpr std::array<uint16_t, 36> indices = {
		0, 3, 2, 0, 2, 1,
		4, 5, 6, 4, 6, 7,
		0, 4, 7, 0, 7, 3,
		1, 2, 6, 1, 6, 5,
		0, 1, 5, 0, 5, 4,
		3, 7, 6, 3, 6, 2,
	};

	if (!createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
					  vertices.data(), vertex_buffer, vertex_allocation) ||
		!createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
					  indices.data(), index_buffer, index_allocation) ||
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
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}
	if (vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
		vertex_buffer = VK_NULL_HANDLE;
		vertex_allocation = VK_NULL_HANDLE;
	}
	if (index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
		index_buffer = VK_NULL_HANDLE;
		index_allocation = VK_NULL_HANDLE;
	}
}

void update(double time) {
	if (transform.auto_rotate) {
		transform.rotation[1] = static_cast<float>(time) * 0.55f;
	}

	ImGui::Begin("Cube controls");
	ImGui::TextUnformatted("Indexed hexahedron: 8 vertices, 12 triangles");
	ImGui::Separator();
	int projection_mode = transform.perspective ? 0 : 1;
	ImGui::RadioButton("Perspective", &projection_mode, 0);
	ImGui::SameLine();
	ImGui::RadioButton("Orthographic", &projection_mode, 1);
	transform.perspective = projection_mode == 0;
	ImGui::Checkbox("Auto rotate", &transform.auto_rotate);
	ImGui::SliderAngle("Rotation X", &transform.rotation[0]);
	ImGui::SliderAngle("Rotation Y", &transform.rotation[1]);
	ImGui::SliderAngle("Rotation Z", &transform.rotation[2]);
	ImGui::SliderFloat3("Position", transform.position, -1.5f, 1.5f);
	ImGui::SliderFloat("Scale", &transform.scale, 0.25f, 2.0f);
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

	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &vertex_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);

	const float aspect_ratio = static_cast<float>(fd.extent.width) /
							   static_cast<float>(fd.extent.height);
	const Mat4 projection = transform.perspective
		? perspective(aspect_ratio)
		: orthographic(aspect_ratio);
	const Mat4 view = translation(0.0f, 0.0f, -3.0f);
	const Mat4 model = multiply(
		translation(transform.position[0], transform.position[1], transform.position[2]),
		multiply(rotationZ(transform.rotation[2]),
				 multiply(rotationY(transform.rotation[1]),
						  multiply(rotationX(transform.rotation[0]), scaling(transform.scale)))));
	const Mat4 mvp = multiply(projection, multiply(view, model));
	vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
					   0, sizeof(mvp), mvp.values);
	vkCmdDrawIndexed(fd.command_buffer, 36, 1, 0, 0, 0);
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
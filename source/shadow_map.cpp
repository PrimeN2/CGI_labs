#include "shadow_map.hpp"

#include <iostream>

#include "graphics_internal.hpp"

namespace graphics {
namespace {

using internal::context;
constexpr VkImageUsageFlags depth_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr VkImageSubresourceRange depth_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
constexpr VkImageLayout attachment_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout read_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
constexpr VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

bool check(VkResult result, const char* operation) {
	if (result == VK_SUCCESS) {
		return true;
	}
	std::cerr << operation << " (VkResult " << result << ")\n";
	return false;
}

VkFormat selectFormat(VkExtent2D extent) {
	constexpr VkFormat candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
	for (const auto candidate : candidates) {
		VkImageFormatProperties properties{};
		if (vkGetPhysicalDeviceImageFormatProperties(context.physical_device, candidate, VK_IMAGE_TYPE_2D,
			VK_IMAGE_TILING_OPTIMAL, depth_usage, 0, &properties) == VK_SUCCESS &&
			properties.maxExtent.width >= extent.width && properties.maxExtent.height >= extent.height) {
			return candidate;
		}
	}
	return VK_FORMAT_UNDEFINED;
}

}

bool ShadowMap::createImage() {
	format = selectFormat(extent);
	if (format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No sampleable depth format supports the 2048 x 2048 shadow map\n";
		return false;
	}
	const VkImageCreateInfo image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {extent.width, extent.height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = depth_usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	if (!check(vmaCreateImage(context.allocator, &image_info, &allocation, &depth.image, &depth.allocation, nullptr),
		"Failed to allocate shadow map")) {
		return false;
	}
	const VkImageViewCreateInfo view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = depth.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = depth_range,
	};
	if (!check(vkCreateImageView(context.device, &view_info, nullptr, &depth.view),
		"Failed to create shadow map image view")) {
		return false;
	}
	const VkSamplerCreateInfo sampler_info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	return check(vkCreateSampler(context.device, &sampler_info, nullptr, &sampler),
		"Failed to create shadow comparison sampler");
}

VkDescriptorImageInfo ShadowMap::descriptor() const {
	return {sampler, depth.view, read_layout};
}

bool ShadowMap::createPipeline(VkShaderModule vertex_shader, VkPipelineLayout layout,
	const VkVertexInputBindingDescription& binding, const VkVertexInputAttributeDescription& position) {
	const VkPipelineRenderingCreateInfo rendering{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = format,
	};
	const VkPipelineShaderStageCreateInfo stage{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vertex_shader,
		.pName = "main",
	};
	const VkPipelineVertexInputStateCreateInfo vertices{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &position,
	};
	const VkPipelineInputAssemblyStateCreateInfo assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_test{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
	const VkPipelineDynamicStateCreateInfo dynamic{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 3,
		.pDynamicStates = dynamic_states,
	};
	const VkGraphicsPipelineCreateInfo pipeline_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering,
		.stageCount = 1,
		.pStages = &stage,
		.pVertexInputState = &vertices,
		.pInputAssemblyState = &assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_test,
		.pDynamicState = &dynamic,
		.layout = layout,
		.renderPass = VK_NULL_HANDLE,
	};
	return check(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline),
		"Failed to create depth-only shadow pipeline");
}

void ShadowMap::begin(VkCommandBuffer commands, float constant_bias, float slope_bias) {
	const VkImageMemoryBarrier to_depth{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = has_contents ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT} : 0,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = has_contents ? read_layout : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = attachment_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = depth.image,
		.subresourceRange = depth_range,
	};
	vkCmdPipelineBarrier(commands,
		has_contents ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		depth_stages, 0, 0, nullptr, 0, nullptr, 1, &to_depth);
	const VkRenderingAttachmentInfo attachment{
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = depth.view,
		.imageLayout = attachment_layout,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	const VkRect2D area{.extent = extent};
	const VkRenderingInfo info{
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = area,
		.layerCount = 1,
		.pDepthAttachment = &attachment,
	};
	context.begin_rendering(commands, &info);
	vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	const VkViewport viewport{0, 0, float(extent.width), float(extent.height), 0, 1};
	vkCmdSetViewport(commands, 0, 1, &viewport);
	vkCmdSetScissor(commands, 0, 1, &area);
	vkCmdSetDepthBias(commands, constant_bias, 0.0f, slope_bias);
}

void ShadowMap::end(VkCommandBuffer commands) {
	context.end_rendering(commands);
	const VkImageMemoryBarrier to_read{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = attachment_layout,
		.newLayout = read_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = depth.image,
		.subresourceRange = depth_range,
	};
	vkCmdPipelineBarrier(commands, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &to_read);
	has_contents = true;
}

void ShadowMap::destroy() {
	vkDestroyPipeline(context.device, pipeline, nullptr);
	pipeline = VK_NULL_HANDLE;
	vkDestroySampler(context.device, sampler, nullptr);
	sampler = VK_NULL_HANDLE;
	upload::destroyTexture(depth);
	has_contents = false;
}

}

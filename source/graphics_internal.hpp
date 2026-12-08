#pragma once

#include <cstdint>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

struct GLFWwindow;

namespace graphics::internal {

struct Context {
	VkPhysicalDevice physical_device;
	VkDevice device;

	VmaAllocator allocator;

	VkQueue graphics_queue;
	uint32_t graphics_queue_index;

	VkFormat swapchain_format;
	VkExtent2D swapchain_extent;

	VkRenderPass render_pass;
#if CGI_LAB4_SHADOWS
	PFN_vkCmdBeginRendering begin_rendering;
	PFN_vkCmdEndRendering end_rendering;
#endif
};

struct FrameData {
	VkFramebuffer framebuffer;
	VkCommandBuffer command_buffer;
	VkRenderPass render_pass;
	VkExtent2D extent;
};

extern Context context;

bool initialize(GLFWwindow* const window);
void shutdown();

void resize(uint32_t width, uint32_t height);

FrameData prepare();
bool submitAndPresent();

}

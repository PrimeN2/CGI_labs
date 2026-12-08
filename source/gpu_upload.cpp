#include "gpu_upload.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>

#if !CGI_LAB2_LIGHTING_ONLY
#include <png.h>
#endif

#include "graphics_internal.hpp"

namespace graphics::upload {

namespace {

using internal::context;

bool succeeded(VkResult result, const char* operation) {
	if (result == VK_SUCCESS) {
		return true;
	}
	std::cerr << operation << " (VkResult " << result << ")\n";
	return false;
}

bool allocateBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
	const VmaAllocationCreateInfo& allocation, Buffer& buffer) {
	const VkBufferCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	VmaAllocationInfo memory{};
	if (!succeeded(vmaCreateBuffer(context.allocator, &info, &allocation,
		&buffer.handle, &buffer.allocation, &memory), "Failed to allocate buffer")) {
		return false;
	}
	buffer.mapped = memory.pMappedData;
	buffer.size = size;
	return true;
}

#if !CGI_LAB2_LIGHTING_ONLY
bool readPng(const char* path, uint32_t max_dimension, VkExtent3D& extent, std::vector<uint8_t>& pixels) {
	png_image image{};
	image.version = PNG_IMAGE_VERSION;
	if (!png_image_begin_read_from_file(&image, path)) {
		std::cerr << "Failed to read PNG " << path << ": " << image.message << '\n';
		png_image_free(&image);
		return false;
	}
	if (image.width > max_dimension || image.height > max_dimension) {
		std::cerr << "PNG exceeds maxImageDimension2D: " << path << '\n';
		png_image_free(&image);
		return false;
	}
	image.format = PNG_FORMAT_RGBA;
	extent = {image.width, image.height, 1};
	pixels.resize(PNG_IMAGE_SIZE(image));
	const bool read = png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr) != 0;
	if (!read) {
		std::cerr << "Failed to decode PNG " << path << ": " << image.message << '\n';
	}
	png_image_free(&image);
	return read;
}
#endif

}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer) {
	const VmaAllocationCreateInfo allocation{
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
	};
	return allocateBuffer(size, usage, allocation, buffer);
}

bool flushBuffer(const Buffer& buffer, VkDeviceSize size) {
	return succeeded(vmaFlushAllocation(context.allocator, buffer.allocation, 0, size),
		"Failed to flush buffer");
}

bool writeBuffer(const Buffer& buffer, const void* data, size_t size) {
	std::memcpy(buffer.mapped, data, size);
	return flushBuffer(buffer, size);
}

void destroyBuffer(Buffer& buffer) {
	vmaDestroyBuffer(context.allocator, buffer.handle, buffer.allocation);
	buffer = {};
}

void destroyTexture(Texture& texture) {
	vkDestroyImageView(context.device, texture.view, nullptr);
	vmaDestroyImage(context.allocator, texture.image, texture.allocation);
	texture = {};
}

Batch::~Batch() {
	vkDestroyCommandPool(context.device, pool, nullptr);
	for (auto& buffer : staging) {
		destroyBuffer(buffer);
	}
}

bool Batch::begin() {
	const VkCommandPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	if (!succeeded(vkCreateCommandPool(context.device, &pool_info, nullptr, &pool),
		"Failed to create upload command pool")) {
		return false;
	}
	const VkCommandBufferAllocateInfo allocation{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	if (!succeeded(vkAllocateCommandBuffers(context.device, &allocation, &commands),
		"Failed to allocate upload commands")) {
		return false;
	}
	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	return succeeded(vkBeginCommandBuffer(commands, &begin), "Failed to begin upload commands");
}

VkBuffer Batch::stage(const void* data, size_t size) {
	auto& buffer = staging.emplace_back();
	if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, buffer) ||
		!writeBuffer(buffer, data, size)) {
		return VK_NULL_HANDLE;
	}
	return buffer.handle;
}

bool Batch::uploadGeometry(const void* data, size_t size, VkBufferUsageFlags usage,
	VkAccessFlags input_access, Buffer& destination) {
	const VkBuffer source = stage(data, size);
	const VmaAllocationCreateInfo allocation{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	if (source == VK_NULL_HANDLE ||
		!allocateBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, allocation, destination)) {
		return false;
	}
	const VkBufferCopy copy{0, 0, size};
	vkCmdCopyBuffer(commands, source, destination.handle, 1, &copy);
	const VkBufferMemoryBarrier ready{
		.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = input_access,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.buffer = destination.handle,
		.size = size,
	};
	vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
		0, 0, nullptr, 1, &ready, 0, nullptr);
	return true;
}

#if !CGI_LAB2_LIGHTING_ONLY
bool Batch::uploadPng(const char* path, uint32_t max_dimension, Texture& destination) {
	constexpr VkFormat albedo_format = VK_FORMAT_R8G8B8A8_SRGB;
	VkExtent3D extent{};
	std::vector<uint8_t> pixels;
	if (!readPng(path, max_dimension, extent, pixels)) {
		return false;
	}
	const VkBuffer source = stage(pixels.data(), pixels.size());
	if (source == VK_NULL_HANDLE) {
		return false;
	}
	const VkImageCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = albedo_format,
		.extent = extent,
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	if (!succeeded(vmaCreateImage(context.allocator, &info, &allocation,
		&destination.image, &destination.allocation, nullptr), "Failed to allocate albedo image")) {
		return false;
	}
	const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	VkImageMemoryBarrier transition{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = destination.image,
		.subresourceRange = range,
	};
	vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &transition);
	const VkBufferImageCopy copy{
		.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.imageExtent = extent,
	};
	vkCmdCopyBufferToImage(commands, source, destination.image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
	transition.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	transition.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	transition.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	transition.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &transition);
	const VkImageViewCreateInfo view{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = destination.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = albedo_format,
		.subresourceRange = range,
	};
	return succeeded(vkCreateImageView(context.device, &view, nullptr, &destination.view),
		"Failed to create albedo image view");
}
#endif

bool Batch::finish() {
	if (!succeeded(vkEndCommandBuffer(commands), "Failed to end upload commands")) {
		return false;
	}
	const VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VkFence fence = VK_NULL_HANDLE;
	if (!succeeded(vkCreateFence(context.device, &fence_info, nullptr, &fence),
		"Failed to create upload fence")) {
		return false;
	}
	const VkSubmitInfo submit{
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &commands,
	};
	const bool ok = succeeded(vkQueueSubmit(context.graphics_queue, 1, &submit, fence),
		"Failed to submit upload") &&
		succeeded(vkWaitForFences(context.device, 1, &fence, VK_TRUE, UINT64_MAX),
			"Failed to wait for upload");
	vkDestroyFence(context.device, fence, nullptr);
	return ok;
}

}

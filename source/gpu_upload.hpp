#pragma once

#include <cstddef>
#include <vector>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

namespace graphics::upload {

struct Buffer {
	VkBuffer handle = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
	VkDeviceSize size = 0;
};

struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
};

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer);
bool flushBuffer(const Buffer& buffer, VkDeviceSize size);
bool writeBuffer(const Buffer& buffer, const void* data, size_t size);
void destroyBuffer(Buffer& buffer);
void destroyTexture(Texture& texture);

class Batch {
public:
	Batch() = default;
	Batch(const Batch&) = delete;
	Batch& operator=(const Batch&) = delete;
	~Batch();

	bool begin();
	bool uploadGeometry(const void* data, size_t size, VkBufferUsageFlags usage,
		VkAccessFlags input_access, Buffer& destination);
#if !CGI_LAB2_LIGHTING_ONLY
	bool uploadPng(const char* path, uint32_t max_dimension, Texture& destination);
#endif
	bool finish();

private:
	VkBuffer stage(const void* data, size_t size);

	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer commands = VK_NULL_HANDLE;
	std::vector<Buffer> staging;
};

}

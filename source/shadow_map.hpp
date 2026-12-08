#pragma once

#include "gpu_upload.hpp"

namespace graphics {

class ShadowMap {
public:
	bool createImage();
	bool createPipeline(VkShaderModule vertex_shader, VkPipelineLayout layout,
		const VkVertexInputBindingDescription& binding, const VkVertexInputAttributeDescription& position);
	VkDescriptorImageInfo descriptor() const;
	void begin(VkCommandBuffer commands, float constant_bias, float slope_bias);
	void end(VkCommandBuffer commands);
	void destroy();

private:
	static constexpr VkExtent2D extent{2048, 2048};
	upload::Texture depth{};
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkSampler sampler = VK_NULL_HANDLE;
	VkPipeline pipeline = VK_NULL_HANDLE;
	bool has_contents = false;
};

}

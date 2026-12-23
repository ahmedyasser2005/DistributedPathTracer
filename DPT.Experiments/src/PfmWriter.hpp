#pragma once

#include <cstdint>
#include <filesystem>

namespace dpt
{
	class PfmWriter final
	{
	public:
		static void Write(
			const std::filesystem::path& path,
			const float* accumulation,
			uint32_t width,
			uint32_t height
		);
	};

} // namespace dpt

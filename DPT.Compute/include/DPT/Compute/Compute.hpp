#pragma once

#include <cstdint>

namespace dpt
{
	struct RenderPassDesc
	{
		uint32_t seed{ 42u };
		int sampleStart{ 0 };
		int samplesThisPass{ 4 };
		int partitionIndex{ 0 };
		int partitionCount{ 1 };
		int tileSize{ 64 };
	};

	class Compute final
	{
	public:
		Compute( const Compute& ) = delete;
		Compute& operator=( const Compute& ) = delete;
		Compute( Compute&& ) = delete;
		Compute& operator=( Compute&& ) = delete;

		static Compute& Get() noexcept
		{
			static Compute compute{};
			return compute;
		}

		// Initializes the CUDA device/context and allocates the accumulation buffer.
		void Start( uint32_t width, uint32_t height, int deviceIndex = 0 );
		void Shutdown() noexcept;

		// CUDA's active device is thread-local; call once on any worker thread before launching.
		void BindThread() const;

		// Zeroes the GPU accumulation buffer (e.g., before starting a new frame).
		void ResetAccumulation() const;

		// Launches one progressive sampling pass into the internal accumulation buffer.
		void RenderPass( const RenderPassDesc& desc ) const;

		// Blocks until pending CUDA work on the current device completes.
		void Synchronize() const;

		// Copies the RGBA32F accumulation buffer from GPU to host memory.
		void DownloadAccumulation( float* dst, size_t floatCount ) const;

		[[nodiscard]] uint32_t GetWidth() const noexcept { return m_width; }
		[[nodiscard]] uint32_t GetHeight() const noexcept { return m_height; }
		[[nodiscard]] size_t GetPixelCount() const noexcept { return m_pixelCount; }
		[[nodiscard]] size_t GetFloatCount() const noexcept { return m_floatCount; }
		[[nodiscard]] int GetDeviceIndex() const noexcept { return m_deviceIndex; }
		[[nodiscard]] int GetDeviceCount() const noexcept { return m_deviceCount; }

	private:
		Compute() noexcept = default;
		~Compute() noexcept = default;

		float* m_deviceAccumulation{ nullptr };
		size_t m_pixelCount{ 0u };
		size_t m_floatCount{ 0u };
		size_t m_byteCount{ 0u };
		uint32_t m_width{ 0u };
		uint32_t m_height{ 0u };
		int m_deviceIndex{ 0 };
		int m_deviceCount{ 0 };
	};

	inline Compute& g_compute = Compute::Get();

}  // namespace dpt

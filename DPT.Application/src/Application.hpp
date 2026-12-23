#pragma once

#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace dpt
{
	class Application final
	{
	public:
		Application( int& argc, char**& argv, const wchar_t* title, uint32_t width, uint32_t height );
		~Application();
		Application( const Application& ) = delete;
		Application& operator=( const Application& ) = delete;
		Application( Application&& ) = delete;
		Application& operator=( Application&& ) = delete;

		[[nodiscard]] int Run();

	private:
		void Update( const float dt ) noexcept;
		void Render();

		int RunCoordinator();
		int RunWorker();
		void RenderImage();

		void PublishFrame( std::vector<float>& stagingFramebuffer );
		void StopRenderThread() noexcept;

		static constexpr int SamplesPerPixel = 512;
		static constexpr uint32_t RenderSeed = 42u;

		uint32_t m_width{ 0u };
		uint32_t m_height{ 0u };
		std::optional<int> m_exitCode{ std::nullopt };

		// Coordinator-only double buffering & render thread state.
		std::vector<float> m_framebuffer{};
		std::mutex m_frameMutex{};
		std::thread m_renderThread{};
		std::exception_ptr m_renderException{};
		std::atomic<bool> m_hasNewFrame{ false };
		std::atomic<bool> m_stopRequested{ false };
		std::atomic<bool> m_renderDone{ false };
	};

}  // namespace dpt

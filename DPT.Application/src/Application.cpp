#include "pch.hpp"
#include "Application.hpp"
#include "DPT/Distributed/Distributed.hpp"
#include "DPT/Platform/Input.hpp"
#include "DPT/Platform/Window.hpp"
#include "DPT/Graphics/Graphics.hpp"
#include "DPT/Compute/Compute.hpp"

namespace
{
	void ResolveAccumulation(
		const float* accumulation,
		float* outRGBA,
		const std::size_t pixelCount ) noexcept
	{
		for( std::size_t i = 0; i < pixelCount; ++i )
		{
			const std::size_t index = i * 4u;
			const float sampleCount = accumulation[index + 3u];
			const float invSamples = (sampleCount > 0.0f) ? (1.0f / sampleCount) : 0.0f;

			outRGBA[index + 0u] = accumulation[index + 0u] * invSamples;
			outRGBA[index + 1u] = accumulation[index + 1u] * invSamples;
			outRGBA[index + 2u] = accumulation[index + 2u] * invSamples;
			outRGBA[index + 3u] = 1.0f;
		}
	}
}  // namespace

dpt::Application::Application( int& argc, char**& argv, const wchar_t* title, uint32_t width, uint32_t height )
	: m_width{ width }
	, m_height{ height }
{
	assert( (width > 0u) && (height > 0u) && "Invalid application dimensions" );

	LINFO( "Starting Application..." );

	try
	{
		// Start MPI first so only rank 0 opens the window and D3D11 device.
		g_distributed.Start( argc, argv );

		if( g_distributed.IsCoordinator() )
		{
			m_framebuffer.assign( static_cast<std::size_t>(m_width) * m_height * 4u, 0.0f );
			g_window.Start( title, m_width, m_height );
			g_gfx.Start( g_window.GetHandle(), m_width, m_height );
		}

		g_compute.Start( m_width, m_height );
	}
	catch( const std::exception& e )
	{
		LERROR( e.what() );
		OutputDebugStringA( e.what() );

		g_compute.Shutdown();

		if( g_distributed.IsCoordinator() )
		{
			g_gfx.Shutdown();
			g_window.Shutdown();
		}

		g_distributed.Abort( EXIT_FAILURE );

		throw;
	}
	catch( ... )
	{
		LERROR( "Unknown fatal error during Application startup." );

		g_compute.Shutdown();

		if( g_distributed.IsCoordinator() )
		{
			g_gfx.Shutdown();
			g_window.Shutdown();
		}

		g_distributed.Abort( EXIT_FAILURE );

		throw;
	}

	LINFO( "Application started." );
}

dpt::Application::~Application()
{
	LINFO( "Shutting Application..." );

	StopRenderThread();
	g_compute.Shutdown();
	g_distributed.Shutdown();

	if( g_distributed.IsCoordinator() )
	{
		g_gfx.Shutdown();
		g_window.Shutdown();
	}

	LINFO( "Application shut." );
}

int dpt::Application::Run()
{
	try
	{
		return g_distributed.IsCoordinator() ? RunCoordinator() : RunWorker();
	}
	catch( const std::exception& e )
	{
		LERROR( e.what() );
		OutputDebugStringA( e.what() );
		StopRenderThread();
		g_compute.Shutdown();
		g_distributed.Abort( EXIT_FAILURE );
		throw;
	}
	catch( ... )
	{
		LERROR( "Unknown fatal error during Application run." );
		StopRenderThread();
		g_compute.Shutdown();
		g_distributed.Abort( EXIT_FAILURE );
		throw;
	}
}

int dpt::Application::RunCoordinator()
{
	LINFO( "[Coordinator] Distributed rendering started." );

	// Present initial empty framebuffer before spawning the worker.
	g_gfx.UploadFramebuffer( m_framebuffer.data(), m_width );
	g_gfx.Render();

	m_stopRequested.store( false, std::memory_order_release );
	m_renderDone.store( false, std::memory_order_release );
	m_renderException = nullptr;

	Timer renderTimer{};
	Timer frameTimer{};

	m_renderThread = std::thread(
		[this]()
	{
		try
		{
			RenderImage();
		}
		catch( ... )
		{
			m_renderException = std::current_exception();
		}
		m_renderDone.store( true, std::memory_order_release );
	}
	);

	// Single responsive loop for both during and after rendering.
	while( !m_exitCode.has_value() )
	{
		m_exitCode = g_window.ProcessMessages();
		if( m_exitCode.has_value() )
		{
			StopRenderThread();
			break;
		}

		if( m_renderDone.load( std::memory_order_acquire ) && m_renderThread.joinable() )
		{
			m_renderThread.join();
			if( m_renderException )
				std::rethrow_exception( m_renderException );

			LINFO( std::format( "Rendering completed in {:.2f} ms", renderTimer.Peek() * 1000.0f ).c_str() );
		}

		if( g_window.IsMinim() )
		{
			std::this_thread::sleep_for( std::chrono::milliseconds( 16 ) );
			continue;
		}

		const float dt = std::min( frameTimer.Mark(), 0.1f );
		Update( dt );

		if( m_hasNewFrame.exchange( false, std::memory_order_acquire ) )
		{
			std::lock_guard<std::mutex> lock( m_frameMutex );
			g_gfx.UploadFramebuffer( m_framebuffer.data(), m_width );
		}

		Render();
	}

	StopRenderThread();
	if( m_renderException )
		std::rethrow_exception( m_renderException );

	return m_exitCode.value_or( EXIT_SUCCESS );
}

int dpt::Application::RunWorker()
{
	LINFO( std::format( "[Worker] Rank {} rendering assigned tiles.", g_distributed.GetRank() ).c_str() );

	RenderImage();

	LINFO( std::format( "[Worker] Rank {} completed.", g_distributed.GetRank() ).c_str() );
	return EXIT_SUCCESS;
}

void dpt::Application::PublishFrame( std::vector<float>& stagingFramebuffer )
{
	{
		std::lock_guard<std::mutex> lock( m_frameMutex );
		m_framebuffer.swap( stagingFramebuffer );
	}
	m_hasNewFrame.store( true, std::memory_order_release );
}

void dpt::Application::StopRenderThread() noexcept
{
	m_stopRequested.store( true, std::memory_order_release );
	if( m_renderThread.joinable() )
		m_renderThread.join();
}

void dpt::Application::Update( [[maybe_unused]] const float dt ) noexcept
{
	g_input.Reset();
}

void dpt::Application::Render()
{
	g_gfx.Render();
}

void dpt::Application::RenderImage()
{
	constexpr int SamplesPerPass = 32;
	constexpr int TileSize = 64;

	const int worldSize = g_distributed.GetWorldSize();
	const bool isCoordinator = g_distributed.IsCoordinator();

	const std::size_t pixelCount = g_compute.GetPixelCount();
	const std::size_t floatCount = g_compute.GetFloatCount();

	g_compute.BindThread();
	g_compute.ResetAccumulation();

	std::vector<float> localAccumulation( floatCount );
	std::vector<float> globalAccumulation;
	std::vector<float> stagingFramebuffer;
	if( isCoordinator )
	{
		if( worldSize > 1 )
			globalAccumulation.resize( floatCount );
		stagingFramebuffer.resize( floatCount );
	}

	for( int sampleStart = 0; sampleStart < SamplesPerPixel; sampleStart += SamplesPerPass )
	{
		int stopFlag = (isCoordinator && m_stopRequested.load( std::memory_order_acquire )) ? 1 : 0;
		g_distributed.Broadcast( &stopFlag, 1, 0 );
		if( stopFlag != 0 )
		{
			LINFO( std::format( "[Rank {}] Render cancelled.", g_distributed.GetRank() ).c_str() );
			break;
		}

		const int currentBatch =
			(SamplesPerPixel - sampleStart < SamplesPerPass)
			? SamplesPerPixel - sampleStart
			: SamplesPerPass;

		const RenderPassDesc pass{
			.seed = RenderSeed,
			.sampleStart = sampleStart,
			.samplesThisPass = currentBatch,
			.partitionIndex = g_distributed.GetRank(),
			.partitionCount = worldSize,
			.tileSize = TileSize,
		};

		Timer phaseTimer{};

		g_compute.RenderPass( pass );
		g_compute.Synchronize();

		const float cudaMs = phaseTimer.Mark() * 1000.0f;

		g_compute.DownloadAccumulation(
			localAccumulation.data(),
			localAccumulation.size()
		);

		const float downloadMs = phaseTimer.Mark() * 1000.0f;

		if( worldSize > 1 )
		{
			g_distributed.ReduceSum(
				localAccumulation.data(),
				isCoordinator ? globalAccumulation.data() : nullptr,
				static_cast<int>(floatCount),
				0
			);
		}

		const float reduceMs = phaseTimer.Mark() * 1000.0f;

		LINFO(
			std::format(
				"[Rank {}] CUDA: {:.2f} ms | Download: {:.2f} ms | MPI Reduce: {:.2f} ms",
				g_distributed.GetRank(),
				cudaMs,
				downloadMs,
				reduceMs
			).c_str()
		);

		if( isCoordinator )
		{
			const float* resolvedSource = (worldSize > 1) ? globalAccumulation.data() : localAccumulation.data();
			ResolveAccumulation( resolvedSource, stagingFramebuffer.data(), pixelCount );
			PublishFrame( stagingFramebuffer );

			const int accumulatedSamples = sampleStart + currentBatch;
			LINFO( std::format( "Samples: {} / {}", accumulatedSamples, SamplesPerPixel ).c_str() );
		}
	}
}

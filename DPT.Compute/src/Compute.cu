#include "pch.hpp"
#include "DPT/Compute/Common.hpp"
#include "DPT/Compute/Compute.hpp"
#include "Kernels.cuh"

void dpt::Compute::Start( const uint32_t width, const uint32_t height, const int deviceIndex )
{
	assert( (width > 0u) && (height > 0u) && "Invalid compute framebuffer dimensions" );

	if( m_deviceAccumulation != nullptr )
		Shutdown();

	LINFO( "Starting Compute..." );

	CUDA_CHECK( cudaGetDeviceCount( &m_deviceCount ), "cudaGetDeviceCount" );
	if( m_deviceCount == 0 )
		throw std::runtime_error( "No CUDA-capable GPU found." );

	assert( (deviceIndex >= 0) && (deviceIndex < m_deviceCount) && "CUDA device index out of range" );
	m_deviceIndex = (deviceIndex >= 0 && deviceIndex < m_deviceCount) ? deviceIndex : 0;

	CUDA_CHECK( cudaSetDevice( m_deviceIndex ), "cudaSetDevice" );

	cudaDeviceProp properties{};
	CUDA_CHECK( cudaGetDeviceProperties( &properties, m_deviceIndex ), "cudaGetDeviceProperties" );

	// Force CUDA runtime context initialization without allocating probe memory.
	CUDA_CHECK( cudaFree( nullptr ), "cudaFree" );

	m_width = width;
	m_height = height;
	m_pixelCount = static_cast<std::size_t>(width) * height;
	m_floatCount = m_pixelCount * 4u;
	m_byteCount = m_floatCount * sizeof( float );

	CUDA_CHECK(
		cudaMalloc( reinterpret_cast<void**>(&m_deviceAccumulation), m_byteCount ),
		"cudaMalloc"
	);

	const cudaError_t memsetErr = cudaMemset( m_deviceAccumulation, 0, m_byteCount );
	if( memsetErr != cudaSuccess )
	{
		Shutdown();
		CUDA_CHECK( memsetErr, "cudaMemset" );
	}

	LINFO( std::format( "[CUDA Device {}] {}", m_deviceIndex, properties.name ).c_str() );
	LINFO( "Compute started." );
}

void dpt::Compute::Shutdown() noexcept
{
	if( m_deviceAccumulation != nullptr )
	{
		const cudaError_t err = cudaFree( m_deviceAccumulation );
		if( err != cudaSuccess )
			LERROR( std::format( "cudaFree failed: {}", cudaGetErrorString( err ) ).c_str() );

		m_deviceAccumulation = nullptr;
	}

	m_pixelCount = 0u;
	m_floatCount = 0u;
	m_byteCount = 0u;
	m_width = 0u;
	m_height = 0u;
	m_deviceIndex = 0;
	m_deviceCount = 0;
}

void dpt::Compute::BindThread() const
{
	CUDA_CHECK( cudaSetDevice( m_deviceIndex ), "cudaSetDevice" );
}

void dpt::Compute::ResetAccumulation() const
{
	assert( (m_deviceAccumulation != nullptr) && "Compute not started" );
	CUDA_CHECK( cudaMemset( m_deviceAccumulation, 0, m_byteCount ), "cudaMemset" );
}

void dpt::Compute::RenderPass( const RenderPassDesc& desc ) const
{
	assert( (m_deviceAccumulation != nullptr) && "Compute not started" );
	assert( (desc.samplesThisPass > 0) && "samplesThisPass must be positive" );
	assert( (desc.partitionCount > 0) && "partitionCount must be positive" );
	assert( (desc.partitionIndex >= 0) && (desc.partitionIndex < desc.partitionCount) && "partitionIndex out of range" );
	assert( (desc.tileSize > 0) && "tileSize must be positive" );

	const dim3 blockSize( 16u, 16u );
	const dim3 gridSize(
		(m_width + blockSize.x - 1u) / blockSize.x,
		(m_height + blockSize.y - 1u) / blockSize.y
	);

	RenderKernel << <gridSize, blockSize >> > (
		m_deviceAccumulation,
		static_cast<int>(m_width),
		static_cast<int>(m_height),
		desc.sampleStart,
		desc.samplesThisPass,
		desc.seed,
		desc.partitionIndex,
		desc.partitionCount,
		desc.tileSize
	);

	CUDA_CHECK( cudaGetLastError(), "RenderKernel launch" );
}

void dpt::Compute::Synchronize() const
{
	CUDA_CHECK( cudaDeviceSynchronize(), "RenderKernel execution" );
}

void dpt::Compute::DownloadAccumulation( float* dst, const std::size_t floatCount ) const
{
	assert( (m_deviceAccumulation != nullptr) && "Compute not started" );
	assert( (dst != nullptr) && (floatCount >= m_floatCount) && "Destination buffer too small" );

	CUDA_CHECK(
		cudaMemcpy( dst, m_deviceAccumulation, m_byteCount, cudaMemcpyDeviceToHost ),
		"cudaMemcpy"
	);
}

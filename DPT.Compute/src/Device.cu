#include "pch.hpp"
#include "DPT/Compute/Common.hpp"
#include "DPT/Compute/Compute.hpp"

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

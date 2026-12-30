#include "pch.hpp"
#include "DPT/Compute/Common.hpp"
#include "DPT/Compute/Compute.hpp"
#include "Kernels.cuh"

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

	RenderKernel<<<gridSize, blockSize>>>(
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

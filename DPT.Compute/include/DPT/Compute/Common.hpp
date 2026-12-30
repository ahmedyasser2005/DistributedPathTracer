#pragma once

#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <stdexcept>
#include <string>

namespace dpt
{
	constexpr float PI = 3.14159265359f;

	inline void CudaCheck( cudaError_t result, const char* operation )
	{
		if( result != cudaSuccess )
		{
			throw std::runtime_error(
				std::string( operation ) + ": " +
				cudaGetErrorString( result )
			);
		}
	}
} // namespace dpt

#define CUDA_CHECK(result, operation) ::dpt::CudaCheck(result, operation)

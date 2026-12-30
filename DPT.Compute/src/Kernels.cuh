#pragma once

#include "RenderPixel.cuh"
#include "TileOwnership.hpp"

__global__ void RenderKernel(
	float* accumulation,
	int width,
	int height,
	int sampleStart,
	int samplesThisPass,
	unsigned int seed,
	int rank,
	int worldSize,
	int tileSize )
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	if( x >= width || y >= height )
		return;

	if( dpt::TileOwner( x, y, width, tileSize, worldSize ) != rank )
		return;

	RenderPixel( accumulation, x, y, width, height, sampleStart, samplesThisPass, seed );
}

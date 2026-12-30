#pragma once

#include "DPT/Compute/Common.hpp"
#include <cuda_runtime.h>
#include <cmath>

// --- Vector math ---
__device__ float3 Add( float3 a, float3 b )
{
	return make_float3( a.x + b.x, a.y + b.y, a.z + b.z );
}

__device__ float3 Sub( float3 a, float3 b )
{
	return make_float3( a.x - b.x, a.y - b.y, a.z - b.z );
}

__device__ float3 Mul( float3 a, float3 b )
{
	return make_float3( a.x * b.x, a.y * b.y, a.z * b.z );
}

__device__ float3 Scale( float3 v, float s )
{
	return make_float3( v.x * s, v.y * s, v.z * s );
}

__device__ float Dot( float3 a, float3 b )
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float3 Cross( float3 a, float3 b )
{
	return make_float3(
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x
	);
}

__device__ float3 Normalize( float3 v )
{
	return Scale( v, rsqrtf( Dot( v, v ) ) );
}

// --- Random number generation ---
__device__ unsigned int Hash( unsigned int x )
{
	x ^= x >> 16;
	x *= 0x7feb352d;
	x ^= x >> 15;
	x *= 0x846ca68b;
	x ^= x >> 16;
	return x;
}

__device__ float Random( unsigned int& state )
{
	state ^= state << 13;
	state ^= state >> 17;
	state ^= state << 5;

	return static_cast<float>(state & 0x00FFFFFF) /
		16777216.0f;
}

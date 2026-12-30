#pragma once

#include "TracePath.cuh"

__device__ inline void RenderPixel(
	float* accumulation,
	int x,
	int y,
	int width,
	int height,
	int sampleStart,
	int samplesThisPass,
	unsigned int seed )
{
	float aspect = static_cast<float>(width) / height;

	float3 origin = make_float3( 0, 2.4f, 10.0f );

	float3 forward = Normalize(
		Sub( make_float3( 0, 0.7f, -0.6f ), origin )
	);

	float3 worldUp = make_float3( 0, 1, 0 );
	float3 right = Normalize( Cross( forward, worldUp ) );
	float3 cameraUp = Cross( right, forward );

	constexpr float tanHalfFov = 0.41421356f;

	float3 batchSum = make_float3( 0, 0, 0 );

	for( int i = 0; i < samplesThisPass; ++i )
	{
		// Keep the sample sequence independent of pass boundaries.
		unsigned int sampleIndex = sampleStart + i;

		unsigned int state = Hash(
			seed ^
			(static_cast<unsigned int>( x ) * 1973u) ^
			(static_cast<unsigned int>( y ) * 9277u) ^
			(sampleIndex * 26699u)
		);

		if( state == 0 )
			state = 1;

		float jitterX = Random( state );
		float jitterY = Random( state );

		float u = (
			2.0f * (x + jitterX) / width - 1.0f
		) * aspect * tanHalfFov;

		float v = (
			1.0f - 2.0f * (y + jitterY) / height
		) * tanHalfFov;

		float3 direction = Normalize( Add(
			forward,
			Add(
				Scale( right, u ),
				Scale( cameraUp, v )
			)
		) );

		Ray ray{ origin, direction };

		batchSum = Add(
			batchSum,
			TracePath( ray, state )
		);
	}

	int index = (y * width + x) * 4;

	accumulation[index + 0] += batchSum.x;
	accumulation[index + 1] += batchSum.y;
	accumulation[index + 2] += batchSum.z;

	// The fourth slot counts samples until the CPU resolves the pixel.
	accumulation[index + 3] += samplesThisPass;
}

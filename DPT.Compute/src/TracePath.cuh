#pragma once

#include "Lighting.cuh"

// --- Path tracing ---
__device__ float3 TracePath(
	Ray ray,
	unsigned int& state )
{
	float3 throughput = make_float3( 1, 1, 1 );
	float3 radiance = make_float3( 0, 0, 0 );

	constexpr int MaxDepth = 8;

	bool previousWasDiffuse = false;

	for( int depth = 0; depth < MaxDepth; ++depth )
	{
		HitRecord hit{};

		if( !HitScene( ray, hit ) )
		{
			return Add(
				radiance,
				Mul( throughput, Sky( ray.direction ) )
			);
		}

		// Emissive surface.
		if( hit.emission.x > 0.0f ||
			hit.emission.y > 0.0f ||
			hit.emission.z > 0.0f )
		{
			// Direct illumination is already estimated using
			// light sampling after a diffuse bounce.
			if( depth == 0 || !previousWasDiffuse )
			{
				radiance = Add(
					radiance,
					Mul( throughput, hit.emission )
				);
			}

			return radiance;
		}

		// Next Event Estimation:
		// Explicitly sample the area light.
		const float3 directLighting =
			EstimateDirectLighting( hit, state );

		radiance = Add(
			radiance,
			Mul( throughput, directLighting )
		);

		const float metallic =
			fminf( 1.0f, fmaxf( 0.0f, hit.metallic ) );

		const float roughness =
			fminf( 1.0f, fmaxf( 0.02f, hit.roughness ) );

		const float3 dielectricF0 =
			make_float3( 0.04f, 0.04f, 0.04f );

		const float3 f0 = Add(
			Scale( dielectricF0, 1.0f - metallic ),
			Scale( hit.albedo, metallic )
		);

		const float cosTheta = fmaxf(
			0.0f,
			Dot( Scale( ray.direction, -1.0f ), hit.normal )
		);

		const float fresnelFactor =
			powf( 1.0f - cosTheta, 5.0f );

		const float3 fresnel = Add(
			f0,
			Scale(
				Sub( make_float3( 1, 1, 1 ), f0 ),
				fresnelFactor
			)
		);

		const float specularWeight =
			0.04f * (1.0f - metallic) + metallic;

		const float diffuseWeight = 1.0f - metallic;

		const float specularProbability =
			specularWeight /
			(specularWeight + diffuseWeight);

		float3 direction{};

		if( Random( state ) < specularProbability )
		{
			// Specular reflection.
			const float3 reflected = Normalize(
				Sub(
					ray.direction,
					Scale(
						hit.normal,
						2.0f * Dot( ray.direction, hit.normal )
					)
				)
			);

			const float3 randomDirection =
				SampleHemisphere( reflected, state );

			direction = Normalize( Add(
				Scale( reflected, 1.0f - roughness ),
				Scale( randomDirection, roughness )
			) );

			if( Dot( direction, hit.normal ) <= 0.0f )
				direction = reflected;

			throughput = Mul(
				throughput,
				Scale( fresnel, 1.0f / specularProbability )
			);

			previousWasDiffuse = false;
		}
		else
		{
			// Diffuse reflection.
			direction = SampleHemisphere( hit.normal, state );

			const float diffuseProbability =
				1.0f - specularProbability;

			throughput = Mul(
				throughput,
				Scale(
					hit.albedo,
					diffuseWeight / diffuseProbability
				)
			);

			previousWasDiffuse = true;
		}

		ray.origin = Add(
			hit.position,
			Scale( hit.normal, 0.001f )
		);

		ray.direction = direction;
	}

	return radiance;
}

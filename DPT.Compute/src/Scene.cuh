#pragma once

#include "Geometry.cuh"

// --- Scene intersections ---
__device__ bool HitScene(
	const Ray& ray,
	HitRecord& closestHit )
{
	bool hasHit = false;
	float closest = 1.0e30f;

	const float3 zero = make_float3( 0, 0, 0 );

	// ------------------------------------------------
	// 1. Procedural sphere gallery: 8 columns x 6 rows
	// ------------------------------------------------

	for( int row = 0; row < 6; ++row )
	{
		for( int col = 0; col < 8; ++col )
		{
			unsigned int id = row * 8 + col;

			float randomValue =
				static_cast<float>( Hash( id * 747796405u ) & 0x00FFFFFF )
				/ 16777216.0f;

			float radius = 0.27f + 0.11f * randomValue;

			float jitterX =
				(randomValue - 0.5f) * 0.12f;

			float jitterZ =
				(static_cast<float>(
					Hash( id * 2891336453u ) & 0x00FFFFFF
					) / 16777216.0f - 0.5f) * 0.12f;

			float3 center = make_float3(
				(col - 3.5f) * 0.95f + jitterX,
				-1.0f + radius,
				(row - 2.5f) * 0.95f - 0.7f + jitterZ
			);

			float3 albedo{};

			switch( id % 6 )
			{
			case 0:
				albedo = make_float3( 0.75f, 0.16f, 0.12f );
				break;
			case 1:
				albedo = make_float3( 0.12f, 0.30f, 0.75f );
				break;
			case 2:
				albedo = make_float3( 0.80f, 0.58f, 0.15f );
				break;
			case 3:
				albedo = make_float3( 0.15f, 0.58f, 0.27f );
				break;
			case 4:
				albedo = make_float3( 0.55f, 0.22f, 0.68f );
				break;
			default:
				albedo = make_float3( 0.72f, 0.70f, 0.64f );
				break;
			}

			unsigned int materialHash = Hash( id * 1664525u + 1013904223u );

			float materialRandom =
				static_cast<float>(materialHash & 0x00FFFFFF)
				/ 16777216.0f;

			float roughness = 0.08f + 0.82f * materialRandom;

			float metallic = 0.0f;

			switch( id % 4 )
			{
			case 0:
				metallic = 0.95f; // Polished metal
				break;

			case 1:
				metallic = 0.75f; // Rougher metal
				break;

			case 2:
				metallic = 0.0f;  // Dielectric diffuse
				break;

			case 3:
				metallic = 0.25f; // Mostly dielectric
				break;
			}

			Sphere sphere{
				center,
				radius,
				albedo,
				roughness,
				metallic
			};

			HitRecord candidate{};

			if( HitSphere(
				ray,
				sphere,
				0.001f,
				closest,
				candidate ) )
			{
				closest = candidate.t;
				closestHit = candidate;
				closestHit.emission = zero;
				hasHit = true;
			}
		}
	}

	// ------------------------------------------------
	// Architectural columns
	// ------------------------------------------------

	const float3 stone = make_float3( 0.68f, 0.62f, 0.51f );
	const float3 darkStone = make_float3( 0.42f, 0.38f, 0.32f );

	for( int side = -1; side <= 1; side += 2 )
	{
		for( int row = 0; row < 2; ++row )
		{
			const float x = side * 4.0f;
			const float z = -1.5f + row * 3.5f;

			// Column body.
			HitBox(
				ray,
				make_float3( x - 0.18f, -0.65f, z - 0.18f ),
				make_float3( x + 0.18f, 4.15f, z + 0.18f ),
				stone,
				closest,
				closestHit,
				hasHit
			);

			// Column base.
			HitBox(
				ray,
				make_float3( x - 0.32f, -1.0f, z - 0.32f ),
				make_float3( x + 0.32f, -0.65f, z + 0.32f ),
				darkStone,
				closest,
				closestHit,
				hasHit
			);

			// Column capital.
			HitBox(
				ray,
				make_float3( x - 0.32f, 4.15f, z - 0.32f ),
				make_float3( x + 0.32f, 4.55f, z + 0.32f ),
				darkStone,
				closest,
				closestHit,
				hasHit
			);
		}
	}

	// ------------------------------------------------
	// 2. Floor: checker pattern
	// ------------------------------------------------

	if( fabsf( ray.direction.y ) > 1.0e-6f )
	{
		float t = (-1.0f - ray.origin.y) / ray.direction.y;

		float3 p = Add(
			ray.origin,
			Scale( ray.direction, t )
		);

		if( p.x >= -4.8f && p.x <= 4.8f &&
			p.z >= -4.4f && p.z <= 8.0f )
		{
			int checkX = static_cast<int>(floorf( p.x * 1.2f ));
			int checkZ = static_cast<int>(floorf( p.z * 1.2f ));

			float3 floorColor =
				((checkX + checkZ) & 1)
				? make_float3( 0.68f, 0.68f, 0.68f )
				: make_float3( 0.38f, 0.38f, 0.38f );

			UpdateHit(
				ray, t,
				make_float3( 0, 1, 0 ),
				floorColor,
				zero,
				closest,
				closestHit,
				hasHit
			);
		}
	}

	// ------------------------------------------------
	// 3. Back wall
	// ------------------------------------------------

	if( fabsf( ray.direction.z ) > 1.0e-6f )
	{
		float t = (-4.4f - ray.origin.z) / ray.direction.z;

		float3 p = Add( ray.origin, Scale( ray.direction, t ) );

		if( p.x >= -4.8f && p.x <= 4.8f &&
			p.y >= -1.0f && p.y <= 5.0f )
		{
			UpdateHit(
				ray, t,
				make_float3( 0, 0, 1 ),
				make_float3( 0.78f, 0.76f, 0.70f ),
				zero,
				closest,
				closestHit,
				hasHit
			);
		}
	}

	// ------------------------------------------------
	// 4. Left and right walls
	// ------------------------------------------------

	if( fabsf( ray.direction.x ) > 1.0e-6f )
	{
		// Left wall.
		float t = (-4.8f - ray.origin.x) / ray.direction.x;

		float3 p = Add( ray.origin, Scale( ray.direction, t ) );

		if( p.z >= -4.4f && p.z <= 8.0f &&
			p.y >= -1.0f && p.y <= 5.0f )
		{
			UpdateHit(
				ray, t,
				make_float3( 1, 0, 0 ),
				make_float3( 0.72f, 0.12f, 0.10f ),
				zero,
				closest,
				closestHit,
				hasHit
			);
		}

		// Right wall.
		t = (4.8f - ray.origin.x) / ray.direction.x;

		p = Add( ray.origin, Scale( ray.direction, t ) );

		if( p.z >= -4.4f && p.z <= 8.0f &&
			p.y >= -1.0f && p.y <= 5.0f )
		{
			UpdateHit(
				ray, t,
				make_float3( -1, 0, 0 ),
				make_float3( 0.12f, 0.25f, 0.72f ),
				zero,
				closest,
				closestHit,
				hasHit
			);
		}
	}

	// ------------------------------------------------
	// 5. Ceiling with rectangular area light
	// ------------------------------------------------

	if( fabsf( ray.direction.y ) > 1.0e-6f )
	{
		float t = (5.0f - ray.origin.y) / ray.direction.y;

		float3 p = Add( ray.origin, Scale( ray.direction, t ) );

		if( p.x >= -4.8f && p.x <= 4.8f &&
			p.z >= -4.4f && p.z <= 8.0f )
		{
			const bool isLight =
				p.x >= -2.2f && p.x <= 2.2f &&
				p.z >= -2.4f && p.z <= 1.7f;

			const float3 emission = isLight
				? make_float3( 16.0f, 14.0f, 12.0f )
				: zero;

			const float3 albedo = isLight
				? zero
				: make_float3( 0.75f, 0.74f, 0.70f );

			UpdateHit(
				ray, t,
				make_float3( 0, -1, 0 ),
				albedo,
				emission,
				closest,
				closestHit,
				hasHit
			);
		}
	}

	return hasHit;
}

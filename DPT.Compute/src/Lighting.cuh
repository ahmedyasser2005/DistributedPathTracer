#pragma once

#include "Scene.cuh"

// --- Lighting and sampling ---
__device__ float3 EstimateDirectLighting(
const HitRecord& hit,
unsigned int& state )
{
	const float metallic = fminf( 1.0f, fmaxf( 0.0f, hit.metallic ) );
	const float diffuseWeight = 1.0f - metallic;

	if( diffuseWeight <= 0.0f )
		return make_float3( 0, 0, 0 );

	// Sample a random point on the rectangular area light.
	const float lightX = -2.2f + 4.4f * Random( state );
	const float lightZ = -2.4f + 4.1f * Random( state );

	const float3 lightPosition =
		make_float3( lightX, 5.0f, lightZ );

	const float3 toLight = Sub(
		lightPosition,
		hit.position
	);

	const float distanceSquared = Dot( toLight, toLight );

	if( distanceSquared <= 1.0e-6f )
		return make_float3( 0, 0, 0 );

	const float distance = sqrtf( distanceSquared );

	const float3 wi = Scale( toLight, 1.0f / distance );

	// Surface cosine.
	const float cosSurface =
		fmaxf( 0.0f, Dot( hit.normal, wi ) );

	// Area light faces downward (-Y).
	const float cosLight = fmaxf( 0.0f, wi.y );

	if( cosSurface <= 0.0f || cosLight <= 0.0f )
		return make_float3( 0, 0, 0 );

	// Shadow ray.
	Ray shadowRay{
		Add( hit.position, Scale( hit.normal, 0.002f ) ),
		wi
	};

	HitRecord blocker{};

	if( HitScene( shadowRay, blocker ) )
	{
		// The sampled light itself is not an occluder.
		if( blocker.t < distance - 0.005f )
			return make_float3( 0, 0, 0 );
	}

	// Area of rectangular light: 4.4 x 4.1.
	constexpr float lightArea = 4.4f * 4.1f;

	const float3 lightEmission =
		make_float3( 16.0f, 14.0f, 12.0f );

	// Lambertian BRDF + area-light geometry term.
	const float weight =
		diffuseWeight *
		lightArea *
		cosSurface *
		cosLight /
		(dpt::PI * distanceSquared);

	return Scale(
		Mul( hit.albedo, lightEmission ),
		weight
	);
}

__device__ float3 SampleHemisphere(
	float3 normal,
	unsigned int& state )
{
	float r1 = Random( state );
	float r2 = Random( state );

	float radius = sqrtf( r1 );
	float phi = 2.0f * dpt::PI * r2;

	float x = radius * cosf( phi );
	float y = radius * sinf( phi );
	float z = sqrtf( 1.0f - r1 );

	float3 helper = fabsf( normal.x ) > 0.9f
		? make_float3( 0, 1, 0 )
		: make_float3( 1, 0, 0 );

	float3 tangent = Normalize( Cross( helper, normal ) );
	float3 bitangent = Cross( normal, tangent );

	return Normalize( Add(
		Add( Scale( tangent, x ), Scale( bitangent, y ) ),
		Scale( normal, z )
	) );
}

__device__ float3 Sky( float3 direction )
{
	float t = 0.5f * (direction.y + 1.0f);

	float3 bottom = make_float3( 1, 1, 1 );
	float3 top = make_float3( 0.5f, 0.7f, 1.0f );

	return Add(
		Scale( bottom, 1.0f - t ),
		Scale( top, t )
	);
}

#pragma once

#include "DPT/Compute/Common.hpp"
#include <cuda_runtime.h>
#include <cmath>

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

struct Ray
{
	float3 origin;
	float3 direction;
};

struct HitRecord
{
	float t;
	float3 position;
	float3 normal;
	float3 albedo;
	float3 emission;

	float roughness;
	float metallic;
};

struct Sphere
{
	float3 center;
	float radius;
	float3 albedo;

	float roughness;
	float metallic;
};

__device__ bool HitSphere(
	const Ray& ray,
	const Sphere& sphere,
	float tMin,
	float tMax,
	HitRecord& hit )
{
	float3 oc = Sub( ray.origin, sphere.center );

	float halfB = Dot( oc, ray.direction );
	float c = Dot( oc, oc ) -
		sphere.radius * sphere.radius;

	float discriminant = halfB * halfB - c;

	if( discriminant < 0.0f )
		return false;

	float root = sqrtf( discriminant );

	float t = -halfB - root;

	if( t < tMin || t > tMax )
	{
		t = -halfB + root;

		if( t < tMin || t > tMax )
			return false;
	}

	hit.t = t;
	hit.position = Add(
		ray.origin,
		Scale( ray.direction, t )
	);

	hit.normal = Normalize(
		Scale( Sub( hit.position, sphere.center ),
			   1.0f / sphere.radius )
	);

	hit.albedo = sphere.albedo;
	hit.emission = make_float3( 0, 0, 0 );
	hit.roughness = sphere.roughness;
	hit.metallic = sphere.metallic;

	return true;
}

__device__ void UpdateHit(
const Ray& ray,
float t,
float3 normal,
float3 albedo,
float3 emission,
float& closest,
HitRecord& hit,
bool& hasHit )
{
	if( t <= 0.001f || t >= closest )
		return;

	closest = t;

	hit.t = t;
	hit.position = Add(
		ray.origin,
		Scale( ray.direction, t )
	);

	hit.normal = normal;
	hit.albedo = albedo;
	hit.emission = emission;
	hit.roughness = 0.8f;
	hit.metallic = 0.0f;

	hasHit = true;
}


__device__ bool HitTriangle(
const Ray& ray,
float3 a,
float3 b,
float3 c,
float tMax,
float& t,
float3& normal )
{
	// Moller-Trumbore intersection.

	const float3 edge1 = Sub( b, a );
	const float3 edge2 = Sub( c, a );

	const float3 p = Cross( ray.direction, edge2 );
	const float determinant = Dot( edge1, p );

	if( fabsf( determinant ) < 1e-7f )
		return false;

	const float inverseDeterminant = 1.0f / determinant;

	const float3 offset = Sub( ray.origin, a );

	const float u = Dot( offset, p ) * inverseDeterminant;

	if( u < 0.0f || u > 1.0f )
		return false;

	const float3 q = Cross( offset, edge1 );

	const float v = Dot( ray.direction, q ) * inverseDeterminant;

	if( v < 0.0f || u + v > 1.0f )
		return false;

	t = Dot( edge2, q ) * inverseDeterminant;

	if( t < 0.001f || t >= tMax )
		return false;

	normal = Normalize( Cross( edge1, edge2 ) );

	// Make normal face the incoming ray.
	if( Dot( normal, ray.direction ) > 0.0f )
		normal = Scale( normal, -1.0f );

	return true;
}

__device__ void HitQuad(
const Ray& ray,
float3 a,
float3 b,
float3 c,
float3 d,
float3 albedo,
float& closest,
HitRecord& hit,
bool& hasHit )
{
	const float3 emission = make_float3( 0, 0, 0 );

	float t{};
	float3 normal{};

	if( HitTriangle( ray, a, b, c, closest, t, normal ) )
	{
		UpdateHit(
			ray, t, normal, albedo, emission,
			closest, hit, hasHit
		);
	}

	if( HitTriangle( ray, a, c, d, closest, t, normal ) )
	{
		UpdateHit(
			ray, t, normal, albedo, emission,
			closest, hit, hasHit
		);
	}
}

__device__ void HitBox(
	const Ray& ray,
	float3 minimum,
	float3 maximum,
	float3 albedo,
	float& closest,
	HitRecord& hit,
	bool& hasHit )
{
	const float3 a = make_float3( minimum.x, minimum.y, minimum.z );
	const float3 b = make_float3( maximum.x, minimum.y, minimum.z );
	const float3 c = make_float3( maximum.x, maximum.y, minimum.z );
	const float3 d = make_float3( minimum.x, maximum.y, minimum.z );

	const float3 e = make_float3( minimum.x, minimum.y, maximum.z );
	const float3 f = make_float3( maximum.x, minimum.y, maximum.z );
	const float3 g = make_float3( maximum.x, maximum.y, maximum.z );
	const float3 h = make_float3( minimum.x, maximum.y, maximum.z );

	// Front and back.
	HitQuad( ray, a, b, c, d, albedo, closest, hit, hasHit );
	HitQuad( ray, f, e, h, g, albedo, closest, hit, hasHit );

	// Left and right.
	HitQuad( ray, e, a, d, h, albedo, closest, hit, hasHit );
	HitQuad( ray, b, f, g, c, albedo, closest, hit, hasHit );

	// Top and bottom.
	HitQuad( ray, d, c, g, h, albedo, closest, hit, hasHit );
	HitQuad( ray, e, f, b, a, albedo, closest, hit, hasHit );
}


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

	// Determine which MPI process owns this tile.
	const int tilesPerRow = (width + tileSize - 1) / tileSize;

	const int tileID =
		(y / tileSize) * tilesPerRow + (x / tileSize);

	if( tileID % worldSize != rank )
		return;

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
		// Global sample index: never repeat samples between passes.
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

	// Accumulate linear RGB sums.
	accumulation[index + 0] += batchSum.x;
	accumulation[index + 1] += batchSum.y;
	accumulation[index + 2] += batchSum.z;

	// Alpha stores the number of accumulated samples.
	accumulation[index + 3] += samplesThisPass;
}

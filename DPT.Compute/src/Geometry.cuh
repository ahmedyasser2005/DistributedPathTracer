#pragma once

#include "Math.cuh"

// --- Geometry and intersections ---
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

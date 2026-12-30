#pragma once

namespace dpt
{
#ifdef __CUDACC__
	__host__ __device__
#endif
	inline int TileOwner( int x, int y, int width, int tileSize, int worldSize )
	{
		const int tilesPerRow = (width + tileSize - 1) / tileSize;
		const int tileID = (y / tileSize) * tilesPerRow + (x / tileSize);
		return tileID % worldSize;
	}
}

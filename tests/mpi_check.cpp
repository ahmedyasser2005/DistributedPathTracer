#include "TileOwnership.hpp"
#include "DPT/Distributed/Distributed.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

int main( int argc, char** argv )
{
	if( argc != 2 )
		return EXIT_FAILURE;

	const int expected = std::atoi( argv[1] );
	auto& mpi = dpt::g_distributed;
	mpi.Start( argc, argv );

	const int rank = mpi.GetRank();
	const int size = mpi.GetWorldSize();
	if( !mpi.IsInitialized() || size != expected || rank < 0 || rank >= size ||
	    mpi.IsCoordinator() != (rank == 0) )
		mpi.Abort( 1 );

	int tiles = mpi.IsCoordinator() ? 16 : 0;
	mpi.Broadcast( &tiles, 1 );
	if( tiles != 16 )
		mpi.Abort( 2 );

	// Four columns, including a partial right edge. The last entry sums all ranks.
	std::array<float, 17> local{}, result{};
	for( int tile = 0; tile < tiles; ++tile )
	{
		const int owner = dpt::TileOwner( (tile % 4) * 64, (tile / 4) * 64, 201, 64, size );
		if( owner != tile % size )
			mpi.Abort( 4 );
		if( owner == rank )
			local[tile] = 1;
	}
	local[tiles] = 1;
	mpi.ReduceSum( local.data(), mpi.IsCoordinator() ? result.data() : nullptr, tiles + 1 );

	if( mpi.IsCoordinator() )
	{
		for( int i = 0; i <= tiles; ++i )
		{
			const int wanted = i == tiles ? size : 1;
			if( result[i] != wanted )
			{
				std::fprintf( stderr, "Entry %d expected %d, got %g\n", i, wanted, result[i] );
				mpi.Abort( 3 );
			}
		}
	}

	mpi.Shutdown();
	return mpi.IsInitialized() ? EXIT_FAILURE : EXIT_SUCCESS;
}

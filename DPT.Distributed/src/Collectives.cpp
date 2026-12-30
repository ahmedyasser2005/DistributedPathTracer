#include "pch.hpp"
#include "DPT/Distributed/Distributed.hpp"

void dpt::Distributed::Barrier() const noexcept
{
	MPI_Barrier( MPI_COMM_WORLD );
}

void dpt::Distributed::ReduceSum( const float* localData, float* globalData, const int count, const int root ) const
{
	const int result = MPI_Reduce(
		localData,
		globalData,
		count,
		MPI_FLOAT,
		MPI_SUM,
		root,
		MPI_COMM_WORLD
	);

	if( result != MPI_SUCCESS )
		throw std::runtime_error( "MPI_Reduce failed." );
}

void dpt::Distributed::Broadcast( int* data, const int count, const int root ) const
{
	const int result = MPI_Bcast( data, count, MPI_INT, root, MPI_COMM_WORLD );
	if( result != MPI_SUCCESS )
		throw std::runtime_error( "MPI_Bcast failed." );
}

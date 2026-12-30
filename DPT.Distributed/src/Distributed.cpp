#include "pch.hpp"
#include "DPT/Distributed/Distributed.hpp"

void dpt::Distributed::Start( int& argc, char**& argv )
{
	if( m_mpiInitialized )
		return;

	LINFO( "Starting Distributed..." );

	int provided{};
	const int result = MPI_Init_thread( &argc, &argv, MPI_THREAD_SERIALIZED, &provided );
	if( result != MPI_SUCCESS )
		throw std::runtime_error( "MPI initialization failed." );

	m_mpiInitialized = true;

	if( provided < MPI_THREAD_SERIALIZED )
		throw std::runtime_error( "Insufficient MPI thread support (MPI_THREAD_SERIALIZED required)." );

	IdentifyProcess();

	Barrier();

	LINFO( std::format( "[Rank {}/{}] Distributed started.", m_rank, m_worldSize ).c_str() );
}

void dpt::Distributed::Shutdown() noexcept
{
	if( !m_mpiInitialized )
		return;

	LINFO( std::format( "[Rank {}] Shutting Distributed...", m_rank ).c_str() );

	Barrier();
	MPI_Finalize();
	m_mpiInitialized = false;

	LINFO( "Distributed shut." );
}

void dpt::Distributed::Abort( const int exitCode ) noexcept
{
	if( m_mpiInitialized )
	{
		m_mpiInitialized = false;
		MPI_Abort( MPI_COMM_WORLD, exitCode );
	}
}

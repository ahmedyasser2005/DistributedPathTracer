#include "pch.hpp"
#include "DPT/Distributed/Distributed.hpp"

void dpt::Distributed::IdentifyProcess()
{
	MPI_Comm_rank( MPI_COMM_WORLD, &m_rank );
	MPI_Comm_size( MPI_COMM_WORLD, &m_worldSize );
}

int dpt::Distributed::GetRank() const noexcept
{
	return m_rank;
}

int dpt::Distributed::GetWorldSize() const noexcept
{
	return m_worldSize;
}

bool dpt::Distributed::IsCoordinator() const noexcept
{
	return m_rank == 0;
}

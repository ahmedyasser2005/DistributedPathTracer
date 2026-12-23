#pragma once

#include <cstdlib>

namespace dpt
{
	class Distributed final
	{
	public:
		Distributed( const Distributed& ) = delete;
		Distributed& operator=( const Distributed& ) = delete;
		Distributed( Distributed&& ) = delete;
		Distributed& operator=( Distributed&& ) = delete;

		static Distributed& Get() noexcept
		{
			static Distributed distributed{};
			return distributed;
		}

		void Start( int& argc, char**& argv );
		void Shutdown() noexcept;
		void Abort( int exitCode = EXIT_FAILURE ) noexcept;
		void ReduceSum( const float* localData, float* globalData, int count, int root = 0 ) const;
		void Broadcast( int* data, int count, int root = 0 ) const;

		[[nodiscard]] int GetRank() const noexcept { return m_rank; }
		[[nodiscard]] int GetWorldSize() const noexcept { return m_worldSize; }
		[[nodiscard]] bool IsCoordinator() const noexcept { return m_rank == 0; }
		[[nodiscard]] bool IsInitialized() const noexcept { return m_mpiInitialized; }


	private:
		Distributed() noexcept = default;
		~Distributed() noexcept = default;

		int m_rank{ 0 };
		int m_worldSize{ 1 };
		bool m_mpiInitialized{ false };
	};

	inline Distributed& g_distributed = Distributed::Get();

}  // namespace dpt

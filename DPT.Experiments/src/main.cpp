#include "pch.hpp"
#include "ExperimentRunner.hpp"

int main()
{
	try
	{
		dpt::ExperimentRunner runner{ dpt::ExperimentConfig{} };
		runner.Run();
	}
	catch( const std::exception& e )
	{
		std::cerr << "\nExperiment failed:\n" << e.what() << '\n';

		return EXIT_FAILURE;
	}
	catch( ... )
	{
		std::cerr << "\nUnknown experiment error.\n";
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}

#include "pch.hpp"
#include "Application.hpp"
#include "DPT/Core/Logger.hpp"

int main( int argc, char** argv )
{
	try
	{
		dpt::Application app{ argc, argv, L"Distributed Path Tracer", 1280u, 720u };
		return app.Run();
	}
	catch( const std::exception& e )
	{
		LERROR( e.what() );
		OutputDebugStringA( e.what() );
		return EXIT_FAILURE;
	}
	catch( ... )
	{
		LERROR( "Unknown Fatal Error.\n" );
		return EXIT_FAILURE;
	}
}

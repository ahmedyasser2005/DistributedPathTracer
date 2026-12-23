#include "pch.hpp"
#include "DPT/Core/Logger.hpp"

void dpt::Logger::LogMessage( LogLevel level, const char* message ) noexcept
{
	static std::mutex s_mutex{};
	std::lock_guard<std::mutex> lock( s_mutex );

	// \033[32m = Green, \033[33m = Yellow, \033[31m = Red, \033[0m = Reset
	switch( level )
	{
	case LogLevel::Info:
		std::println( stdout, "\033[32m[Client][INFO] {}\033[0m", message );
		break;
	case LogLevel::Warn:
		std::println( stdout, "\033[33m[Client][WARN] {}\033[0m", message );
		break;
	case LogLevel::Error:
		std::println( stdout, "\033[31m[Client][ERROR] {}\033[0m", message );
		break;
	}

	std::fflush( stdout );
}

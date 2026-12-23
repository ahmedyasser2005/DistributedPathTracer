#pragma once

#include <cstdint>

namespace dpt
{
	enum class LogLevel: uint8_t
	{
		Info,
		Warn,
		Error,
	};

	class Logger final
	{
	public:
		Logger( const Logger& ) = delete;
		Logger& operator=( const Logger& ) = delete;
		Logger( Logger&& ) = delete;
		Logger& operator=( Logger&& ) = delete;

		static Logger& Get() noexcept
		{
			static Logger logger{};
			return logger;
		}

		void LogMessage( LogLevel level, const char* message ) noexcept;

	private:
		Logger() noexcept = default;
		~Logger() noexcept = default;
	};

	inline Logger& g_logger = Logger::Get();


}  // namespace dpt

// #ifdef _DEBUG
#define LINFO( message ) ::dpt::g_logger.LogMessage( ::dpt::LogLevel::Info, message )
#define LWARN( message ) ::dpt::g_logger.LogMessage( ::dpt::LogLevel::Warn, message )
#define LERROR( message ) ::dpt::g_logger.LogMessage( ::dpt::LogLevel::Error, message )
// #else
//	#define LINFO( message )
//	#define LWARN( message )
//	#define LERROR( message )
// #endif

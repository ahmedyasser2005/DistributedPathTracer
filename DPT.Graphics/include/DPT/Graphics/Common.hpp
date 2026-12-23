#pragma once

#include "DPT/Core/Win32API.hpp"

#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <format>
#include <source_location>
#include <stdexcept>
#include <string>

namespace dpt
{
	inline std::string FormatHResult( const HRESULT hr )
	{
		char* messageBuffer = nullptr;
		const DWORD size = FormatMessageA(
			FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
			nullptr,
			static_cast<DWORD>(hr),
			MAKELANGID( LANG_NEUTRAL, SUBLANG_DEFAULT ),
			reinterpret_cast<LPSTR>(&messageBuffer),
			0u,
			nullptr
		);

		std::string message;
		if( size > 0u && messageBuffer != nullptr )
		{
			message.assign( messageBuffer, size );
			while( !message.empty() && (message.back() == '\r' || message.back() == '\n') )
				message.pop_back();
		}
		else
		{
			message = "Unknown HRESULT error";
		}

		if( messageBuffer != nullptr )
			LocalFree( messageBuffer );

		return std::format( "0x{:08X} ({})", static_cast<uint32_t>(hr), message );
	}

	inline void GfxCheck(
		const HRESULT hr,
		const char* expression,
		const std::source_location location = std::source_location::current()
	)
	{
		if( SUCCEEDED( hr ) )
			return;

		const std::string msg = std::format(
			"[D3D11] {} failed with {} at {}:{} ({})\n",
			expression,
			FormatHResult( hr ),
			location.file_name(),
			location.line(),
			location.function_name()
		);

		OutputDebugStringA( msg.c_str() );

	#if defined( _DEBUG ) && defined( _MSC_VER )
		if( IsDebuggerPresent() )
			__debugbreak();
	#endif

		throw std::runtime_error( msg );
	}

} // namespace dpt

#define GFX_CHECK( expr ) ::dpt::GfxCheck( ( expr ), #expr )
#include "pch.hpp"
#include "DPT/Graphics/Common.hpp"
#include "DPT/Graphics/Graphics.hpp"

using Microsoft::WRL::ComPtr;

namespace
{
	std::string WideToUtf8( const wchar_t* text )
	{
		if( !text || text[0] == L'\0' )
			return {};

		const int wideLen = static_cast<int>(std::wcslen( text ));
		const int sizeNeeded = WideCharToMultiByte( CP_UTF8, 0u, text, wideLen, nullptr, 0, nullptr, nullptr );
		if( sizeNeeded <= 0 )
			return {};

		std::string result( static_cast<size_t>(sizeNeeded), '\0' );
		const int written = WideCharToMultiByte( CP_UTF8, 0u, text, wideLen, result.data(), sizeNeeded, nullptr, nullptr );
		return (written > 0) ? result : std::string{};
	}

	const char* FeatureLevelToString( const D3D_FEATURE_LEVEL level )
	{
		switch( level )
		{
		case D3D_FEATURE_LEVEL_12_1: return "12.1";
		case D3D_FEATURE_LEVEL_12_0: return "12.0";
		case D3D_FEATURE_LEVEL_11_1: return "11.1";
		case D3D_FEATURE_LEVEL_11_0: return "11.0";
		default:                     return "Unknown";
		}
	}

	std::filesystem::path ResolveShaderPath( const wchar_t* path )
	{
		const std::filesystem::path shaderPath( path );
		if( shaderPath.is_absolute() || std::filesystem::exists( shaderPath ) )
			return shaderPath;

		std::wstring exePath( MAX_PATH, L'\0' );
		for( ;; )
		{
			const DWORD copied = GetModuleFileNameW( nullptr, exePath.data(), static_cast<DWORD>(exePath.size()) );
			if( copied == 0u )
				return shaderPath;
			if( copied < exePath.size() )
			{
				exePath.resize( copied );
				break;
			}
			exePath.resize( exePath.size() * 2u );
		}

		return std::filesystem::path( exePath ).parent_path() / shaderPath;
	}

	std::vector<std::byte> LoadShaderBytecode( const wchar_t* path )
	{
		assert( (path != nullptr) && "Shader path cannot be null" );

		const std::filesystem::path resolvedPath = ResolveShaderPath( path );
		std::ifstream file( resolvedPath, std::ios::binary | std::ios::ate );
		if( !file )
			throw std::runtime_error( std::format( "Failed to open shader bytecode '{}'", WideToUtf8( resolvedPath.c_str() ) ) );

		const std::streamsize size = file.tellg();
		if( size <= 0 )
			throw std::runtime_error( std::format( "Shader bytecode '{}' is empty or unreadable", WideToUtf8( path ) ) );

		file.seekg( 0, std::ios::beg );

		std::vector<std::byte> buffer( static_cast<size_t>(size) );
		if( !file.read( reinterpret_cast<char*>(buffer.data()), size ) )
			throw std::runtime_error( std::format( "Failed to read shader bytecode '{}'", WideToUtf8( path ) ) );

		return buffer;
	}


}  // namespace


void dpt::Graphics::Start(
	HWND hwnd,
	uint32_t width,
	uint32_t height,
	const wchar_t* vertexShaderPath,
	const wchar_t* pixelShaderPath )
{
	assert( (hwnd != nullptr) && (width > 0u) && (height > 0u) && "Invalid window or dimensions" );

	LINFO( "Starting Graphics..." );

	m_width = width;
	m_height = height;

	HRESULT hr = S_OK;

#pragma region Create Factory
	UINT dxgiFactoryFlags = 0u;
#if defined( _DEBUG )
	dxgiFactoryFlags |= DXGI_CREATE_FACTORY_DEBUG;
#endif
	ComPtr<IDXGIFactory7> dxgiFactory{};
	hr = CreateDXGIFactory2( dxgiFactoryFlags, IID_PPV_ARGS( &dxgiFactory ) );
	GFX_CHECK( hr );

	BOOL allowTearing = FALSE;
	if( SUCCEEDED( dxgiFactory->CheckFeatureSupport( DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowTearing, sizeof( allowTearing ) ) ) )
		m_allowTearing = (allowTearing == TRUE);
#pragma endregion

#pragma region Create Device & Context
	{
		UINT deviceFlags = 0u;
	#if defined( _DEBUG )
		deviceFlags |= D3D11_CREATE_DEVICE_DEBUG;
	#endif

		constexpr std::array featureLevels{
			D3D_FEATURE_LEVEL_12_1,
			D3D_FEATURE_LEVEL_12_0,
			D3D_FEATURE_LEVEL_11_1,
			D3D_FEATURE_LEVEL_11_0,
		};

		ComPtr<IDXGIAdapter4> adapter{};
		ComPtr<ID3D11Device> baseDevice{};
		ComPtr<ID3D11DeviceContext> baseContext{};
		D3D_FEATURE_LEVEL createdLevel{};

		for( UINT adapterIndex = 0u;
			 SUCCEEDED( dxgiFactory->EnumAdapterByGpuPreference( adapterIndex, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS( &adapter ) ) );
			 ++adapterIndex )
		{
			DXGI_ADAPTER_DESC3 desc{};
			hr = adapter->GetDesc3( &desc );
			GFX_CHECK( hr );

			if( desc.Flags & DXGI_ADAPTER_FLAG3_SOFTWARE )
				continue;

			hr = D3D11CreateDevice(
				adapter.Get(),
				D3D_DRIVER_TYPE_UNKNOWN,
				nullptr,
				deviceFlags,
				featureLevels.data(),
				static_cast<UINT>(featureLevels.size()),
				D3D11_SDK_VERSION,
				&baseDevice,
				&createdLevel,
				&baseContext
			);

			if( SUCCEEDED( hr ) )
			{
				LINFO( std::format( "Created D3D11 Device: {} [Feature Level: {}]", WideToUtf8( desc.Description ), FeatureLevelToString( createdLevel ) ).c_str() );
				break;
			}
		}

		if( !baseDevice )
		{
			hr = D3D11CreateDevice(
				nullptr,
				D3D_DRIVER_TYPE_HARDWARE,
				nullptr,
				deviceFlags,
				featureLevels.data(),
				static_cast<UINT>(featureLevels.size()),
				D3D11_SDK_VERSION,
				&baseDevice,
				&createdLevel,
				&baseContext
			);
			GFX_CHECK( hr );
			LWARN( std::format( "Fallback: Created default hardware D3D11 Device [Feature Level: {}]", FeatureLevelToString( createdLevel ) ).c_str() );
		}

		hr = baseDevice.As( &m_d3dDevice );
		GFX_CHECK( hr );
		hr = baseContext.As( &m_d3dContext );
		GFX_CHECK( hr );
	}
#pragma endregion

#pragma region Debug Info Queue
#if defined( _DEBUG )
	{
		ComPtr<ID3D11InfoQueue> infoQueue{};
		if( SUCCEEDED( m_d3dDevice.As( &infoQueue ) ) )
		{
			infoQueue->SetBreakOnSeverity( D3D11_MESSAGE_SEVERITY_CORRUPTION, TRUE );
			infoQueue->SetBreakOnSeverity( D3D11_MESSAGE_SEVERITY_ERROR, TRUE );
		}
	}
#endif
#pragma endregion

#pragma region Create SwapChain & RTV
	const DXGI_SWAP_CHAIN_DESC1 scd{
		.Width = m_width,
		.Height = m_height,
		.Format = DXGI_FORMAT_R8G8B8A8_UNORM,
		.Stereo = FALSE,
		.SampleDesc = {
			.Count = 1u,
			.Quality = 0u,
		},
		.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT,
		.BufferCount = bufferCount,
		.Scaling = DXGI_SCALING_STRETCH,
		.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD,
		.AlphaMode = DXGI_ALPHA_MODE_UNSPECIFIED,
		.Flags = m_allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u,
	};

	ComPtr<IDXGISwapChain1> swapChain1{};
	hr = dxgiFactory->CreateSwapChainForHwnd( m_d3dDevice.Get(), hwnd, &scd, nullptr, nullptr, &swapChain1 );
	GFX_CHECK( hr );
	hr = swapChain1.As( &m_dxgiSwapChain );
	GFX_CHECK( hr );

	// Recommended with DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
	hr = dxgiFactory->MakeWindowAssociation( hwnd, DXGI_MWA_NO_ALT_ENTER );
	GFX_CHECK( hr );

	ComPtr<ID3D11Texture2D> backBuffer{};
	hr = m_dxgiSwapChain->GetBuffer( 0u, IID_PPV_ARGS( &backBuffer ) );
	GFX_CHECK( hr );
	hr = m_d3dDevice->CreateRenderTargetView( backBuffer.Get(), nullptr, &m_rtv );
	GFX_CHECK( hr );
#pragma endregion

	CreatePipelineResources( vertexShaderPath, pixelShaderPath );

	LINFO( "Graphics started." );
}

void dpt::Graphics::CreatePipelineResources(
	const wchar_t* vertexShaderPath,
	const wchar_t* pixelShaderPath )
{
	HRESULT hr = S_OK;

	const D3D11_TEXTURE2D_DESC textureDesc{
		.Width = m_width,
		.Height = m_height,
		.MipLevels = 1u,
		.ArraySize = 1u,
		.Format = DXGI_FORMAT_R32G32B32A32_FLOAT,
		.SampleDesc = {
			.Count = 1u,
			.Quality = 0u,
		},
		.Usage = D3D11_USAGE_DEFAULT,
		.BindFlags = D3D11_BIND_SHADER_RESOURCE,
		.CPUAccessFlags = 0u,
		.MiscFlags = 0u,
	};
	hr = m_d3dDevice->CreateTexture2D( &textureDesc, nullptr, &m_imageTexture );
	GFX_CHECK( hr );

	hr = m_d3dDevice->CreateShaderResourceView( m_imageTexture.Get(), nullptr, &m_imageSRV );
	GFX_CHECK( hr );

	// Precompiled SM 5.0 bytecode (.cso). D3D11 does not support SM 5.1.
	const std::vector<std::byte> vsBytecode = LoadShaderBytecode( vertexShaderPath );
	const std::vector<std::byte> psBytecode = LoadShaderBytecode( pixelShaderPath );

	hr = m_d3dDevice->CreateVertexShader( vsBytecode.data(), vsBytecode.size(), nullptr, &m_vertexShader );
	GFX_CHECK( hr );
	hr = m_d3dDevice->CreatePixelShader( psBytecode.data(), psBytecode.size(), nullptr, &m_pixelShader );
	GFX_CHECK( hr );

	constexpr D3D11_SAMPLER_DESC samplerDesc{
		.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR,
		.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP,
		.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP,
		.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP,
		.MipLODBias = 0.0f,
		.MaxAnisotropy = 1u,
		.ComparisonFunc = D3D11_COMPARISON_NEVER,
		.BorderColor = { 0.0f, 0.0f, 0.0f, 0.0f },
		.MinLOD = 0.0f,
		.MaxLOD = D3D11_FLOAT32_MAX,
	};
	hr = m_d3dDevice->CreateSamplerState( &samplerDesc, &m_sampler );
	GFX_CHECK( hr );
}

void dpt::Graphics::UploadFramebuffer( const float* rgbaData, const uint32_t rowWidthPixels )
{
	if( !m_d3dContext || !m_imageTexture || !rgbaData )
		return;

	const uint32_t stridePixels = (rowWidthPixels == 0u) ? m_width : rowWidthPixels;
	assert( (stridePixels >= m_width) && "Source stride must be at least texture width" );

	const UINT rowPitch = stridePixels * 4u * static_cast<UINT>(sizeof( float ));
	m_d3dContext->UpdateSubresource( m_imageTexture.Get(), 0u, nullptr, rgbaData, rowPitch, 0u );
}

void dpt::Graphics::UpdateTile(
	const uint32_t x,
	const uint32_t y,
	const uint32_t tileWidth,
	const uint32_t tileHeight,
	const float* tileData,
	const uint32_t sourceStridePixels )
{
	if( !m_d3dContext || !m_imageTexture || !tileData || tileWidth == 0u || tileHeight == 0u )
		return;

	assert( (x <= m_width) && (tileWidth <= m_width - x) && "Tile X range exceeds framebuffer bounds" );
	assert( (y <= m_height) && (tileHeight <= m_height - y) && "Tile Y range exceeds framebuffer bounds" );

	const uint32_t stridePixels = (sourceStridePixels == 0u) ? m_width : sourceStridePixels;
	assert( (stridePixels >= tileWidth) && "Source stride must be at least tile width" );

	const D3D11_BOX box{
		.left = x,
		.top = y,
		.front = 0u,
		.right = x + tileWidth,
		.bottom = y + tileHeight,
		.back = 1u,
	};

	const UINT rowPitch = stridePixels * 4u * static_cast<UINT>(sizeof( float ));
	m_d3dContext->UpdateSubresource( m_imageTexture.Get(), 0u, &box, tileData, rowPitch, 0u );
}

void dpt::Graphics::Render( const bool vsync )
{
	if( !m_d3dContext || !m_dxgiSwapChain )
		return;

	// Must re-bind each frame because DXGI_SWAP_EFFECT_FLIP_DISCARD unbinds RTVs on Present1().
	m_d3dContext->OMSetRenderTargets( 1u, m_rtv.GetAddressOf(), nullptr );

	const D3D11_VIEWPORT viewport{
		.TopLeftX = 0.0f,
		.TopLeftY = 0.0f,
		.Width = static_cast<float>(m_width),
		.Height = static_cast<float>(m_height),
		.MinDepth = 0.0f,
		.MaxDepth = 1.0f,
	};
	m_d3dContext->RSSetViewports( 1u, &viewport );

	m_d3dContext->IASetPrimitiveTopology( D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST );
	m_d3dContext->VSSetShader( m_vertexShader.Get(), nullptr, 0u );
	m_d3dContext->PSSetShader( m_pixelShader.Get(), nullptr, 0u );

	ID3D11ShaderResourceView* srv = m_imageSRV.Get();
	ID3D11SamplerState* sampler = m_sampler.Get();
	m_d3dContext->PSSetShaderResources( 0u, 1u, &srv );
	m_d3dContext->PSSetSamplers( 0u, 1u, &sampler );

	m_d3dContext->Draw( 3u, 0u );

	const UINT syncInterval = vsync ? 1u : 0u;
	const UINT presentFlags = (!vsync && m_allowTearing) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
	constexpr DXGI_PRESENT_PARAMETERS presentParams{};
	const HRESULT hr = m_dxgiSwapChain->Present1( syncInterval, presentFlags, &presentParams );
	GFX_CHECK( hr );
}

void dpt::Graphics::Shutdown()
{
	LINFO( "Shutting Graphics..." );

	if( m_d3dContext )
	{
		m_d3dContext->ClearState();
		m_d3dContext->Flush();
	}

	m_width = 0u;
	m_height = 0u;
	m_allowTearing = false;

	m_sampler.Reset();
	m_pixelShader.Reset();
	m_vertexShader.Reset();
	m_imageSRV.Reset();
	m_imageTexture.Reset();
	m_rtv.Reset();
	m_dxgiSwapChain.Reset();
	m_d3dContext.Reset();
	m_d3dDevice.Reset();

	LINFO( "Graphics shut." );
}

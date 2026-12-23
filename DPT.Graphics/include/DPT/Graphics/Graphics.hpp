#pragma once

#include "DPT/Core/Win32API.hpp"
#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>

namespace dpt
{
	class Graphics final
	{
	public:
		Graphics( const Graphics& ) = delete;
		Graphics& operator=( const Graphics& ) = delete;
		Graphics( Graphics&& ) = delete;
		Graphics& operator=( Graphics&& ) = delete;

		static Graphics& Get()
		{
			static Graphics graphics{};
			return graphics;
		}

		void Start(
			HWND hwnd,
			uint32_t width,
			uint32_t height,
			const wchar_t* vertexShaderPath = L"VertexShader.cso",
			const wchar_t* pixelShaderPath = L"PixelShader.cso"
		);
		void Shutdown();

		// Full framebuffer upload (rgbaData holds 4 floats per pixel).
		// If rowWidthPixels == 0, uses the width passed to Start().
		void UploadFramebuffer( const float* rgbaData, uint32_t rowWidthPixels = 0u );

		// Partial tile upload (tileData points to pixel (x, y) in the source buffer).
		// If sourceStridePixels == 0, uses the width passed to Start().
		void UpdateTile(
			uint32_t x,
			uint32_t y,
			uint32_t tileWidth,
			uint32_t tileHeight,
			const float* tileData,
			uint32_t sourceStridePixels = 0u
		);

		void Render( bool vsync = true );

	private:
		Graphics() noexcept = default;
		~Graphics() noexcept = default;

		void CreatePipelineResources(
			const wchar_t* vertexShaderPath,
			const wchar_t* pixelShaderPath
		);

		static constexpr UINT bufferCount{ 2u };

		uint32_t m_width{ 0u };
		uint32_t m_height{ 0u };
		bool m_allowTearing{ false };

		Microsoft::WRL::ComPtr<ID3D11Device5> m_d3dDevice{};
		Microsoft::WRL::ComPtr<ID3D11DeviceContext4> m_d3dContext{};
		Microsoft::WRL::ComPtr<IDXGISwapChain4> m_dxgiSwapChain{};
		Microsoft::WRL::ComPtr<ID3D11RenderTargetView> m_rtv{};

		Microsoft::WRL::ComPtr<ID3D11Texture2D> m_imageTexture{};
		Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> m_imageSRV{};
		Microsoft::WRL::ComPtr<ID3D11VertexShader> m_vertexShader{};
		Microsoft::WRL::ComPtr<ID3D11PixelShader> m_pixelShader{};
		Microsoft::WRL::ComPtr<ID3D11SamplerState> m_sampler{};
	};

	inline Graphics& g_gfx = Graphics::Get();

}  // namespace dpt

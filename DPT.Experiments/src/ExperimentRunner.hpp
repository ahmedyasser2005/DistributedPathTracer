#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace dpt
{
	struct ExperimentConfig final
	{
		uint32_t width{ 640u };
		uint32_t height{ 360u };

		uint32_t referenceSeed{ 9999u };
		int referenceSpp{ 16384 };

		std::vector<uint32_t> seeds{
			101u,  202u,  303u,  404u,  505u,
			606u,  707u,  808u,  909u,  1001u,
			1111u, 1212u, 1313u, 1414u, 1515u,
			1616u, 1717u, 1818u, 1919u, 2020u
		};

		std::vector<int> sppLevels{
			16, 32, 64, 128, 256, 512
		};

		int samplesPerPass{ 32 };
		int tileSize{ 64 };

		std::filesystem::path outputDirectory{
			"StatisticalStudy\\Data"
		};
	};

	class ExperimentRunner final
	{
	public:
		explicit ExperimentRunner( ExperimentConfig config );

		void Run();

	private:
		void ValidateConfig() const;
		void WarmUp();

		void RenderUntil(
			uint32_t seed,
			int targetSpp,
			int& renderedSamples
		);

		void RenderReference();
		void RenderSeed( uint32_t seed );

		ExperimentConfig m_config;
	};

} // namespace dpt

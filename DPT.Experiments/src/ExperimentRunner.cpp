#include "pch.hpp"
#include "ExperimentRunner.hpp"
#include "PfmWriter.hpp"
#include "DPT/Compute/Compute.hpp"

namespace
{
	using Clock = std::chrono::steady_clock;

	double ToMilliseconds( const Clock::duration duration )
	{
		return std::chrono::duration<double, std::milli>(
			duration
		).count();
	}

	void WriteCsvRow(
		std::ofstream& csv,
		const char* type,
		uint32_t seed,
		int spp,
		uint32_t width,
		uint32_t height,
		double cumulativeMs,
		double intervalMs,
		const std::filesystem::path& imagePath )
	{
		csv << type << ','
			<< seed << ','
			<< spp << ','
			<< width << ','
			<< height << ','
			<< std::fixed << std::setprecision( 3 )
			<< cumulativeMs << ','
			<< intervalMs << ','
			<< '"'
			<< imagePath.generic_string()
			<< '"'
			<< '\n';

		if( !csv )
			throw std::runtime_error( "Failed to write CSV row." );
	}
}

dpt::ExperimentRunner::ExperimentRunner( ExperimentConfig config )
	: m_config{ std::move( config ) }
{
	ValidateConfig();
}

void dpt::ExperimentRunner::ValidateConfig() const
{
	if( m_config.width == 0u || m_config.height == 0u )
		throw std::invalid_argument( "Invalid image dimensions." );

	if( m_config.seeds.empty() || m_config.sppLevels.empty() )
		throw std::invalid_argument( "No experiments configured." );

	if( m_config.referenceSpp <= 0 ||
		m_config.samplesPerPass <= 0 ||
		m_config.tileSize <= 0 )
	{
		throw std::invalid_argument( "Invalid sampling configuration." );
	}

	int previousSpp = 0;

	for( const int spp : m_config.sppLevels )
	{
		if( spp <= previousSpp )
			throw std::invalid_argument(
				"SPP levels must be positive and strictly increasing."
			);

		previousSpp = spp;
	}

	if( m_config.referenceSpp <= m_config.sppLevels.back() )
		throw std::invalid_argument(
			"Reference SPP must exceed all experiment SPP levels."
		);
}

void dpt::ExperimentRunner::WarmUp()
{
	g_compute.ResetAccumulation();

	RenderPassDesc pass{};

	pass.seed = 0xC0FFEEu;
	pass.sampleStart = 0;
	pass.samplesThisPass = 1;
	pass.partitionIndex = 0;
	pass.partitionCount = 1;
	pass.tileSize = m_config.tileSize;

	g_compute.RenderPass( pass );
	g_compute.Synchronize();

	// Exclude warm-up work from all measurements.
	g_compute.ResetAccumulation();
}

void dpt::ExperimentRunner::RenderUntil(
	const uint32_t seed,
	const int targetSpp,
	int& renderedSamples )
{
	while( renderedSamples < targetSpp )
	{
		const int batchSize = std::min(
			m_config.samplesPerPass,
			targetSpp - renderedSamples
		);

		RenderPassDesc pass{};

		pass.seed = seed;
		pass.sampleStart = renderedSamples;
		pass.samplesThisPass = batchSize;
		pass.partitionIndex = 0;
		pass.partitionCount = 1;
		pass.tileSize = m_config.tileSize;

		g_compute.RenderPass( pass );

		renderedSamples += batchSize;
	}
}

void dpt::ExperimentRunner::RenderReference()
{
	std::cout << "\nGenerating reference image...\n";

	g_compute.ResetAccumulation();

	int renderedSamples = 0;

	const auto start = Clock::now();

	RenderUntil(
		m_config.referenceSeed,
		m_config.referenceSpp,
		renderedSamples
	);

	g_compute.Synchronize();

	const double renderMs = ToMilliseconds(
		Clock::now() - start
	);

	std::vector<float> accumulation(
		g_compute.GetFloatCount()
	);

	g_compute.DownloadAccumulation(
		accumulation.data(),
		accumulation.size()
	);

	const auto imagePath =
		m_config.outputDirectory /
		"images" /
		"reference.pfm";

	PfmWriter::Write(
		imagePath,
		accumulation.data(),
		m_config.width,
		m_config.height
	);

	std::cout
		<< "Reference completed: "
		<< renderMs << " ms\n";

	// Reference metadata is written separately in the CSV.
	// The caller records this row.
}

void dpt::ExperimentRunner::RenderSeed( const uint32_t seed )
{
	std::cout
		<< "\nStarting seed "
		<< seed << '\n';

	g_compute.ResetAccumulation();

	std::vector<float> accumulation(
		g_compute.GetFloatCount()
	);

	int renderedSamples = 0;

	double cumulativeRenderMs = 0.0;

	for( const int targetSpp : m_config.sppLevels )
	{
		const auto start = Clock::now();

		RenderUntil(
			seed,
			targetSpp,
			renderedSamples
		);

		g_compute.Synchronize();

		const double intervalMs = ToMilliseconds(
			Clock::now() - start
		);

		cumulativeRenderMs += intervalMs;

		g_compute.DownloadAccumulation(
			accumulation.data(),
			accumulation.size()
		);

		const auto imagePath =
			m_config.outputDirectory /
			"images" /
			(
				"seed_" + std::to_string( seed ) +
				"_spp_" + std::to_string( targetSpp ) +
				".pfm"
			);

		PfmWriter::Write(
			imagePath,
			accumulation.data(),
			m_config.width,
			m_config.height
		);

		std::cout
			<< "Seed " << seed
			<< " | SPP " << targetSpp
			<< " | Cumulative render time "
			<< cumulativeRenderMs << " ms\n";
	}
}

void dpt::ExperimentRunner::Run()
{
	const auto imagesDirectory =
		m_config.outputDirectory / "images";

	std::filesystem::create_directories(
		imagesDirectory
	);

	const auto csvPath =
		m_config.outputDirectory / "render_runs.csv";

	std::ofstream csv(
		csvPath,
		std::ios::out | std::ios::trunc
	);

	if( !csv )
		throw std::runtime_error( "Failed to create render_runs.csv." );

	csv
		<< "run_type,seed,spp,width,height,"
		<< "cumulative_render_ms,interval_render_ms,image_path\n";

	std::cout
		<< "Output directory: "
		<< std::filesystem::absolute(
			m_config.outputDirectory
		).string()
		<< '\n';

	try
	{
		g_compute.Start(
			m_config.width,
			m_config.height
		);

		WarmUp();

		// Generate reference.
		{
			g_compute.ResetAccumulation();

			int renderedSamples = 0;

			const auto start = Clock::now();

			RenderUntil(
				m_config.referenceSeed,
				m_config.referenceSpp,
				renderedSamples
			);

			g_compute.Synchronize();

			const double renderMs = ToMilliseconds(
				Clock::now() - start
			);

			std::vector<float> accumulation(
				g_compute.GetFloatCount()
			);

			g_compute.DownloadAccumulation(
				accumulation.data(),
				accumulation.size()
			);

			const auto imagePath =
				imagesDirectory / "reference.pfm";

			PfmWriter::Write(
				imagePath,
				accumulation.data(),
				m_config.width,
				m_config.height
			);

			WriteCsvRow(
				csv,
				"reference",
				m_config.referenceSeed,
				m_config.referenceSpp,
				m_config.width,
				m_config.height,
				renderMs,
				renderMs,
				imagePath
			);

			std::cout
				<< "Reference completed: "
				<< renderMs << " ms\n";
		}

		for( const uint32_t seed : m_config.seeds )
		{
			g_compute.ResetAccumulation();

			std::vector<float> accumulation(
				g_compute.GetFloatCount()
			);

			int renderedSamples = 0;

			double cumulativeRenderMs = 0.0;

			for( const int targetSpp : m_config.sppLevels )
			{
				const auto start = Clock::now();

				RenderUntil(
					seed,
					targetSpp,
					renderedSamples
				);

				g_compute.Synchronize();

				const double intervalMs = ToMilliseconds(
					Clock::now() - start
				);

				cumulativeRenderMs += intervalMs;

				g_compute.DownloadAccumulation(
					accumulation.data(),
					accumulation.size()
				);

				const auto imagePath =
					imagesDirectory /
					(
						"seed_" + std::to_string( seed ) +
						"_spp_" + std::to_string( targetSpp ) +
						".pfm"
					);

				PfmWriter::Write(
					imagePath,
					accumulation.data(),
					m_config.width,
					m_config.height
				);

				WriteCsvRow(
					csv,
					"experiment",
					seed,
					targetSpp,
					m_config.width,
					m_config.height,
					cumulativeRenderMs,
					intervalMs,
					imagePath
				);

				std::cout
					<< "Seed " << seed
					<< " | SPP " << targetSpp
					<< " | Render: "
					<< cumulativeRenderMs << " ms\n";
			}
		}

		csv.flush();

		g_compute.Shutdown();
	}
	catch( ... )
	{
		g_compute.Shutdown();
		throw;
	}

	std::cout << "\nAll experiments completed.\n";
}

#include "pch.hpp"
#include "PfmWriter.hpp"

static_assert(
	std::endian::native == std::endian::little,
	"This PFM writer currently assumes little-endian hardware."
);

void dpt::PfmWriter::Write(
	const std::filesystem::path& path,
	const float* accumulation,
	const uint32_t width,
	const uint32_t height )
{
	if( !accumulation || width == 0u || height == 0u )
		throw std::invalid_argument( "Invalid PFM image data." );

	std::ofstream file(
		path,
		std::ios::binary | std::ios::out
	);

	if( !file )
		throw std::runtime_error(
			"Failed to create PFM file: " + path.string()
		);

	// PF = RGB floating-point image.
	// Negative scale indicates little-endian data.
	file << "PF\n";
	file << width << ' ' << height << '\n';
	file << "-1.0\n";

	std::vector<float> row(
		static_cast<std::size_t>(width) * 3u
	);

	// PFM stores image rows from bottom to top.
	for( uint32_t y = height; y-- > 0u; )
	{
		for( uint32_t x = 0; x < width; ++x )
		{
			const std::size_t sourceIndex =
				(static_cast<std::size_t>( y ) * width + x) * 4u;

			const std::size_t destinationIndex =
				static_cast<std::size_t>( x ) * 3u;

			const float sampleCount =
				accumulation[sourceIndex + 3u];

			const float invSamples =
				sampleCount > 0.0f
				? 1.0f / sampleCount
				: 0.0f;

			row[destinationIndex + 0u] =
				accumulation[sourceIndex + 0u] * invSamples;

			row[destinationIndex + 1u] =
				accumulation[sourceIndex + 1u] * invSamples;

			row[destinationIndex + 2u] =
				accumulation[sourceIndex + 2u] * invSamples;
		}

		file.write(
			reinterpret_cast<const char*>(row.data()),
			static_cast<std::streamsize>(
				row.size() * sizeof( float )
				)
		);

		if( !file )
			throw std::runtime_error( "Failed while writing PFM image." );
	}
}

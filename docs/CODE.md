# Code walkthrough

[Back to the README](../README.md)

Follow one pixel from the application entry point to the screen, then use the checks below when changing the renderer.

## File ownership

| Stage | Owner | Files |
| --- | --- | --- |
| Startup and resources | Yasser | [Application.cpp](../DPT.Application/src/Application.cpp), [Distributed.cpp](../DPT.Distributed/src/Distributed.cpp), [Device.cu](../DPT.Compute/src/Device.cu) |
| Rank, grid and pixel assignment | Hassan | [Process.cpp](../DPT.Distributed/src/Process.cpp), [Compute.cu](../DPT.Compute/src/Compute.cu), [Kernels.cuh](../DPT.Compute/src/Kernels.cuh), [TileOwnership.hpp](../DPT.Compute/src/TileOwnership.hpp) |
| Computation and download | Yasser | [RenderPixel.cuh](../DPT.Compute/src/RenderPixel.cuh), [TracePath.cuh](../DPT.Compute/src/TracePath.cuh), [Device.cu](../DPT.Compute/src/Device.cu) |
| MPI communication and validation | Hassan | [Collectives.cpp](../DPT.Distributed/src/Collectives.cpp), [mpi_check.cpp](../tests/mpi_check.cpp), [check.sh](../check.sh), [CI workflow](../.github/workflows/check.yml) |
| Presentation and cleanup | Yasser | [Application.cpp](../DPT.Application/src/Application.cpp), [Device.cu](../DPT.Compute/src/Device.cu), [Distributed.cpp](../DPT.Distributed/src/Distributed.cpp) |

Yasser maintains the public interfaces, rendering helpers and Visual Studio projects. Hassan maintains the MPI checks and workload assignment.

## Where to change settings

These values are compiled into the executables. Rebuild after editing them.

| Setting | Source | Default |
| --- | --- | --- |
| Viewer dimensions | [main.cpp](../DPT.Application/src/main.cpp) | 1280 × 720 |
| SamplesPerPixel and RenderSeed | [Application.hpp](../DPT.Application/src/Application.hpp) | 512 and 42 |
| SamplesPerPass and TileSize | [Application::RenderImage](../DPT.Application/src/Application.cpp) | 32 and 64 |
| Device index | [Compute::Start](../DPT.Compute/include/DPT/Compute/Compute.hpp) | 0 |
| CUDA block dimensions | [Compute::RenderPass](../DPT.Compute/src/Compute.cu) | 16 × 16 |
| Geometry, camera and path depth | [HitScene](../DPT.Compute/src/Scene.cuh), [RenderPixel](../DPT.Compute/src/RenderPixel.cuh) and [TracePath](../DPT.Compute/src/TracePath.cuh) | Fixed scene and camera, depth limit 8 |
| Experiment settings | [ExperimentConfig](../DPT.Experiments/src/ExperimentRunner.hpp) | Independent of viewer settings |

## Startup and process lifetime

[Distributed::Start](../DPT.Distributed/src/Distributed.cpp) requests MPI_THREAD_SERIALIZED, checks the provided level, reads rank and size from MPI_COMM_WORLD and enters a startup barrier. The application creates the window and graphics resources only on rank 0. Each rank initializes its own CUDA context and allocation.

[Application::Run](../DPT.Application/src/Application.cpp) dispatches to RunCoordinator or RunWorker. Both reach RenderImage. The coordinator’s render thread calls Compute::BindThread so CUDA operations use the selected device on that host thread. Workers enter RenderImage on their main thread.

Keep collectives in the same order on every rank. A worker that returns early while its peers enter a reduction can leave the job waiting indefinitely. Normal shutdown includes a barrier and MPI_Finalize. Workers can wait there while the coordinator displays the finished image. Fatal application errors use MPI_Abort when MPI is initialized. There is no checkpoint recovery for a failed rank.

## A pixel through one pass

Consider pixel (130, 70) in the default image with three ranks. Its tile column is 2 and row is 1, so its tile ID is 22. Rank 1 owns it because 22 % 3 = 1. Ranks 0 and 2 launch threads for the same coordinates but return before tracing.

[Compute::RenderPass](../DPT.Compute/src/Compute.cu) translates RenderPassDesc into kernel arguments. The first pass starts at sample 0 and the second at 32. The final batch is clipped to the remaining budget. A new render resets accumulation once before the loop.

[RenderKernel](../DPT.Compute/src/Kernels.cuh) checks bounds and tile ownership. Each active thread then calls [RenderPixel](../DPT.Compute/src/RenderPixel.cuh).

1. **RenderPixel** hashes the seed, coordinates and sample index, jitters a point within the pixel and constructs a camera ray.
2. **TracePath** tracks radiance received so far and throughput, the color weight applied to future contributions.
3. **HitScene** tests scene geometry and keeps the closest hit. A miss adds the sky contribution. An emissive hit ends the path.
4. **EstimateDirectLighting** explicitly samples the area light and tests visibility. This is next-event estimation. TracePath suppresses a subsequent direct emissive hit after a diffuse bounce to avoid counting that light twice.
5. The material determines the probability of a specular or diffuse bounce. The kernel updates throughput, offsets the ray origin along the normal and continues until termination or the depth limit.
6. The thread adds the batch RGB sum and sample count to four consecutive floats at offset 4 × (70 × 1280 + 130).

When changing the area light, review both HitScene and EstimateDirectLighting so the sampled light matches the visible emitter.

## Memory and synchronization contracts

| Buffer | Owner | Contents and lifetime |
| --- | --- | --- |
| m_deviceAccumulation | Each GPU context | Full linear RGB sums and counts retained across passes. |
| localAccumulation | Each process | Host snapshot copied after cudaDeviceSynchronize. |
| globalAccumulation | Rank 0 with multiple ranks | MPI_SUM output overwritten each pass. |
| stagingFramebuffer | Coordinator render thread | Normalized linear RGB and alpha 1, ready to swap. |
| m_framebuffer | Coordinator, shared by two threads | Latest published frame, read during graphics upload. |

After two default passes, the example pixel has a count of 64 on rank 1 and zero on the other ranks. The reduced count is 64. ResolveAccumulation divides by that count and returns black for a zero count. The fourth component changes meaning at this boundary, so never send a resolved frame back into the reduction.

PublishFrame swaps vectors under m_frameMutex and signals m_hasNewFrame. The UI consumes the flag and takes the same mutex for [Graphics::UploadFramebuffer](../DPT.Graphics/src/Graphics.cpp). The render thread records exceptions for the coordinator to rethrow after joining. StopRenderThread sets the stop request before joining. It cannot interrupt an in-flight CUDA kernel or MPI collective.

## Experiment data path

[ExperimentRunner::Run](../DPT.Experiments/src/ExperimentRunner.cpp) validates configuration, prepares the output, starts compute and warms up the GPU. The active reference and seeded loops are inside Run. The file also defines RenderReference and RenderSeed separately. Check the active loops first when changing CSV behavior.

RenderUntil uses partition 0 of 1 and advances renderedSamples until the requested checkpoint. For example, moving from 16 to 32 SPP adds 16 samples per pixel. The CSV interval_render_ms covers only that increment, while cumulative_render_ms includes both intervals. The reference uses its own reset and timing.

[PfmWriter::Write](../DPT.Experiments/src/PfmWriter.cpp) divides sums by counts and writes three floating-point channels per pixel, bottom row first. Apply the viewer’s tone mapping and gamma only for visual comparison. For numerical comparisons, keep both images linear and align their row order.

## Verification checklist

| Test | Expected result |
| --- | --- |
| Run one rank and then three with identical settings. | One window in each run. At the final resolve every pixel should have count 512. Compare linear RGB within a floating-point tolerance. |
| Temporarily set the viewer to 131 × 67 and 35 SPP with batches of 32. | Partial edge tiles render and the two published sample counts are 32 and 35. |
| Close the window mid-render. | The current work may finish before the next stop broadcast. All processes should exit together. |
| Run a small experiment with one seed, levels 16 and 32, and a 64 SPP reference in a fresh directory. | Three PFM files and three CSV data rows. The second seeded checkpoint reuses the first 16 samples. |

For missing shader errors, check the working directory and executable directory for both compiled shader files. For missing tiles, inspect partitionIndex, partitionCount and tileSize across ranks, then inspect the reduced count channel before tone mapping. For poor scaling, verify physical GPU placement before changing tile size.

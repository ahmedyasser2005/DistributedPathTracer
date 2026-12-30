# DistributedPathTracer

A progressive path tracer for Windows that divides an image among MPI processes, traces light paths on NVIDIA GPUs, and displays the combined result in a Direct3D 11 window.

## What problem does it solve?

A pixel in a path-traced image is an estimate of how much light reaches the camera. One random path might hit a bright light while another ends in shadow. Averaging more paths reduces visible noise, but every extra sample costs more ray intersections and lighting calculations.

At the default **1280 × 720 resolution and 512 samples per pixel (SPP)**, a complete render traces **471,859,200 camera paths**, each with up to eight iterations of the tracing loop. Waiting for all of them before seeing the first image makes it hard to judge the scene.

DistributedPathTracer addresses both the amount of work and the wait for feedback. It assigns different parts of the image to different processes, evaluates many pixels concurrently on each GPU, and publishes a preview every 32 SPP. A separate experiment runner saves linear images and timings to study how image quality changes with sampling cost.

![Three ranks render on CUDA and reduce their buffers to rank zero for display](docs/images/architecture.svg)

[Build and run](#build-and-run) · [Fast MPI check](#fast-mpi-check) · [Parallel design](#parallel-and-distributed-design) · [Experiments](#experiments) · [Code walkthrough](docs/CODE.md)

## Build and run

Use Windows x64 with an NVIDIA GPU and compatible driver. The checked-in Visual Studio projects expect the following components.

- Visual Studio with Desktop development with C++, support for the supplied .slnx solution, MSVC v145, and the Windows 10 SDK family.
- CUDA Toolkit with **CUDA 13.5** Visual Studio build customizations. The project files import that version explicitly. If you use another toolkit, update the matching props and targets imports together and check the GPU architectures in [Baseline.props](Baseline.props).
- Microsoft MPI SDK for headers and libraries, plus the MS-MPI runtime for launching processes. Check that MSMPI_INC and MSMPI_LIB64 are set in the build shell.
- A Direct3D 11 desktop session on the machine running rank 0 for the viewer.

Open [DistributedPathTracer.slnx](DistributedPathTracer.slnx), select **Release | x64**, and build the solution. Alternatively, run these commands in a Visual Studio Developer PowerShell from the repository root.

~~~powershell
msbuild .\DistributedPathTracer.slnx /m /p:Configuration=Release /p:Platform=x64
Set-Location .\bin\Release-x64
mpiexec -n 1 .\DistributedPathTracer.exe
~~~

Expect a single window, an initially blank frame, and progress messages from 32 through 512 SPP. The final image stays visible until you close the window. Keep VertexShader.cso and PixelShader.cso next to the executable.

After closing the first run, exercise the multi-process path locally.

~~~powershell
mpiexec -n 2 .\DistributedPathTracer.exe
~~~

**GPU placement matters.** Each process selects CUDA device 0 by default. Two ranks on the same host can compete for the same GPU. For a multi-host run, configure MS-MPI to place one rank on each GPU host, deploy the same build and runtime dependencies on each, and ensure rank 0 has desktop access. To use several GPUs on one host, expose a different device to each process or pass a node-local device index to Compute::Start. Check the startup logs before interpreting timings.

## Fast MPI check

From the repository root on Ubuntu 24.04, run the CPU-only check with GCC 14 and Open MPI.

~~~bash
sudo apt-get update
sudo apt-get install -y g++-14 openmpi-bin libopenmpi-dev
OMPI_CXX=g++-14 ./check.sh
~~~

The [test](tests/mpi_check.cpp) runs with 1, 2, 3 and 4 local MPI processes. Each run checks rank discovery, broadcast, reduction and shutdown. It also calls the same [tile ownership function](DPT.Compute/src/TileOwnership.hpp) as the CUDA kernel and verifies that each of 16 tiles has exactly one owner, including tiles along a partial right edge.

Expect four `PASS` lines. Each run has a 20-second timeout. This check does not compile CUDA or launch the Windows viewer.

[GitHub Actions](.github/workflows/check.yml) runs the check on pushes, pull requests and manual runs. Download the `mpi-check-linux` artifact for the log and, on success, the compiled Linux checker.

## Architecture

| Project | Responsibility |
| --- | --- |
| [DPT.Application](DPT.Application/src/Application.cpp) | Starts MPI, selects the rank role, schedules passes and publishes previews. |
| [DPT.Distributed](DPT.Distributed/src/Distributed.cpp) | Manages MPI startup and shutdown, [rank discovery](DPT.Distributed/src/Process.cpp) and [collectives](DPT.Distributed/src/Collectives.cpp). |
| [DPT.Compute](DPT.Compute/src/Compute.cu) | Manages [GPU memory](DPT.Compute/src/Device.cu) and launches the [path tracing kernel](DPT.Compute/src/Kernels.cuh). |
| [DPT.Platform](DPT.Platform/src/Window.cpp) | Handles Win32 window messages and input. |
| [DPT.Graphics](DPT.Graphics/src/Graphics.cpp) | Uploads the resolved image and presents it through Direct3D 11. |
| [DPT.Core](DPT.Core/include/DPT/Core) | Provides logging, timing and Windows utilities. |
| [DPT.Experiments](DPT.Experiments/src/ExperimentRunner.cpp) | Runs a single-device sampling study and writes PFM images and CSV data. |

## Parallel and distributed design

### 1. MPI partitions the image

Every rank runs the same executable with private memory. This is the **single program, multiple data (SPMD)** model. Rank 0 coordinates the job and also renders its share. Each rank calculates [tile ownership](DPT.Compute/src/TileOwnership.hpp) independently, so no task queue or per-tile messages are needed.

~~~text
tilesPerRow = ceil(width / tileSize)
tileID      = floor(y / tileSize) * tilesPerRow + floor(x / tileSize)
owner       = tileID % worldSize
~~~

![Example of cyclic ownership with numbered tiles across three ranks](docs/images/tiles.svg)

The default 64 × 64 tiles form 20 columns and 12 rows. The bottom row is only 16 pixels high. With three ranks each owns 80 tiles. **Static cyclic scheduling** spreads work across the image, though equal tile counts can still have different costs because paths terminate at different depths.

### 2. CUDA parallelizes pixels

Each process launches a full-image grid of 16 × 16 thread blocks. Threads outside the image or assigned to another rank return immediately. Each remaining thread [traces its pixel’s samples](DPT.Compute/src/RenderPixel.cuh) in a loop and updates one unique location. No atomic additions are needed. A tile describes MPI ownership while a block groups CUDA threads for execution.

The kernel derives random state from the seed, pixel coordinates and absolute sample index. Changing the number of ranks changes ownership while preserving the intended sample sequence. Different hardware and floating-point settings can still affect results.

### 3. Ranks combine each preview

1. Rank 0 broadcasts a stop flag with MPI_Bcast. All ranks either exit the loop or begin the same pass.
2. Each GPU adds the next batch to its persistent accumulation buffer. The host waits for CUDA and downloads the full buffer.
3. For multiple ranks, MPI_Reduce sums four floats per pixel into rank 0. A single rank uses its local copy directly.
4. Rank 0 divides each RGB sum by the sample count and publishes the result. The [pixel shader](DPT.Graphics/src/PixelShader.hlsl) maps each channel with c / (1 + c) and applies gamma correction.

Unowned pixels stay zero. Each reduction therefore assembles a complete **cumulative** image. Adding that result to the previous preview would count earlier samples twice.

### 4. CPU threads keep the window responsive

Rank 0 runs rendering on a background thread while the main thread handles messages and presentation. A mutex protects the framebuffer swap and upload. Atomic flags signal a new frame, completion and cancellation. The UI may skip intermediate previews without losing samples. MPI_THREAD_SERIALIZED allows different threads to call MPI at different times. Closing the window requests cancellation at the next pass boundary.

## Scaling and measurement

Each rank downloads 1280 × 720 × 4 × 4 bytes, about **14.06 MiB per pass**, even if it owns very few tiles. Across 16 passes that is **225 MiB per rank** of device-to-host copies. The same full buffer is the input to each multi-rank reduction. Actual network traffic depends on MPI’s reduction algorithm.

More GPUs can shorten tracing time, but transfers, collective communication, slower ranks and rank 0’s serial work limit speedup. Larger batches reduce communication frequency at the cost of less frequent previews and slower cancellation. Compact tile transfers and dynamic scheduling are possible future improvements.

For a strong-scaling test, keep resolution, seed, SPP and batch size fixed. Repeat runs with 1, 2 and 4 dedicated GPUs where available. Compare median coordinator completion times T(P) and inspect the per-rank CUDA, download and reduction logs. Speedup is T(1) / T(P). Parallel efficiency is speedup / P. Reduction time can include waiting for other ranks. Avoid adding concurrent ranks’ elapsed times.

## Experiments

From the build output directory run the following once, without an MPI launcher.

~~~powershell
.\PathTracerExperiments.exe
~~~

The [default configuration](DPT.Experiments/src/ExperimentRunner.hpp) uses 640 × 360 pixels, a 16,384 SPP reference with seed 9999, and 20 seeds at 16, 32, 64, 128, 256 and 512 SPP. Each seed continues from its previous checkpoint. A complete default run writes 121 images and 121 CSV data rows.

~~~text
StatisticalStudy/Data/
├── render_runs.csv
└── images/
    ├── reference.pfm
    ├── seed_101_spp_16.pfm
    └── ...
~~~

The output directory is relative to the working directory. **Save previous results before rerunning** because the CSV is truncated and matching image names are reused. Timing covers rendering through GPU synchronization, excluding image download and file writing. Compare linear RGB values against the reference to estimate error. Checkpoints from the same seed share samples, so use different seeds when measuring run-to-run variation.

See the [code walkthrough](docs/CODE.md) for configuration locations, buffer contracts, debugging and verification.

## License

[MIT](LICENSE.txt) © 2026 Ahmed Yasser

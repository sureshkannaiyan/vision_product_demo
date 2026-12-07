# Multi-Camera Computer Vision Benchmark

A local benchmark project exploring multi-stream person detection using YOLO11 Nano and a single NVIDIA GPU.

## Important

These are local video-replay experiments, not production CCTV deployment results. All eight simulated streams replay the same sample video; they are not eight independent RTSP camera feeds.

## Latest Eight-Stream Benchmark

Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM).

| Metric | Result |
|---|---:|
| Simulated streams | 8 |
| Detection model | YOLO11 Nano |
| Precision | FP16 |
| Inference resolution | 416 x 416 |
| Target rate per stream | 17.14 FPS |
| Aggregate target rate | 137.12 FPS |
| Test duration | 30.01 seconds |
| Frames produced | 4,119 |
| Frames processed | 4,042 |
| Frames overwritten | 71 |
| Aggregate processed throughput | 134.68 FPS |
| Per-stream processed throughput | Approximately 16.83 FPS |
| Average capture-to-inference-start delay | 10.50 ms |
| Maximum capture-to-inference-start delay | 57.56 ms |
| PyTorch GPU allocator peak | 78.12 MB |

The measured aggregate throughput was approximately 98.2% of the configured aggregate input-rate target during this short replay test.

GPU memory figures are PyTorch allocator statistics, not total system GPU memory usage.

## Hardware

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM
- CPU: Intel Core i7-10750H @ 2.60 GHz
- CPU cores: 6 cores / 12 logical processors
- RAM: 15.83 GB

## Software Environment

- OS: Windows 10 Home Single Language
- Python: 3.13.17
- PyTorch: 2.6.0, CUDA 11.8 build
- NVIDIA driver: 531.14
- CUDA driver reported: 12.1
- Ultralytics: 8.4.230
- OpenCV: 5.1.0

## Repository Structure

`	ext
.
├── .gitignore
├── README.md
└── src/
    ├── async_four_camera_test.py
    ├── fp16_8camera_benchmark.py
    ├── fp16_benchmark.py
    └── resolution_sweep.py







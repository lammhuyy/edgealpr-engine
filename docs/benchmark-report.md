# EdgeALPR Verification & Benchmark Report

Deterministic benchmark and verification summary rendered strictly from stored JSON results in `engine/bench/results/` and committed third-party suppression files in `engine/tests/suppressions/`.

## Hardware & Software Versions

| Host | Arch | CPU | Cores | RAM (MiB) | OS | Kernel | Compiler | ONNX Runtime | GStreamer | Git Commit |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| `fablab-nnlh` | `x86_64` | Intel(R) Core(TM) i9-10900X CPU @ 3.70GHz | 20 | 31878 | Ubuntu 26.04.1 LTS | `7.0.0-48-generic` | c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 | `onnxruntime-linux-x64-1.23.2` | `1.28.2` | `40855a7` |
| `pi5-fabcom` | `aarch64` | Raspberry Pi 5 Model B Rev 1.0 | 4 | 8058 | Debian GNU/Linux 13 (trixie) | `6.18.60+rpt-rpi-2712` | c++ (Debian 14.2.0-19) 14.2.0 | `onnxruntime-linux-aarch64-1.23.2` | `1.26.2` | `2d24e0f` |
| `sandbox` | `x86_64` | Intel(R) Core(TM) i9-10900X CPU @ 3.70GHz | 20 | 31878 | Ubuntu 26.04.1 LTS | `7.0.0-44-generic` | c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 | `onnxruntime-linux-x64-1.23.2` | `1.28.2` | `2d24e0f` |

## Benchmark Results

### Host `fablab-nnlh` — Backend `onnxruntime` (`x86_64`)

- **Test Clip**: `bench_clip.mkv` (`/home/fablabnnlh/edgealpr-engine/engine/bench/bench_clip.mkv`)  
- **Warm-up Excluded**: `5 s` (`untimed_warmup_pass_discarded`)

| Metric | `ocr.gating: on` | `ocr.gating: off` |
| --- | ---: | ---: |
| Frames Produced | 300 | 300 |
| Frames Processed | 300 | 300 |
| Sustained FPS | 457.04 fps | 453.65 fps |
| Measured Wall Time | 0.656 s | 0.661 s |
| End-to-End Latency p50 | 0.356 ms | 0.422 ms |
| End-to-End Latency p95 | 0.438 ms | 0.520 ms |
| End-to-End Latency p99 | 0.479 ms | 0.598 ms |
| Stage 1 Capture (p50 / p95 / p99) | 0.207 / 0.223 / 0.240 ms | 0.203 / 0.219 / 0.235 ms |
| Stage 2 Inference (p50 / p95 / p99) | 0.050 / 0.085 / 0.099 ms | 0.133 / 0.178 / 0.211 ms |
| Stage 3 Output (p50 / p95 / p99) | 0.002 / 0.002 / 0.002 ms | 0.005 / 0.006 / 0.006 ms |
| Process CPU Utilization | 104.27% | 111.08% |
| Host CPU Utilization (All Cores Avg) | 6.32% | 6.52% |
| Peak RSS (`VmHWM`) | 448244 kB | 445548 kB |
| Frame Drops (Pipeline Total) | 0 | 0 |
| Tracker Capacity Drops | 0 | 0 |
| Log Queue Drops | 0 | 0 |
| OCR Calls | 9 | 900 |
| OCR Calls / Frame | 0.0300 | 3.0000 |
| Plate Read Accuracy | 3/3 (100.0%) | 1/3 (33.3%) |
| Valid JSONL Records | 3 | 300 |

#### Per-Core CPU Utilization (`fablab-nnlh` / `onnxruntime`)

| Core | `ocr.gating: on` (%) | `ocr.gating: off` (%) |
| --- | ---: | ---: |
| `cpu0` | 81.40% | 83.53% |
| `cpu1` | 2.41% | 8.24% |
| `cpu2` | 0.00% | 0.00% |
| `cpu3` | 1.18% | 3.49% |
| `cpu4` | 3.49% | 2.33% |
| `cpu5` | 20.93% | 16.47% |
| `cpu6` | 1.19% | 1.18% |
| `cpu7` | 2.35% | 2.35% |
| `cpu8` | 2.35% | 4.65% |
| `cpu9` | 3.49% | 3.49% |
| `cpu10` | 0.00% | 0.00% |
| `cpu11` | 1.16% | 0.00% |
| `cpu12` | 1.16% | 1.16% |
| `cpu13` | 0.00% | 1.15% |
| `cpu14` | 1.18% | 0.00% |
| `cpu15` | 0.00% | 0.00% |
| `cpu16` | 0.00% | 0.00% |
| `cpu17` | 0.00% | 0.00% |
| `cpu18` | 1.16% | 0.00% |
| `cpu19` | 1.16% | 2.30% |

### Host `fablab-nnlh` — Backend `tensorrt-fp16` (`x86_64`)

- **Test Clip**: `bench_clip.mkv` (`/home/fablabnnlh/edgealpr-engine/engine/bench/bench_clip.mkv`)  
- **Warm-up Excluded**: `5 s` (`untimed_warmup_pass_discarded`)

| Metric | `ocr.gating: on` | `ocr.gating: off` |
| --- | ---: | ---: |
| Frames Produced | 300 | 300 |
| Frames Processed | 300 | 300 |
| Sustained FPS | 458.26 fps | 454.12 fps |
| Measured Wall Time | 0.655 s | 0.661 s |
| End-to-End Latency p50 | 0.356 ms | 0.496 ms |
| End-to-End Latency p95 | 0.463 ms | 0.664 ms |
| End-to-End Latency p99 | 1.327 ms | 0.713 ms |
| Stage 1 Capture (p50 / p95 / p99) | 0.207 / 0.219 / 0.240 ms | 0.211 / 0.223 / 0.240 ms |
| Stage 2 Inference (p50 / p95 / p99) | 0.077 / 0.137 / 0.178 ms | 0.252 / 0.332 / 0.356 ms |
| Stage 3 Output (p50 / p95 / p99) | 0.002 / 0.002 / 0.002 ms | 0.003 / 0.006 / 0.007 ms |
| Process CPU Utilization | 105.40% | 116.15% |
| Host CPU Utilization (All Cores Avg) | 6.17% | 6.57% |
| Peak RSS (`VmHWM`) | 687484 kB | 687576 kB |
| Frame Drops (Pipeline Total) | 0 | 0 |
| Tracker Capacity Drops | 0 | 0 |
| Log Queue Drops | 0 | 0 |
| OCR Calls | 9 | 900 |
| OCR Calls / Frame | 0.0300 | 3.0000 |
| Plate Read Accuracy | 3/3 (100.0%) | 1/3 (33.3%) |
| Valid JSONL Records | 3 | 300 |

#### Per-Core CPU Utilization (`fablab-nnlh` / `tensorrt-fp16`)

| Core | `ocr.gating: on` (%) | `ocr.gating: off` (%) |
| --- | ---: | ---: |
| `cpu0` | 69.17% | 64.57% |
| `cpu1` | 31.82% | 31.75% |
| `cpu2` | 2.26% | 2.34% |
| `cpu3` | 2.26% | 0.79% |
| `cpu4` | 3.73% | 2.33% |
| `cpu5` | 3.73% | 3.91% |
| `cpu6` | 0.00% | 1.55% |
| `cpu7` | 0.75% | 13.28% |
| `cpu8` | 2.24% | 0.00% |
| `cpu9` | 0.00% | 0.78% |
| `cpu10` | 0.75% | 0.78% |
| `cpu11` | 0.00% | 0.00% |
| `cpu12` | 1.48% | 1.56% |
| `cpu13` | 1.49% | 1.55% |
| `cpu14` | 0.00% | 0.00% |
| `cpu15` | 0.00% | 0.00% |
| `cpu16` | 1.48% | 3.10% |
| `cpu17` | 0.00% | 0.79% |
| `cpu18` | 2.24% | 3.12% |
| `cpu19` | 2.24% | 0.78% |

### Host `fablab-nnlh` — Backend `tensorrt-fp32` (`x86_64`)

- **Test Clip**: `bench_clip.mkv` (`/home/fablabnnlh/edgealpr-engine/engine/bench/bench_clip.mkv`)  
- **Warm-up Excluded**: `5 s` (`untimed_warmup_pass_discarded`)

| Metric | `ocr.gating: on` | `ocr.gating: off` |
| --- | ---: | ---: |
| Frames Produced | 300 | 300 |
| Frames Processed | 300 | 300 |
| Sustained FPS | 451.62 fps | 454.24 fps |
| Measured Wall Time | 0.664 s | 0.660 s |
| End-to-End Latency p50 | 0.364 ms | 0.549 ms |
| End-to-End Latency p95 | 0.487 ms | 0.680 ms |
| End-to-End Latency p99 | 1.098 ms | 0.746 ms |
| Stage 1 Capture (p50 / p95 / p99) | 0.207 / 0.223 / 0.235 ms | 0.207 / 0.219 / 0.235 ms |
| Stage 2 Inference (p50 / p95 / p99) | 0.077 / 0.145 / 0.178 ms | 0.252 / 0.348 / 0.373 ms |
| Stage 3 Output (p50 / p95 / p99) | 0.002 / 0.002 / 0.002 ms | 0.005 / 0.006 / 0.016 ms |
| Process CPU Utilization | 105.65% | 116.83% |
| Host CPU Utilization (All Cores Avg) | 6.34% | 7.05% |
| Peak RSS (`VmHWM`) | 687400 kB | 687484 kB |
| Frame Drops (Pipeline Total) | 0 | 0 |
| Tracker Capacity Drops | 0 | 0 |
| Log Queue Drops | 0 | 0 |
| OCR Calls | 9 | 900 |
| OCR Calls / Frame | 0.0300 | 3.0000 |
| Plate Read Accuracy | 3/3 (100.0%) | 1/3 (33.3%) |
| Valid JSONL Records | 3 | 300 |

#### Per-Core CPU Utilization (`fablab-nnlh` / `tensorrt-fp32`)

| Core | `ocr.gating: on` (%) | `ocr.gating: off` (%) |
| --- | ---: | ---: |
| `cpu0` | 57.46% | 62.41% |
| `cpu1` | 37.88% | 32.33% |
| `cpu2` | 2.26% | 3.73% |
| `cpu3` | 0.75% | 2.99% |
| `cpu4` | 4.48% | 3.01% |
| `cpu5` | 2.24% | 2.22% |
| `cpu6` | 0.75% | 1.49% |
| `cpu7` | 6.72% | 14.81% |
| `cpu8` | 0.00% | 2.22% |
| `cpu9` | 1.49% | 1.50% |
| `cpu10` | 0.00% | 2.21% |
| `cpu11` | 0.74% | 1.49% |
| `cpu12` | 0.74% | 0.75% |
| `cpu13` | 2.24% | 1.49% |
| `cpu14` | 0.74% | 0.75% |
| `cpu15` | 0.00% | 0.75% |
| `cpu16` | 2.99% | 2.24% |
| `cpu17` | 1.48% | 0.75% |
| `cpu18` | 0.00% | 2.24% |
| `cpu19` | 1.50% | 0.76% |

### Host `pi5-fabcom` — Backend `onnxruntime` (`aarch64`)

- **Test Clip**: `bench_clip.mkv` (`/home/fabcom/edgealpr-engine/engine/bench/bench_clip.mkv`)  
- **Warm-up Excluded**: `5 s` (`untimed_warmup_pass_discarded`)

| Metric | `ocr.gating: on` | `ocr.gating: off` |
| --- | ---: | ---: |
| Frames Produced | 300 | 300 |
| Frames Processed | 300 | 300 |
| Sustained FPS | 170.69 fps | 170.45 fps |
| Measured Wall Time | 1.758 s | 1.760 s |
| End-to-End Latency p50 | 0.598 ms | 0.647 ms |
| End-to-End Latency p95 | 0.713 ms | 0.762 ms |
| End-to-End Latency p99 | 1.131 ms | 1.327 ms |
| Stage 1 Capture (p50 / p95 / p99) | 0.549 / 0.582 / 0.778 ms | 0.549 / 0.598 / 0.811 ms |
| Stage 2 Inference (p50 / p95 / p99) | 0.036 / 0.091 / 0.107 ms | 0.087 / 0.162 / 0.195 ms |
| Stage 3 Output (p50 / p95 / p99) | 0.001 / 0.002 / 0.002 ms | 0.002 / 0.005 / 0.008 ms |
| Process CPU Utilization | 101.00% | 102.34% |
| Host CPU Utilization (All Cores Avg) | 26.89% | 27.16% |
| Peak RSS (`VmHWM`) | 262928 kB | 262928 kB |
| Frame Drops (Pipeline Total) | 0 | 0 |
| Tracker Capacity Drops | 0 | 0 |
| Log Queue Drops | 0 | 0 |
| OCR Calls | 9 | 900 |
| OCR Calls / Frame | 0.0300 | 3.0000 |
| Plate Read Accuracy | 3/3 (100.0%) | 1/3 (33.3%) |
| Valid JSONL Records | 3 | 300 |

#### Per-Core CPU Utilization (`pi5-fabcom` / `onnxruntime`)

| Core | `ocr.gating: on` (%) | `ocr.gating: off` (%) |
| --- | ---: | ---: |
| `cpu0` | 95.16% | 95.16% |
| `cpu1` | 8.06% | 8.06% |
| `cpu2` | 1.64% | 2.16% |
| `cpu3` | 2.16% | 3.74% |

### Host `sandbox` — Backend `onnxruntime` (`x86_64`)

- **Test Clip**: `bench_clip.mkv` (`/home/fablabnnlh/edgealpr-engine/engine/bench/bench_clip.mkv`)  
- **Warm-up Excluded**: `5 s` (`untimed_warmup_pass_discarded`)

| Metric | `ocr.gating: on` | `ocr.gating: off` |
| --- | ---: | ---: |
| Frames Produced | 300 | 300 |
| Frames Processed | 300 | 300 |
| Sustained FPS | 465.59 fps | 464.40 fps |
| Measured Wall Time | 0.644 s | 0.646 s |
| End-to-End Latency p50 | 0.356 ms | 0.397 ms |
| End-to-End Latency p95 | 0.430 ms | 0.471 ms |
| End-to-End Latency p99 | 0.463 ms | 0.582 ms |
| Stage 1 Capture (p50 / p95 / p99) | 0.211 / 0.219 / 0.231 ms | 0.211 / 0.223 / 0.240 ms |
| Stage 2 Inference (p50 / p95 / p99) | 0.046 / 0.083 / 0.101 ms | 0.130 / 0.174 / 0.252 ms |
| Stage 3 Output (p50 / p95 / p99) | 0.002 / 0.002 / 0.002 ms | 0.005 / 0.006 / 0.006 ms |
| Process CPU Utilization | 103.38% | 110.25% |
| Host CPU Utilization (All Cores Avg) | 6.65% | 6.64% |
| Peak RSS (`VmHWM`) | 266676 kB | 266568 kB |
| Frame Drops (Pipeline Total) | 0 | 0 |
| Tracker Capacity Drops | 0 | 0 |
| Log Queue Drops | 0 | 0 |
| OCR Calls | 9 | 900 |
| OCR Calls / Frame | 0.0300 | 3.0000 |
| Plate Read Accuracy | 3/3 (100.0%) | 1/3 (33.3%) |
| Valid JSONL Records | 3 | 300 |

#### Per-Core CPU Utilization (`sandbox` / `onnxruntime`)

| Core | `ocr.gating: on` (%) | `ocr.gating: off` (%) |
| --- | ---: | ---: |
| `cpu0` | 91.36% | 87.36% |
| `cpu1` | 3.80% | 9.20% |
| `cpu2` | 2.47% | 1.16% |
| `cpu3` | 4.88% | 3.49% |
| `cpu4` | 5.00% | 0.00% |
| `cpu5` | 8.64% | 4.65% |
| `cpu6` | 2.47% | 1.14% |
| `cpu7` | 8.75% | 8.14% |
| `cpu8` | 1.22% | 1.16% |
| `cpu9` | 2.47% | 1.16% |
| `cpu10` | 2.44% | 0.00% |
| `cpu11` | 0.00% | 1.15% |
| `cpu12` | 0.00% | 1.14% |
| `cpu13` | 0.00% | 0.00% |
| `cpu14` | 0.00% | 2.33% |
| `cpu15` | 0.00% | 0.00% |
| `cpu16` | 0.00% | 4.60% |
| `cpu17` | 0.00% | 0.00% |
| `cpu18` | 2.53% | 1.15% |
| `cpu19` | 1.25% | 3.49% |

## Verification Outcomes (Sanitizers, Valgrind & `perf stat`)

### Host `pi5-fabcom`

| Check | Status | Project Findings | Details |
| --- | --- | ---: | --- |
| Sanitizers (ASan/UBSan/TSan) | **PASS** | 0 | `asan-ubsan-ort`=pass, `asan-ubsan-gst`=pass, `tsan`=skipped (aarch64 16KB-page 47-bit VMA unsupported by GCC libtsan; TSan verified on x86_64) |
| Valgrind `memcheck` | **PASS** | 0 | unsuppressed=0, definite_leaks=0 B, indirect_leaks=0 B, suppressed_third_party=1747 |
| `perf stat` (Hot Path) | **PASS** | 0 | task_clock=1870.566 ms, context_switches=5409, cycles=4480913581, instructions=8082595177, IPC=1.8038, cache_miss%=0.6891, branch_miss%=0.3822 |

### Host `sandbox`

| Check | Status | Project Findings | Details |
| --- | --- | ---: | --- |
| Sanitizers (ASan/UBSan/TSan) | **PASS** | 0 | `asan-ubsan-ort`=pass, `asan-ubsan-gst`=pass, `tsan`=pass |
| Valgrind `memcheck` | **PASS** | 0 | unsuppressed=0, definite_leaks=0 B, indirect_leaks=0 B, suppressed_third_party=1770 |
| `perf stat` (Hot Path) | N/A | N/A | Not archived on this host |

## Suppressed Third-Party Findings

Project-code findings are fixed in source and never suppressed. Every suppression rule below targets third-party libraries only and carries a one-line justification.

| File | Tool | Rule | Third-Party Library | Justification | Observed Hits |
| --- | --- | --- | --- | --- | --- |
| `lsan.supp` | LSan | `leak:libglib-2.0.so` | GStreamer/GLib | GLib GType/GQuark global tables intentionally leaked once per process by libgobject/libglib. | — |
| `lsan.supp` | LSan | `leak:libgobject-2.0.so` | GStreamer/GLib | GObject type registration structures retained for process lifetime. | — |
| `lsan.supp` | LSan | `leak:libgstreamer-1.0.so` | GStreamer | Plugin registry and static element factory metadata cached globally by libgstreamer-1.0. | — |
| `lsan.supp` | LSan | `leak:libonnxruntime.so` | ONNX Runtime | Prebuilt shared library global static registries retained until dlclose/exit. | — |
| `tsan.supp` | TSan | `race:libonnxruntime.so` | ONNX Runtime | Uninstrumented prebuilt libonnxruntime.so internal threadpool synchronization invisible to TSan. | — |
| `tsan.supp` | TSan | `race:libgstreamer-1.0.so` | GStreamer/GLib | Uninstrumented libgstreamer/libglib internal mutex/atomic operations outside project code. | — |
| `tsan.supp` | TSan | `race:libglib-2.0.so` | GStreamer/GLib | Uninstrumented libglib internal thread-pool and condvar operations. | — |
| `valgrind.supp` | Valgrind memcheck | `glib_gobject_type_register_once` | GStreamer/GLib | One-time GType/GObject quark and class-registry allocations retained until process exit. | pi5-fabcom: 623, sandbox: 649 |
| `valgrind.supp` | Valgrind memcheck | `gstreamer_gst_init_once` | GStreamer/GLib | GLib thread-private and GQuark global tables initialized once by libgstreamer-1.0. | pi5-fabcom: 1096, sandbox: 1097 |
| `valgrind.supp` | Valgrind memcheck | `onnxruntime_global_env_init` | ONNX Runtime | Process-wide Ort::Env and global threadpool/registry allocations held for library lifetime. | pi5-fabcom: 27, sandbox: 23 |
| `valgrind.supp` | Valgrind memcheck | `glib_lib_constructor_init` | GStreamer/GLib | One-time libglib-2.0 shared-library constructor (call_init) allocation on ARM64 Debian Trixie. | pi5-fabcom: 1 |
| `valgrind default.supp` | Valgrind memcheck | `dtv-addr-init` | glibc (Valgrind default.supp) | Dynamic linker (ld.so) thread-local storage DTV allocation in glibc suppressed by Valgrind built-in default.supp. | sandbox: 1 |

## Reproduction Commands

### Raspberry Pi 5 Prerequisites

```bash
sudo apt-get update && sudo apt-get install -y \
  cmake g++ pkg-config python3 valgrind linux-perf \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav
sudo sysctl -w kernel.perf_event_paranoid=1
```

### Build, Benchmark, Verification & Report Commands

```bash
# 1. Build release engine & run CTest suite
./engine/scripts/test.sh release-ort-gst

# 2. Run unattended dual-mode (ocr.gating on/off) benchmark
./scripts/bench.sh --config engine/bench/bench_config.json --video engine/bench/bench_clip.mkv --ground-truth engine/bench/ground_truth.json --warmup-sec 5 --out-dir engine/bench/results

# 3. Run sanitizer, Valgrind memcheck, and perf stat verification
./scripts/verify.sh sanitizers --out-dir engine/bench/results
./scripts/verify.sh valgrind --duration-sec 3 --out-dir engine/bench/results
./scripts/verify.sh perf --video engine/bench/bench_clip.mkv --duration-sec 5 --out-dir engine/bench/results

# 4. Regenerate this report from stored JSON (zero rebuilds)
python3 ./scripts/render_report.py --results-dir engine/bench/results --suppressions-dir engine/tests/suppressions --output docs/benchmark-report.md
```

### Recorded Per-Host Commands

| Host | Run | Recorded Command |
| --- | --- | --- |
| `fablab-nnlh` | benchmark (onnxruntime) | `./scripts/bench.sh --config engine/bench/bench_config.json --video engine/bench/bench_clip.mkv --backend onnxruntime --warmup-sec 5 --intra-op-threads 1 --ground-truth engine/bench/ground_truth.json` |
| `fablab-nnlh` | benchmark (tensorrt-fp16) | `./scripts/bench.sh --config engine/configs/tensorrt_fp16_bench.json --video engine/bench/bench_clip.mkv --backend tensorrt-fp16 --warmup-sec 5 --intra-op-threads 1 --ground-truth engine/bench/ground_truth.json` |
| `fablab-nnlh` | benchmark (tensorrt-fp32) | `./scripts/bench.sh --config engine/configs/tensorrt_fp32_bench.json --video engine/bench/bench_clip.mkv --backend tensorrt-fp32 --warmup-sec 5 --intra-op-threads 1 --ground-truth engine/bench/ground_truth.json` |
| `pi5-fabcom` | benchmark (onnxruntime) | `./scripts/bench.sh --config engine/bench/bench_config.json --video engine/bench/bench_clip.mkv --warmup-sec 5 --intra-op-threads 1 --ground-truth engine/bench/ground_truth.json` |
| `pi5-fabcom` | verify (perf) | `./scripts/verify.sh perf --video engine/bench/bench_clip.mkv --duration-sec 5` |
| `pi5-fabcom` | verify (sanitizers) | `./scripts/verify.sh sanitizers` |
| `pi5-fabcom` | verify (valgrind) | `./scripts/verify.sh valgrind --video engine/tests/fixtures/tiny_test_clip.mkv --duration-sec 10` |
| `sandbox` | benchmark (onnxruntime) | `./scripts/bench.sh --config engine/bench/bench_config.json --video engine/bench/bench_clip.mkv --warmup-sec 5 --intra-op-threads 1 --ground-truth engine/bench/ground_truth.json` |
| `sandbox` | verify (sanitizers) | `./scripts/verify.sh sanitizers` |
| `sandbox` | verify (valgrind) | `./scripts/verify.sh valgrind --duration-sec 3` |

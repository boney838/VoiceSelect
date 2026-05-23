# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

VoiceSelect is a Mac app (not yet built) that lets users hear on-screen text read aloud by pressing a hotkey and clicking a paragraph. Text is extracted via the macOS Accessibility API (AXUIElement) and synthesized on-device using KittenTTS (ONNX-based). The `research/` folder contains Python benchmark scripts used to validate TTS latency before Mac app implementation begins.

## Environment setup

The system Python is externally managed (Python 3.14 on this machine). Always use a venv:

```bash
cd research
python3 -m venv venv
source venv/bin/activate
```

KittenTTS must be installed from the wheel with `--no-deps` to avoid the unresolvable `misaki>=0.9.4` PyPI dependency, then its remaining deps installed manually:

```bash
pip install https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl --no-deps
pip install onnxruntime soundfile numpy huggingface_hub sounddevice espeakng_loader phonemizer num2words spacy
```

## Running benchmarks

```bash
# Main latency benchmark (TTFA + RTF, two playback strategies, saves to benchmark_results.txt)
python benchmark_latency.py

# Test specific models only
python benchmark_latency.py nano micro

# CoreML execution provider benchmark
python benchmark_coreml.py
```

All benchmark results append to `research/benchmark_results.txt` with timestamps.

## Key metrics and their meaning

**TTFA (Time to First Audio):** milliseconds from text input to first audible sound. Target: <150ms feels instant, 150–300ms acceptable, >300ms noticeable.

**RTF (Real-Time Factor):** `wall_time / audio_duration`. RTF < 1.0 means faster than real-time. **Critical distinction:** `benchmark_latency.py` measures RTF including playback time (because `sd.OutputStream.write()` is blocking), making RTF appear ~1.0+ even when synthesis is fast. `benchmark_coreml.py` measures synthesis-only RTF, which is the true synthesis speed (~0.15 for nano-int8 — synthesis is 6.7× faster than real-time).

## Architecture of the benchmark scripts

`benchmark_latency.py` tests two playback strategies:
- **Single-call streaming:** passes full text to `model.generate_stream()`, plays chunks via a producer thread + `OutputStream` consumer. TTFA scales with text length.
- **Pipelined sentences:** splits text at sentence boundaries, synthesizes sentence N+1 in a background thread while sentence N plays via a bounded queue (`maxsize=2`). TTFA is determined by only the first sentence regardless of total text length.

`benchmark_coreml.py` tests execution providers by monkey-patching the ONNX session on a loaded model: `model.model.session = ort.InferenceSession(model_path, providers=[...])`. CoreML EP is currently incompatible with the KittenTTS model (only 38% of graph nodes are CoreML-supported; session init crashes on unsupported output shapes).

## KittenTTS internals (relevant to benchmarks)

- Models download from HuggingFace Hub on first use, cached at `~/.cache/huggingface/hub/`
- `generate_stream(text, voice, speed, clean_text)` — internally calls `chunk_text(max_len=400)` to split before inference, then yields one numpy array per chunk
- `clean_text=False` (default in the public wrapper) skips 26-pass regex preprocessing — use this for plain prose
- Phonemization via `espeak` backend runs per-chunk inside `_prepare_inputs()` and is the dominant TTFA cost
- Available models: `nano-int8` (25MB, fastest), `nano` (56MB), `micro` (41MB), `mini` (80MB, best quality)
- 8 voices: Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo — benchmarks use Luna

## What has been established

- Synthesis RTF ~0.15 for nano-int8 — gapless streaming is viable at all playback speeds including 2×
- CoreML execution provider is incompatible with the current model
- TTFA bottleneck is phonemization (espeak), not ONNX inference
- Remaining optimization tests are documented in `docs/OPTIMIZATION_PLAN.md`

## Planned Mac app architecture

Seven modules (see `docs/PRD.md` for full detail): HotkeyManager, OverlayWindow, TextExtractor (AXUIElement), SpeculativeSynthesizer (pre-synthesizes on hover), TTSEngine (wraps KittenTTS), AudioPlayer (persistent CoreAudio stream), AppController. The Mac app will be written in Swift using the ONNX Runtime native API — the Python code here is research only.

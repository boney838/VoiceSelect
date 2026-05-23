# VoiceSelect

A Mac app that reads on-screen text aloud with a hotkey and click — no drag selection required.

## How it works

1. Press the hotkey to enter TTS mode
2. Hover over any paragraph on screen — it highlights automatically
3. Click to hear it read aloud
4. Press the hotkey again to exit

Text is extracted via the macOS Accessibility API and synthesized on-device using [KittenTTS](https://github.com/KittenML/KittenTTS), a lightweight ONNX-based TTS model.

## Project structure

```
docs/
  PRD.md                 Product requirements
  OPTIMIZATION_PLAN.md   TTS latency optimization test plan
research/
  benchmark_latency.py   Latency benchmark script (TTFA + RTF)
  benchmark_results.txt  Benchmark results log
```

## Status

Early research phase — benchmarking TTS latency and validating architecture before Mac app implementation begins.

## Running the benchmark

```bash
cd research
python3 -m venv venv
source venv/bin/activate
pip install https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl --no-deps
pip install onnxruntime soundfile numpy huggingface_hub sounddevice espeakng_loader phonemizer num2words spacy
python benchmark_latency.py
```

Results are appended to `benchmark_results.txt` after each run.

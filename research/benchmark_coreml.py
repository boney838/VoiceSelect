"""
CoreML Execution Provider benchmark.

Compares ONNX inference using:
  - CPUExecutionProvider   (current baseline)
  - CoreMLExecutionProvider (Apple Neural Engine / GPU)

Everything else is held constant: same model weights, same phonemizer,
same text, same voice. Only the ONNX session provider changes.

Metrics:
  TTFA  — time to first audio chunk (ms)
  RTF   — real-time factor (lower is better; <1.0 means faster than real-time)
  p50 / p95 — percentile latencies across 10 runs
"""

import time
import datetime
import numpy as np
import onnxruntime as ort
from kittentts import KittenTTS

SAMPLE_RATE = 24000
RUNS = 10
LOG_FILE = "benchmark_results.txt"

# Paragraph-length text — the realistic input for VoiceSelect
TEST_TEXT = (
    "The meeting has been rescheduled to Thursday at 2 PM in the main conference room. "
    "Please update your calendars accordingly. "
    "The agenda will cover Q2 results, the product roadmap for the second half of the year, "
    "and a short retrospective on the recent launch."
)

VOICE = "Luna"


def synthesize_to_buffer(model, text, voice):
    """Synthesize text to a numpy array, measuring TTFA and RTF."""
    chunks = []
    ttfa = None
    t_start = time.perf_counter()

    for chunk in model.generate_stream(text=text, voice=voice):
        if ttfa is None:
            ttfa = (time.perf_counter() - t_start) * 1000
        chunks.append(chunk.squeeze().astype(np.float32))

    t_end = time.perf_counter()
    audio = np.concatenate(chunks) if chunks else np.array([])
    audio_duration = len(audio) / SAMPLE_RATE
    wall_time = t_end - t_start
    rtf = wall_time / audio_duration if audio_duration > 0 else 0

    return ttfa, rtf, audio_duration


def run_benchmark(model, label, f):
    line = f"\n  Provider: {label}"
    print(line); f.write(line + "\n")

    # Warm-up run (not recorded)
    synthesize_to_buffer(model, "Hello.", VOICE)

    ttfas, rtfs = [], []
    for i in range(RUNS):
        ttfa, rtf, dur = synthesize_to_buffer(model, TEST_TEXT, VOICE)
        ttfas.append(ttfa)
        rtfs.append(rtf)
        line = f"    run {i+1:2d}: TTFA={ttfa:.0f}ms  RTF={rtf:.3f}  audio={dur:.2f}s"
        print(line); f.write(line + "\n")

    p50_ttfa  = np.percentile(ttfas, 50)
    p95_ttfa  = np.percentile(ttfas, 95)
    avg_rtf   = np.mean(rtfs)
    p95_rtf   = np.percentile(rtfs, 95)

    verdict = "INSTANT" if p50_ttfa < 150 else "ACCEPTABLE" if p50_ttfa < 300 else "NOTICEABLE"
    rt_label = "faster than real-time ✓" if avg_rtf < 1.0 else "SLOWER than real-time ✗"

    summary = (
        f"\n  Results ({label}):\n"
        f"    TTFA  — p50: {p50_ttfa:.0f}ms  p95: {p95_ttfa:.0f}ms  [{verdict}]\n"
        f"    RTF   — avg: {avg_rtf:.3f}  p95: {p95_rtf:.3f}  [{rt_label}]\n"
    )
    print(summary); f.write(summary)
    return avg_rtf, p50_ttfa


def swap_provider(model, providers):
    """Replace the ONNX session on a loaded KittenTTS model with a new provider list."""
    model_path = model.model.model_path
    model.model.session = ort.InferenceSession(
        model_path,
        providers=providers
    )


if __name__ == "__main__":
    MODEL_ID = "KittenML/kitten-tts-nano-0.8-int8"

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LOG_FILE, "a") as f:
        header = (
            f"\n{'#'*60}\n"
            f"CoreML Execution Provider Benchmark\n"
            f"Run at: {timestamp}\n"
            f"Model: {MODEL_ID}\n"
            f"Text: \"{TEST_TEXT[:60]}...\"\n"
            f"Runs: {RUNS} (after 1 warm-up)\n"
            f"Available providers: {ort.get_available_providers()}\n"
        )
        print(header); f.write(header)

        print("\nLoading model...", end=" ", flush=True)
        t0 = time.perf_counter()
        model = KittenTTS(MODEL_ID)
        load_ms = (time.perf_counter() - t0) * 1000
        line = f"done ({load_ms:.0f}ms)"
        print(line); f.write(line + "\n")

        # --- Baseline: CPU only ---
        swap_provider(model, ["CPUExecutionProvider"])
        cpu_rtf, cpu_ttfa = run_benchmark(model, "CPUExecutionProvider", f)

        # --- CoreML ---
        print("\nSwitching to CoreML provider...", end=" ", flush=True)
        swap_provider(model, ["CoreMLExecutionProvider", "CPUExecutionProvider"])
        print("done")
        coreml_rtf, coreml_ttfa = run_benchmark(model, "CoreMLExecutionProvider", f)

        # --- Summary ---
        rtf_improvement   = ((cpu_rtf - coreml_rtf) / cpu_rtf) * 100
        ttfa_improvement  = ((cpu_ttfa - coreml_ttfa) / cpu_ttfa) * 100

        summary = (
            f"\n{'='*60}\n"
            f"Summary\n"
            f"{'='*60}\n"
            f"  RTF:  CPU={cpu_rtf:.3f}  CoreML={coreml_rtf:.3f}  "
            f"({'%.1f' % abs(rtf_improvement)}% {'improvement' if rtf_improvement > 0 else 'regression'})\n"
            f"  TTFA: CPU={cpu_ttfa:.0f}ms  CoreML={coreml_ttfa:.0f}ms  "
            f"({'%.1f' % abs(ttfa_improvement)}% {'improvement' if ttfa_improvement > 0 else 'regression'})\n"
            f"\n  CoreML RTF < 1.0? {'YES — gapless streaming is viable ✓' if coreml_rtf < 1.0 else 'NO — RTF still above 1.0, buffering strategy needed ✗'}\n"
        )
        print(summary); f.write(summary)

    print(f"\nResults appended to {LOG_FILE}")

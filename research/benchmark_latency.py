"""
Latency benchmark for KittenTTS.

Measures two playback strategies:
  1. Single-call streaming  — passes full text to generate_stream(), plays chunks as they arrive
  2. Pipelined paragraphs   — splits text at sentence/paragraph boundaries, synthesizes the
                              next segment in the background while the current one plays,
                              so only the first sentence determines perceived latency

Key metrics:
  TTFA  — time-to-first-audio (ms): how long before the user hears anything
  RTF   — real-time factor: wall time / audio duration (< 1.0 = faster than real-time)
"""

import re
import time
import queue
import threading
import datetime
import numpy as np
import sounddevice as sd
from kittentts import KittenTTS

LOG_FILE = "benchmark_results.txt"
SAMPLE_RATE = 24000

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------

SINGLE_TEXTS = {
    "short":  "Open the file.",
    "medium": "Hello, this is a test of the text to speech system on your Mac.",
    "long":   "One day, a little girl named Lily found a needle in her room. She knew it was difficult to play with it because it was sharp. Lily wanted to use the needle to sew a button on her shirt.",
}

# Multi-paragraph text simulating a typical "selected text" use case
MULTI_PARA_TEXT = (
    "The meeting has been rescheduled to Thursday at 2 PM in the main conference room. "
    "Please update your calendars accordingly.\n\n"
    "The agenda will cover Q2 results, the product roadmap for the second half of the year, "
    "and a short retrospective on the recent launch. Come prepared with your team's numbers.\n\n"
    "Lunch will be provided. Let Sarah know by Wednesday if you have any dietary requirements."
)

MODELS = {
    "nano-int8": "KittenML/kitten-tts-nano-0.8-int8",
    "nano":      "KittenML/kitten-tts-nano-0.8-fp32",
    "micro":     "KittenML/kitten-tts-micro-0.8",
    "mini":      "KittenML/kitten-tts-mini-0.8",
}


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def split_sentences(text):
    """Split text into individual sentences, preserving paragraph breaks as boundaries."""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    sentences = []
    for para in paragraphs:
        # Split on sentence-ending punctuation followed by whitespace
        parts = re.split(r'(?<=[.!?])\s+', para.strip())
        sentences.extend([s.strip() for s in parts if s.strip()])
    return sentences


# ---------------------------------------------------------------------------
# Strategy 1: single-call streaming (baseline)
# ---------------------------------------------------------------------------

def play_streaming_gapless(model, text, voice="Luna"):
    """Pass all text to generate_stream(). TTFA = latency to first chunk of full text."""
    chunk_queue = queue.Queue()
    ttfa_ref = [None]
    t_start = time.perf_counter()

    def producer():
        for chunk in model.generate_stream(text=text, voice=voice):
            audio = chunk.squeeze().astype(np.float32)
            if ttfa_ref[0] is None:
                ttfa_ref[0] = (time.perf_counter() - t_start) * 1000
            chunk_queue.put(audio)
        chunk_queue.put(None)

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()

    all_chunks = []
    with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while True:
            chunk = chunk_queue.get()
            if chunk is None:
                break
            stream.write(chunk.reshape(-1, 1))
            all_chunks.append(chunk)

    thread.join()
    t_end = time.perf_counter()
    total_audio = np.concatenate(all_chunks) if all_chunks else np.array([])
    audio_duration = len(total_audio) / SAMPLE_RATE
    rtf = (t_end - t_start) / audio_duration if audio_duration > 0 else 0
    return ttfa_ref[0], rtf, audio_duration


# ---------------------------------------------------------------------------
# Strategy 2: pipelined sentence-level playback
#
# Architecture:
#   synthesizer thread — works through sentences sequentially, puts (sentence_index, audio)
#                        into a bounded look-ahead queue (maxsize=2 keeps memory bounded
#                        while staying one sentence ahead during playback)
#   playback loop      — drains the queue and writes to a persistent OutputStream
#
# Result: TTFA = latency of the first sentence only, regardless of total text length.
#         Each subsequent sentence is ready before (or just as) the previous one ends.
# ---------------------------------------------------------------------------

def play_pipelined(model, text, voice="Luna"):
    """
    Split text into sentences. Synthesize sentence N+1 while sentence N plays.
    TTFA reflects only the first sentence, making long texts feel instant.
    """
    sentences = split_sentences(text)
    if not sentences:
        return None, 0, 0
    if len(sentences) == 1:
        return play_streaming_gapless(model, text, voice)

    # Bounded queue: synthesizer stays at most 2 sentences ahead of playback
    audio_queue = queue.Queue(maxsize=2)
    ttfa_ref = [None]
    t_start = time.perf_counter()

    def synthesizer():
        for sentence in sentences:
            chunks = []
            for chunk in model.generate_stream(text=sentence, voice=voice):
                audio = chunk.squeeze().astype(np.float32)
                if ttfa_ref[0] is None:
                    ttfa_ref[0] = (time.perf_counter() - t_start) * 1000
                chunks.append(audio)
            if chunks:
                audio_queue.put(np.concatenate(chunks))
        audio_queue.put(None)

    thread = threading.Thread(target=synthesizer, daemon=True)
    thread.start()

    all_chunks = []
    # Keep the OutputStream open across all sentences — no gap between them
    with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while True:
            audio = audio_queue.get()
            if audio is None:
                break
            stream.write(audio.reshape(-1, 1))
            all_chunks.append(audio)

    thread.join()
    t_end = time.perf_counter()
    total_audio = np.concatenate(all_chunks) if all_chunks else np.array([])
    audio_duration = len(total_audio) / SAMPLE_RATE
    rtf = (t_end - t_start) / audio_duration if audio_duration > 0 else 0
    return ttfa_ref[0], rtf, audio_duration


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(f, msg):
    print(msg)
    f.write(msg + "\n")


def ttfa_label(ms):
    if ms is None:
        return "N/A"
    if ms < 150:
        return f"{ms:.0f}ms [INSTANT]"
    if ms < 300:
        return f"{ms:.0f}ms [ACCEPTABLE]"
    return f"{ms:.0f}ms [NOTICEABLE]"


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

def benchmark_single(model, model_key, texts, voice="Luna", runs=3, f=None):
    log(f, "\n  --- Strategy: single-call streaming ---")
    for label, text in texts.items():
        ttfas, rtfs = [], []
        log(f, f"\n  [{label}] \"{text[:55]}{'...' if len(text) > 55 else ''}\"")
        for run in range(runs):
            ttfa, rtf, dur = play_streaming_gapless(model, text, voice=voice)
            ttfas.append(ttfa)
            rtfs.append(rtf)
            log(f, f"    run {run+1}: TTFA={ttfa_label(ttfa)}  RTF={rtf:.3f}  audio={dur:.2f}s")
        avg_ttfa = np.mean(ttfas)
        avg_rtf  = np.mean(rtfs)
        log(f, f"    avg  TTFA={ttfa_label(avg_ttfa)}  RTF={avg_rtf:.3f} ({'faster' if avg_rtf < 1 else 'SLOWER'} than real-time)")


def benchmark_pipelined(model, model_key, text, voice="Luna", runs=3, f=None):
    sentences = split_sentences(text)
    log(f, f"\n  --- Strategy: pipelined ({len(sentences)} sentences) ---")
    log(f, f"  Text: \"{text[:55]}...\"")
    ttfas, rtfs = [], []
    for run in range(runs):
        ttfa, rtf, dur = play_pipelined(model, text, voice=voice)
        ttfas.append(ttfa)
        rtfs.append(rtf)
        log(f, f"    run {run+1}: TTFA={ttfa_label(ttfa)}  RTF={rtf:.3f}  audio={dur:.2f}s")
    avg_ttfa = np.mean(ttfas)
    avg_rtf  = np.mean(rtfs)
    log(f, f"    avg  TTFA={ttfa_label(avg_ttfa)}  RTF={avg_rtf:.3f} ({'faster' if avg_rtf < 1 else 'SLOWER'} than real-time)")


def benchmark_model(model_key, model_id, voice="Luna", runs=3, f=None):
    log(f, f"\n{'='*60}")
    log(f, f"Model: {model_key}  ({model_id})")
    log(f, f"{'='*60}")

    print("  Loading model...", end=" ", flush=True)
    f.write("  Loading model... ")
    t0 = time.perf_counter()
    model = KittenTTS(model_id)
    load_ms = (time.perf_counter() - t0) * 1000

    # Warm-up: run a dummy inference so ONNX JIT-compiles the graph.
    # Without this, the first real inference is always slower.
    print(f"{load_ms:.0f}ms  Warming up...", end=" ", flush=True)
    f.write(f"{load_ms:.0f}ms  Warming up... ")
    list(model.generate_stream(text="Hello.", voice=voice))
    warmup_ms = (time.perf_counter() - t0) * 1000 - load_ms
    print(f"{warmup_ms:.0f}ms")
    f.write(f"{warmup_ms:.0f}ms\n")

    benchmark_single(model, model_key, SINGLE_TEXTS, voice=voice, runs=runs, f=f)
    benchmark_pipelined(model, model_key, MULTI_PARA_TEXT, voice=voice, runs=runs, f=f)

    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    selected = {"nano-int8": MODELS["nano-int8"], "mini": MODELS["mini"]}
    if len(sys.argv) > 1:
        selected = {k: MODELS[k] for k in sys.argv[1:] if k in MODELS}

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LOG_FILE, "a") as f:
        header = (
            f"\n{'#'*60}\n"
            f"KittenTTS Latency Benchmark\n"
            f"Run at: {timestamp}\n"
            f"Models: {list(selected.keys())}\n"
            f"Runs per test: 3\n"
            f"TTFA target: <150ms INSTANT | 150-300ms ACCEPTABLE | >300ms NOTICEABLE\n"
        )
        print(header)
        f.write(header)

        for model_key, model_id in selected.items():
            benchmark_model(model_key, model_id, f=f)

        log(f, "\nDone.")

    print(f"\nResults saved to {LOG_FILE}")

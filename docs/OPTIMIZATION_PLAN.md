# KittenTTS Optimization Testing Plan

## Context

We're building a Mac app that reads selected text aloud. The goal is perceived instant playback — the user triggers TTS and hears audio within ~150ms. The benchmark script (`benchmark_latency.py`) currently tests two strategies (single-call streaming vs pipelined sentences) and measures TTFA + RTF.

Exploration of the KittenTTS source revealed several things the current benchmark doesn't isolate:
- `generate_stream()` already splits text internally via `chunk_text(max_len=400)` — our sentence splitter adds another layer on top
- `clean_text` defaults to `False` in the public wrapper — preprocessing overhead may not be active in current tests
- Phonemization (`espeak` backend) happens per-chunk inside `_prepare_inputs()` and is likely a significant cost
- Opening `sd.OutputStream` per utterance adds 30–80ms that could be eliminated
- We only report averages; p95 latency matters more for perceived smoothness

---

## Tests to add to benchmark_latency.py

### Test 1 — Cold vs warm start
**Why:** Validates how much the warm-up inference actually helps.  
**How:** Load model with no warm-up. Synthesize "medium" text to a buffer (no audio). Record cold TTFA. Run again immediately. Record warm TTFA. Log delta.

### Test 2 — clean_text=True vs False
**Why:** The preprocessor runs 26 regex passes — for plain prose this is wasted work.  
**How:** Run `play_streaming_gapless()` with each value, 3 runs each. Report TTFA delta.

### Test 3 — Persistent OutputStream vs per-utterance
**Why:** Opening an audio stream has OS-level latency (~30–80ms on macOS).  
**How:** Open one `sd.OutputStream` before the test loop, write all utterances to it, close at end. Compare TTFA to current per-utterance approach.

### Test 4 — Our sentence splitter vs model-native chunking
**Why:** `generate_stream()` already chunks text internally. Our extra split layer may be redundant for short sentences.  
**How:** Compare pipelined (our splitting) vs single-call (model's own chunking) on multi-paragraph text. Check if our splitter actually reduces TTFA.

### Test 5 — All models with percentile stats
**Why:** Average TTFA hides variance. Users notice p95 (the bad cases). Need all 4 models compared.  
**How:** 10 runs per test. Report p50, p95, min, max alongside avg.

### Test 6 — Combined "best settings"
**Why:** This is the final answer — what TTFA is achievable with all optimizations combined.  
**How:** Warm model + persistent stream + `clean_text=False` + pipelined. Run on multi-paragraph text. If TTFA < 150ms → instant playback is achievable.

---

## File to modify
`/Users/boney/Documents/KittenTTS/benchmark_latency.py`

## How to run when ready
```bash
cd /Users/boney/Documents/KittenTTS
source venv/bin/activate
python benchmark_latency.py
```

Results are written to `benchmark_results.txt` in the same folder.

## Success criteria
- Cold TTFA noticeably higher than warm → warm-up is worth doing at app launch
- Persistent stream TTFA lower than per-utterance → keep stream open in the Mac app
- "Best settings" TTFA < 150ms → ship with those settings

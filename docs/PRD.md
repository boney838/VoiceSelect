# PRD: VoiceSelect — Mac Text-to-Speech Overlay App

## Problem Statement

Reading long-form content on a Mac — articles, documentation, emails, web pages — requires sustained visual attention. There is no native way to have arbitrary on-screen text read aloud without either using a clunky screen reader that takes over the whole system, or manually copying text and pasting it into a separate TTS tool. The existing macOS "Speak Selection" feature requires manually selecting text with the cursor before triggering speech, breaking reading flow. Users who want to listen to content while resting their eyes, multitasking, or managing reading fatigue have no fast, non-intrusive path to do this.

---

## Solution

VoiceSelect is a Mac menubar app that lets users have any on-screen paragraph read aloud with two actions: press a hotkey and click. When the hotkey is held, a transparent overlay activates and automatically highlights paragraph-level text blocks as the user hovers over the screen — no drag selection required. Clicking a highlighted paragraph triggers near-instant speech playback. The paragraph is read aloud in full, sentence by sentence, with no gaps. Releasing the hotkey dismisses the overlay silently.

The TTS engine runs entirely on-device using a lightweight ONNX model (KittenTTS), is pre-warmed at app launch, and uses speculative synthesis — beginning to generate audio the moment a paragraph is highlighted, before the user even clicks — so that perceived latency is near zero.

---

## User Stories

1. As a user, I want to press a hotkey and have a paragraph-selection overlay appear immediately, so that I can start selecting text without switching apps or using the mouse to drag.
2. As a user, I want paragraph-level text blocks to highlight automatically as I hover over them, so that I do not need to manually select text character by character.
3. As a user, I want the highlighted region to snap to the logical paragraph boundary, so that I always get a complete, meaningful unit of text rather than a partial sentence.
4. As a user, I want to click a highlighted paragraph and hear it start playing within a moment, so that the interaction feels responsive and natural.
5. As a user, I want the paragraph to play smoothly from start to finish without gaps or stutters between sentences, so that listening feels natural rather than robotic.
6. As a user, I want to release the hotkey to dismiss the overlay silently, so that I can return to normal use without any extra steps.
7. As a user, I want the app to work across Chrome, Safari, Mail, Notes, and other standard macOS apps, so that I am not limited to a specific application.
8. As a user, I want the overlay to be fully transparent and non-intrusive, so that it does not obscure the content I am trying to read.
9. As a user, I want the paragraph highlight rectangle to appear instantly on hover with no visible lag, so that the overlay feels like a native part of the OS.
10. As a user, I want synthesis to begin speculatively the moment I hover over a paragraph, so that by the time I click, audio is already partially or fully prepared.
11. As a user, I want the app to be available from the menubar, so that it is always accessible without cluttering my Dock.
12. As a user, I want the TTS model to be loaded and warmed at app launch, so that the first use of the feature is just as fast as subsequent uses.
13. As a user, I want audio to play through my default output device, so that it works correctly whether I am using speakers, headphones, or AirPods.
14. As a user, I want playback to stop immediately if I press the hotkey again or click outside a paragraph, so that I can interrupt reading at any time.
15. As a user, I want the app to correctly handle paragraphs that contain numbers, currencies, and abbreviations, so that they are spoken naturally rather than character by character.
16. As a user, I want the highlight rectangle to update smoothly as I move between paragraphs, so that the interaction feels fluid rather than jumpy.
17. As a user, I want the selected voice to sound natural and clear, so that listening to long paragraphs is not fatiguing.
18. As a user, I want the app to consume minimal CPU when the overlay is not active, so that it does not impact performance of my other apps.
19. As a user, I want the app to work on Apple Silicon Macs, so that I get the best possible performance on modern hardware.
20. As a user, I want in-progress playback to be cleanly cancelled when I hover to a new paragraph and click, so that the previous paragraph does not bleed into the new one.
21. As a user, I want headings to be treated as a single readable unit, so that I can quickly listen to a section heading without it being merged into the paragraph below it.
22. As a user, I want the overlay to be dismissible by pressing Escape in addition to releasing the hotkey, so that I have a clear exit if something goes wrong.
23. As a user, I want the app to request only the minimum required permissions (Accessibility access), so that I do not feel my privacy is being compromised.
24. As a user, I want to be guided through granting Accessibility permission on first launch, so that setup is straightforward.
25. As a user, I want the highlight rectangle to have a subtle, legible visual style that works on both light and dark backgrounds, so that it is visible regardless of the page I am reading.

---

## Implementation Decisions

### Modules

**HotkeyManager**
Registers a global hotkey using the CGEvent tap API. Manages a binary mode state: inactive and active. Emits activate and deactivate events that the AppController listens to. Handles edge cases where the hotkey is held for an extended duration without a click.

**OverlayWindow**
A transparent, full-screen, click-through NSWindow that sits above all other windows at the appropriate window level. Tracks NSMouseMoved events while active. Renders a single highlight rectangle at the bounds of the currently hovered AX element. Emits hover-changed and click events to the AppController. The window is shown and hidden in response to HotkeyManager events rather than being created and destroyed each time, to avoid window-creation latency.

**TextExtractor**
Queries the macOS Accessibility API (AXUIElement) to find the paragraph-level element under a given screen coordinate. Walks up the AX element tree from the hit-tested element until it finds a node with role AXStaticText, AXTextArea, or equivalent paragraph-level role. Returns the element's string value and its on-screen bounding rectangle. Handles graceful fallback when the application under the cursor does not expose an accessible text hierarchy (returns nil rather than crashing).

**TTSEngine**
Wraps the KittenTTS ONNX model. Manages the full model lifecycle: download on first run, load into memory at app launch, and warm-up inference to JIT-compile the ONNX graph. Exposes a single synthesis interface that accepts a plain text string and returns a stream of audio chunks. Internally splits text into sentence-level segments using punctuation-aware sentence boundary detection before passing to the model, so that the first sentence's audio is available to the AudioPlayer as quickly as possible. Uses the nano-int8 model variant as the default for lowest latency. Does not apply the model's built-in text preprocessor (clean_text=False) for plain prose; applies it only when the text contains numeric patterns.

**SpeculativeSynthesizer**
Mediates between TextExtractor hover events and the TTSEngine. When a new paragraph is hovered, immediately begins synthesizing its first sentence in a background thread. Maintains a cancellation token so that if the user moves to a different paragraph before clicking, the in-progress synthesis is cleanly abandoned and a new one begins. When the user clicks, either serves the already-synthesized audio immediately (if ready) or hands off the in-progress synthesis stream to the AudioPlayer without interruption. Uses a bounded buffer so that speculative work does not accumulate unboundedly.

**AudioPlayer**
Maintains a persistent CoreAudio output stream that is opened at app launch and kept alive for the duration of the app's lifetime. Accepts audio chunks via a thread-safe queue and writes them continuously to the stream, achieving gapless playback across sentence boundaries. Exposes play, stop, and drain interfaces. When stop is called, flushes the queue and writes silence to prevent audio artifacts.

**AppController**
The top-level orchestrator. Wires all module events together: HotkeyManager activate → show OverlayWindow; hover-changed → TextExtractor lookup → SpeculativeSynthesizer.speculate; click → SpeculativeSynthesizer.confirm → AudioPlayer.play; HotkeyManager deactivate → hide OverlayWindow + AudioPlayer.stop.

### Architectural Decisions

- The TTS model is loaded eagerly at app launch, not on first use, so that the first hotkey activation is as fast as all subsequent ones.
- The audio output stream is kept persistently open rather than opened per utterance, eliminating 30–80ms of OS stream-initialization latency from every click.
- Speculative synthesis begins on hover, not on click, using the UX time gap between hotkey press and paragraph selection as free computation time.
- Sentence splitting happens before synthesis so that audio for the first sentence is available while subsequent sentences are still being generated, enabling gapless paragraph playback even on hardware where the model's real-time factor is above 1.0.
- Text extraction uses the Accessibility API exclusively — no OCR, no screen capture — to get clean text with correct paragraph boundaries and accurate bounding rectangles.
- The overlay window is a persistent object shown and hidden rather than created and destroyed, to keep hotkey-to-overlay latency near zero.
- All synthesis work happens off the main thread. The main thread is reserved for UI updates only.

### Key Metrics

- TTFA (Time to First Audio): target < 150ms from click to first audible sound
- RTF (Real-Time Factor): target < 1.0 so synthesis stays ahead of playback
- Overlay response latency: target < 16ms (one frame) from hover to highlight update
- Model load + warm-up time: acceptable at app launch, not user-facing

---

## Testing Decisions

Good tests for this app test observable external behaviour — what the module emits or returns given a defined input — not internal implementation details like which private methods were called or how the synthesis thread is structured. Tests should not depend on audio hardware being present; audio output modules should accept an injectable output sink in tests.

**HotkeyManager**
Test that activate and deactivate events fire correctly in response to simulated key events. Test that the mode state toggles correctly and does not double-fire on key repeat.

**OverlayWindow**
Test that the window appears and disappears in response to show and hide calls. Test that hover events at known screen coordinates emit the correct hover-changed events. Test that the highlight rectangle updates when a new coordinate is provided and clears when no coordinate is active.

**TextExtractor**
Test paragraph extraction against a mock AX hierarchy that simulates Chrome's accessibility tree structure. Test that the module walks up to the correct paragraph-level ancestor when given a deeply nested child element. Test graceful nil return when the element under the cursor has no accessible text. Test bounding rectangle accuracy against known element frames.

**SpeculativeSynthesizer**
Test that a speculate call followed by a confirm call within the synthesis window returns pre-computed audio. Test that a speculate call followed by a new speculate call before confirm correctly cancels the first synthesis and starts a new one. Test that confirm after cancellation does not return stale audio. Test that the bounded buffer discards excess speculative work rather than growing unboundedly.

**TTSEngine**
Test that the model warms correctly and that the second synthesis call is faster than the first cold call. Test that sentence splitting produces the correct number of segments for multi-sentence input. Test that the audio stream for a known input produces non-empty float32 audio data at 24kHz. Test that clean_text is applied when input contains numeric patterns and skipped for plain prose.

**AudioPlayer**
Test with an injectable audio sink that play writes chunks to the sink in order. Test that stop flushes the queue and does not write further chunks. Test that gapless stitching produces a single continuous audio buffer when two chunks are played sequentially. Test that calling play while already playing replaces the queue rather than stacking.

**AppController**
Integration test the full flow: simulate a hotkey activate event, a hover event at a known coordinate pointing at a mock text block, a click event, and verify that the AudioPlayer sink receives non-empty audio data. Test that a second hotkey activate while audio is playing stops playback.

---

## Out of Scope

- Sentence-level granularity for text selection — only paragraph-level snapping is supported in this version
- Support for apps that do not expose an Accessibility API hierarchy (e.g. apps using non-standard rendering)
- Custom voice selection or voice configuration in the UI
- Multi-language TTS — English only
- Saving or exporting audio output
- Reading PDFs, images, or scanned documents (no OCR)
- Continuous reading across multiple paragraphs without re-clicking
- Speed control (faster/slower playback rate)
- Mobile or cross-platform support

---

## Further Notes

- The KittenTTS benchmark results (in benchmark_results.txt) show the current RTF for nano-int8 is ~1.07–1.3, meaning synthesis is marginally slower than real-time. An optimization plan exists (OPTIMIZATION_PLAN.md) to test whether persistent OutputStream, warm-up, and clean_text=False bring RTF below 1.0. These optimizations should be validated before the AudioPlayer architecture is finalised, as RTF < 1.0 enables true chunk-level streaming whereas RTF > 1.0 requires sentence-level buffering with a head start.
- The speculative synthesis approach is only viable because of the deliberate hover-then-click UX. If the UX changes to a single-click model, speculative synthesis must be dropped and TTFA will increase accordingly.
- Accessibility permission is required. The app must handle the case where permission is denied gracefully and guide the user to System Settings > Privacy & Security > Accessibility.
- The overlay window must use NSEvent.addGlobalMonitorForEvents rather than a standard responder chain, since it needs to receive events while other apps are in focus.

# audio.cpp Candidate

## Purpose

- Holds the one opt-in CUDA audio.cpp Qwen3-TTS candidate container: engine,
  copied Voice Studio, and staged BF16 model assets.

## Local Contracts

- Never share port `8881`, container lifecycle, image, model assets, or profiles with
  `qwen3-tts-faster`; never manage Groxaxo on `8882`.
- Keep `qwen3-tts-base-f16.json` on original BF16 0.6B and 1.7B checkpoints.
  Do not switch this initial candidate to Q8 or another reduced-weight variant.
- Native incremental PCM is staged as an opt-in candidate mode for the original
  raw 0.6B and 1.7B Base checkpoints and is not promoted until live proof. Both models require independent multi-chunk,
  prompt-cancellation, stale-tail, and clean-recovery validation while remaining
  mutually exclusive under the single-resident supervisor. Progressive buffered
  phrase PCM and complete WAV remain selectable rollback/fallback paths; this
  candidate does not replace or change the Faster default.
- Claim native incremental PCM only when live status advertises it and the
  supervisor consumes an engine-owned `speech.decode_mode` SSE event from the
  same upstream iterator before committing downstream headers or relaying PCM.
  A separate direct transport validation must observe at least two nonempty PCM
  chunks. The supervisor may return
  `X-TTS-Streaming-Mode: native-incremental-pcm` only after that proof; a mode
  mismatch, PCM/done before proof, or EOF fails closed. Never synthesize a
  native label from request metadata. Automated transport validation does not prove
  speaker-loopback suppression or human double-talk preservation; those remain
  physical microphone/output-device tests owned by the user.
- Before headers go out the supervisor also needs proof that the engine is
  producing blocks, reported in `X-TTS-Native-Engine-Chunk-Proof`. A request
  that carries the lifecycle pair keeps `two-distinct-sse-delta-events`
  exactly: two nonempty engine deltas are consumed first. Any other request
  may release headers on the engine's own label of block 0 (`seq`, `frames`,
  `phase` on `speech.audio.delta`): `engine-attested-first-block` when the
  phase is `first` (emitted while the talker is still generating) and
  `engine-attested-single-block` when it is `final` (an utterance shorter than
  one block). A missing label, another `seq`, or a byte count that contradicts
  `frames` falls back to two deltas. Never derive the label from request
  fields or from HTTP read sizes.
- Because headers can go out on the first block, a built-in profile's first
  block must hold at least as much audio as its second block takes to
  generate, or a player that starts at the first byte runs dry. Low Latency is
  therefore 3 first / 8 steady frames (revision 3): with 2 frames the 1.7B
  model left a gap of about 70 ms. Built-ins are replaced from the product
  defaults whenever the saved profile document is read, so a saved selection
  of `low-latency` follows the new value; custom profiles and a response's
  frozen tuning snapshot keep the values they were saved or frozen with.
- audio.cpp lazy loading retains models. Use `supervisor.py` so only one model
  process/config is active; model switches must stop the old child first and
  must reject GPU-busy or insufficient-VRAM conditions before a load.
- Keep load and synthesis GPU guards distinct: model loads require full
  checkpoint headroom, while synthesis checks post-load free VRAM and
  utilization without counting the resident model against itself.
- The Studio may persist candidate-only GPU admission mode (`enforced`,
  `custom`, or explicit `disabled`) under its private `/voices` volume. Custom
  values can reduce coexistence reserves; disabled mode only bypasses the
  preflight and must visibly warn that CUDA OOM remains possible.
- Keep `qwen3_tts.mem_saver=true` for buffered-only deployments and set it to
  `false` only while native incremental PCM is enabled. Expose named lifecycle events
  through both the supervisor log and model status. An unexpected child exit
  is `evicted/error`, not a normal unload.
- Native development moves the one-time lazy decoder cost into an explicit,
  private load warmup. Do not report the
  model `loaded` until the discarded PCM stream completes or a truthful
  skipped/failed result is recorded. Bound warmup time, release the child on
  cancellation, allow same-model retry after skip/failure, suppress warmup from
  normal generation metrics, and reject queued requests whose engine epoch is
  stale after a switch.
- The Docker engine stage has no visible host GPU. Its first CMake configure
  must receive `CUDAARCHS=86` for this RTX 3080 Laptop candidate rather than
  inheriting nvcc's fallback architecture. The pinned engine exposes no
  supported CUDA-graph runtime toggle, so status must report its graph mode as
  engine-default/uncontrolled and must not advertise a cosmetic A/B switch.
- Native clone caches may reuse immutable encoded reference conditioning,
  speaker embeddings, and bounded host-side static prompt material keyed by the
  paired transcript/reference identity. No talker KV state is cached between
  phrases: the clone prompt adds the phrase text to the reference-code rows, so
  every request prefills its whole prompt in one batched pass. Do not bring back
  row-by-row replay of prompt rows; it cost one graph run per row (about 2 s for
  an 18 s reference). `qwen3_tts.talker_prefix_cache_slots` keeps its name but
  only sizes the host-side prompt material cache; it defaults to zero and
  `mem_saver` always disables it. Generated speech state stays request-local.
  Native first-PCM latency remains a measured gate.
- The supervisor sets `qwen3_tts.voice_prompt_cache_slots` at engine start
  (`AUDIO_CPP_VOICE_PROMPT_CACHE_SLOTS`, default 4, range 1 to 16). With the
  engine's default of one, alternating voices re-encode their reference on the
  CPU for every request (about 0.45 s per second of reference). Do not lower the
  default without measuring alternation. `POST /v1/voices/prepare` runs the same
  admission, reference pairing and tuning resolution as a speech request, speaks
  one short private utterance, discards the audio, and reports timings only;
  its status event carries no reference audio, text or hash. `POST
  /v1/voices/profiles` returns the new voice's `id` and `voice` beside the
  inventory.
- Remote access is a separate listener (container port 8082) that wraps the
  same app in `RemoteAccessGate`; the local port (8080) never checks a key and
  no middleware is added to the app. The gate fails closed: 503 unless remote
  access is switched on and a key exists, 401 without a valid `Authorization:
  Bearer` key (constant-time comparison of SHA-256 digests), 403 for any route
  not in `REMOTE_ALLOWED_ROUTES`. Keep that list to speech, read-only status
  and model load; never add voice creation, change, deletion or selection,
  reference-audio download, unload, or a settings route to it without the
  user's decision. Store only the key's hash, return the key once, and keep it
  out of events and status. Only the local server drives the app lifespan
  (`lifespan="off"` on the remote one), and a failed remote bind must not stop
  the local port. Compose publishes every port on `127.0.0.1` by default; the
  remote port alone may be opened with `AUDIO_CPP_REMOTE_BIND`.
- Hardening from the security review of the remote port; keep all of it. The
  remote listener runs h11 (16 KB cap on the request head; httptools has none),
  `limit_concurrency`, a short keep-alive and no access log (a refused request's
  target would otherwise be written whole to an unbounded log). The gate caps
  request bodies, allows two remote synthesis requests at a time, and marks the
  request as remote (`REMOTE_REQUEST`): remote callers get no event list and may
  load a model but not replace one in use. `GET /v1/voices/profiles` is not
  remote (it carries transcripts and notes of saved voices). `speech()` drops
  engine-only fields a caller must not set (`voice_ref` is a file path).
  `POST /control/remote-access` requires `application/json`. The local port and
  the Voice Studio host check `Host` against `LOCAL_ALLOWED_HOSTS` (DNS
  rebinding); `host.docker.internal` must stay in it for clients in other
  containers. Compose bounds the container log. Known and not fixed here:
  `nvidia-smi` and engine waits still run on the event loop; a connection that
  never completes a request head is only bounded by the connection limit.
- Take selection is opt-in and must stay off by default: without a request
  field, header or the server-wide switch, a speech request makes one engine
  call and returns the same bytes and headers as before. `take_selection` is
  always removed from the payload before the engine sees it. It applies only
  to clone requests with `response_format: "pcm"` and short text, never to
  a request that pins the engine epoch and supervisor instance, and never to
  the full-quality WAV path. Takes go through the normal request path one at a
  time, so every existing check, the generation lock and the outcome record
  still apply. A selected response is labelled
  `X-TTS-Streaming-Mode: buffered-take-selection` and carries no
  `X-TTS-Native-*` header: whole takes were generated first, so it must not
  claim incremental delivery. Take 1 keeps the request's seed. Scoring lives in
  `take_selection.py` (numpy and the standard library only; the image has no
  torch) and mirrors the engine's speaker encoder front end; keep the two in
  step. Calibrations are kept in memory only, so a voice that is never saved
  leaves nothing on disk. The defaults (pitch band, similarity margin) come
  from a replay against takes a listener approved; change them only with new
  listening evidence.
- The speaker encoder graph must match the reference's frame count exactly.
  Its pooling averages over every graph frame, so a reused larger graph changes
  the speaker embedding and breaks seed reproducibility for that voice.
- The text projection runs on the host for every text token of a request.
  Keep its weights converted once at load and the per-output update loop: it
  vectorizes and keeps each output's summation order, so the values equal the
  plain dot product. Upstream's per-call conversion and scalar chain cost about
  10 ms per text token on the 1.7B model, which made first audio grow with the
  length of the text (it looked like a cost of the generation cap, which is
  derived from the text). `prompt_embed_ms` reports this stage.
- A closed client connection ends generation within one talker frame on the
  streamed and the non-streamed path: the HTTP server installs a peer-closed
  probe for `/v1/audio/speech` and the talker asks it once per frame. Streamed
  speech responses also get the 30 s send timeout live ingest has, so a client
  that stops reading cannot pin the model. The probe treats a half-closed
  request socket as gone, so a client must keep its connection open until the
  response ends.
- The engine reports `prompt_rows`, `prompt_embed_ms`, `prompt_prefill_ms`, `prompt_import_ms`,
  `first_frame_ms` and (streams) `stream_decoder` in `speech.generation` and as
  `X-AudioCPP-*` headers on completed responses. The supervisor relays them
  unchanged into request outcomes and response headers; they are optional so
  an older engine still works.
- `/health`, `/control/status`, and candidate inventory expose a new random
  `supervisorInstanceId` together with `engineEpoch`. Realtime phrase requests
  that carry expected lifecycle values require the complete pair and reject 409
  on either mismatch; strip both private admission fields before every engine
  forward. The nonce makes a supervisor restart stale even if its numeric epoch
  resets to the same value.
- Full-ICL reference audio and its transcript are an indivisible conditioning
  pair. A reference-duration limit may apply only to an explicitly stored
  cropped audio excerpt with its exact matching transcript; otherwise retain
  the complete pair and report the requested and effective duration truthfully.
- Candidate clone inventory exposes a content revision and length-delimited
  SHA-256 content hash for the actual full-ICL reference/excerpts. A response
  may submit its frozen clone snapshot with exact encoded reference material;
  validate its ID/revision/hash and use those bytes instead of reopening the
  mutable profile slot, then strip the private snapshot before the engine call.
- Both raw model decoders declare `sliding_window: 72` over 8 transformer
  layers, so the decoder reaches hundreds of frames back; 25 frames is only
  upstream's chunk overlap. Native streaming therefore defaults to the
  `offline_matched` stream decoder: the transformer stage runs over the offline
  decode's own window and only the vocoder stage is limited to new frames plus
  its exact look-back, so a block equals the offline decode of the same codes
  up to float rounding. Keep that equality; do not window the transformer to
  save time. `left_context_frames` stays in profiles for compatibility and
  applies only to the previous `windowed` decoder, selectable per request with
  `qwen3_tts.stream_decoder=windowed` as a rollback.
- Upload every graph input before every run. The graph allocator keeps only
  outputs alive: it frees an input after its last consumer and gives the memory
  to later nodes. The speech decoder and the reference encoder used to upload
  positions and the attention mask once at build time, so each run after a
  graph's first used overwritten values. Any new graph input needs the same
  per-run upload, or it must be allocated outside the graph allocator.
- The batched prefill graph is as long as the prompt. It uses the graph
  allocator: everything read back after the run (logits, last hidden, each
  layer's K/V and the tensors they view) is marked as an output and its inputs
  are uploaded before every run. Allocating every tensor of its context
  instead kept each intermediate alive and cost about 1.1 GB of GPU memory on
  the 1.7B model.
- Normalize Gradio's `seed=-1` random-seed sentinel by omitting `seed` at the
  audio.cpp boundary; audio.cpp accepts only unsigned explicit seed values.
- The actual editable Studio is the copied Gradio app at `/voice-studio/`. Keep the root HF Realtime
  page separate for later streaming/integration testing; never relabel it as
  Voice Studio.
- `gradio_voice_studio.py` is the recovered Faster-side copy, adapted only at
  its candidate boundary: preserve its orange custom Studio surface and full
  clone/library/playground layout. Keep model controls visible; Base model
  load/switch/unload are routed through the single-resident supervisor, while
  unsupported candidate modes remain visibly disabled with an explanation.
- Seed Playground profile dropdown choices from the private persistent library
  at app construction and synchronize them on Library load/refresh; Gradio
  validates callback values against server-side choices before handlers run.
- The candidate Dockerfile uses `VOICE_STUDIO_SOURCE_REV` immediately before
  the copied Studio source so a source-only Studio repair refreshes final image
  layers without rebuilding CUDA or re-staging model checkpoints.
- The Playground live surface uses same-origin candidate proxies for microphone,
  VAD, cancellation, llama.cpp turn flow, progressive phrase PCM, and buffered
  playback. Keep its phrase diagnostics/tuning local to the Studio and do not
  use it for native first-chunk benchmarks.
- A frozen Studio response reads its lifecycle, clone snapshot, tuning, and any
  terminal audio outcome through explicit same-origin no-store routes only.
  Snapshot reads are GET-only where applicable; a native stream failure may use
  its exact opaque request ID to report a limited/error/cancelled outcome, then
  cancels that response's remaining phrases and playback without switching TTS
  provider or delivery mode.
- Native Playground playback uses one turn-scoped AudioWorklet queue, releases
  after the selected first block only (`first_block_frames * 80 ms`), and uses
  steady-block cadence only for bounded underrun re-priming. It remains
  continuous across phrases and clears queued/stale PCM on cancellation.
  Selected profile look-ahead and
  flush settings own phrase dispatch; legacy browser-local phrase values may
  not silently override them or split incomplete text mid-word.
- Buffered phrase PCM is the stable Playground default even when the candidate
  native override is enabled. Native incremental PCM remains an explicit
  experimental selection until separate live latency, RTF, continuity,
  cancellation, and listening gates pass for the resident raw Base model.
- Buffered phrase PCM keeps the selected profile's sampler and phrase-queue
  policy but runs one completed `offline_full` engine decode per phrase. It
  must report `buffered-fallback` as its delivery mode and result-derived
  `offline-full-decoder` proof; never run the native block loop and hide it
  behind a completed response.
- Keep the live widget's LLM connection separate from Diagnostics & tuning.
  Voice Studio and HF Realtime expose the candidate profile selector,
  native-streaming status and controls, and delivery/latency metrics against
  the fixed model-native PCM16/24 kHz output contract. Disable native-only block
  controls when native streaming is unavailable and report native, buffered fallback, or
  non-streaming delivery truthfully; never imply an adjustable model bitrate.
- Persist the Studio's non-secret LLM, microphone, VAD, phrase, input-format,
  and input-rate settings atomically in the private `/voices` volume. API keys
  remain browser-only; normalize a bare llama.cpp server URL to
  `/v1/chat/completions` before the container proxy relays a turn.
- Streaming microphone turns use AudioWorklet mono PCM capture. Apply pre-roll
  and VAD boundaries to PCM buffers and emit a complete PCM16 RIFF/WAV for each
  accepted turn. WAV is the lossless default; optional MP3 320 kbps conversion
  happens server-side and llama.cpp metadata must match the actual bytes.
- Non-streaming always uses one complete native WAV master. WAV/PCM return that
  master or its raw frames; other formats are one final high-quality conversion
  with clear container-versus-codec status, never multiple user outputs.
- Live native and buffered phrase requests share candidate-owned, request-local
  generated-codec-frame limits, distinct from wall-clock deadlines. A cap or
  error is never successful EOS or a complete exported clip. Engine cycle
  telemetry is observation-only, not an acoustic degeneration classifier.
  Keep the content-free outcome lookup bounded (256 requests, ten minutes),
  no-store, and keyed by server-generated opaque IDs. It explains failures
  after raw PCM headers without putting metadata into PCM or retrying synthesis.
  Offline Full WAV keeps its existing engine capacity and quality policy.
- Non-streaming Full WAV is an independent offline-full-decoder Quality policy:
  streaming block, context, look-ahead, flush, and session overrides are
  inactive and must not leak between Full WAV and streaming modes.
- Require result-derived `X-AudioCPP-Qwen3-Decode-Mode: offline-full-decoder`
  proof for every Voice Studio Full Quality request. Missing or contradictory
  proof is a hard upstream error; never silently accept an older streaming
  decoder for a non-streaming request.
- Full Quality creates one 24 kHz PCM16 WAV master, then exposes WAV, raw PCM,
  FLAC, MP3, AAC, and Opus as final exports. Keep explicit uint32 seeds active;
  blank, null, and Gradio `-1` request engine randomness.
- Tuning selections are canonical and independent for `voice-studio` and
  `realtime`. Temporary overrides are page-session-only, built-ins are
  immutable, custom-profile imports are conflict-safe, and Save As creates a
  new revisioned custom profile rather than overwriting an existing ID.
- For repaired live rollouts, build `Dockerfile.overlay` explicitly: it compiles
  the pinned patched engine and copies the new binary plus control/UI sources
  onto the retained model-bearing base. Recreate only Compose project
  `audio-cpp` with `--no-build`; select current or rollback through
  `AUDIO_CPP_IMAGE`, preserve the named `/voices` volume, and never use
  `down -v`.
- A source-only live recovery may use `Dockerfile.runtime-overlay` only when its
  base image already carries the validated native engine hash asserted by that
  Dockerfile. It must also verify both embedded BF16 model trees, replace only
  supervisor/Studio/HF runtime sources, and retain `Dockerfile.overlay` as the
  clean pinned-engine rebuild path.

# qwen3tts-audiocpp

Run Qwen3-TTS voice cloning locally through a CUDA-accelerated audio.cpp
backend and a complete browser-based Voice Studio. This project is for people
who want to create and manage reusable voices, compare the raw 0.6B and 1.7B
Base models, export finished audio, or evaluate low-latency speech without
assembling the engine, model files, API, and interface themselves.

Everything runs in one isolated container: the audio.cpp engine, both original
BF16 Base checkpoints, the orange Gradio Voice Studio, and a Hugging Face
Realtime integration test page. Only one model is loaded on the GPU at a time.

> **Development status:** full-quality offline synthesis and buffered phrase
> playback remain the dependable paths. Native model-incremental PCM is an
> opt-in experimental mode with a buffered rollback path. The included AEC3
> echo-control work still needs physical speaker-loopback and human double-talk
> validation before it should be treated as production-ready.

## What you can do

- Create Base voice clones from a reference WAV and its exact transcript.
- Edit, rename, select, import, export, and delete persistent voice profiles.
- Switch between the original, unquantized Qwen3-TTS 0.6B and 1.7B Base
  checkpoints without loading both at once.
- Generate full-quality WAV, raw PCM, FLAC, MP3, AAC, or Opus output from one
  completed offline decode.
- Compare Quality, Balanced, Low Latency, and custom synthesis profiles while
  keeping Voice Studio and Realtime selections independent.
- Evaluate native 24 kHz PCM16 blocks as the model generates them, or return to
  buffered phrase PCM without changing checkpoints.
- Exercise microphone capture, browser VAD, cancellation, llama.cpp turn flow,
  continuous PCM playback, and echo-control diagnostics from the bundled test
  surfaces.
- Use an OpenAI-compatible speech API alongside model, voice, profile, tuning,
  health, and lifecycle endpoints. It is local-only by default; an optional
  key-protected port lets agents on other devices use the speech routes.

## Is it a fit?

This repository is a good fit when you want local Qwen3-TTS Base cloning on an
NVIDIA GPU and are comfortable running Docker. The documented quick path is
tested with Windows, PowerShell, Docker Desktop, and GPU-enabled Linux
containers.

You need:

- an NVIDIA GPU and driver configuration that Docker can access;
- Docker Desktop with Docker Compose;
- enough local storage and download bandwidth for both raw BF16 checkpoints,
  CUDA layers, and build layers; and
- enough GPU headroom for your chosen TTS model plus anything else you run at
  the same time.

The project does not ship quantized checkpoints. Memory use, first-audio time,
and real-time factor vary by GPU, model, reference, text, and concurrent GPU
work. The 0.6B model is the lighter comparison point; the 1.7B model generally
requires more headroom. A single-resident supervisor always stops the previous
audio.cpp model before starting the other one.

## Quick start on Windows

The first build compiles the pinned audio.cpp engine and downloads both Qwen3
Base checkpoints. Run these commands in PowerShell:

```powershell
git clone --branch development https://github.com/Omni-NexusAI/qwen3tts-audiocpp.git
Set-Location qwen3tts-audiocpp

docker build `
  -f integrations/audio-cpp/Dockerfile `
  -t local/audio-cpp-qwen3-tts-voice-studio:native-development `
  .

$env:AUDIO_CPP_IMAGE = 'local/audio-cpp-qwen3-tts-voice-studio:native-development'
docker compose `
  -p audio-cpp `
  -f integrations/audio-cpp/compose.candidate.yml `
  -f integrations/audio-cpp/compose.native.yml `
  --profile audio-cpp-candidate `
  up -d --no-build audio-cpp-candidate
Remove-Item Env:AUDIO_CPP_IMAGE
```

The engine is compiled for CUDA architecture `86` (RTX 30-series) by default.
For another GPU generation, add
`--build-arg AUDIO_CPP_CUDA_ARCHITECTURES=<value>` to the `docker build`
command.

Open [http://127.0.0.1:8891/voice-studio/](http://127.0.0.1:8891/voice-studio/),
choose a model under **Settings & candidate model controls**, and click
**Load selected model**. Loading is explicit: starting or recreating the
container does not leave a model resident automatically.

You can confirm the service before generating audio:

```powershell
Invoke-RestMethod http://127.0.0.1:8890/health
Invoke-RestMethod http://127.0.0.1:8890/v1/backend/models
```

The quick start above enables experimental native PCM so it can be selected.
Buffered phrase PCM stays the Studio's default playback mode until native
streaming passes its latency, continuity, cancellation, and listening gates. To
run only the dependable buffered/offline runtime, omit the native override:

```powershell
$env:AUDIO_CPP_IMAGE = 'local/audio-cpp-qwen3-tts-voice-studio:native-development'
docker compose `
  -p audio-cpp `
  -f integrations/audio-cpp/compose.candidate.yml `
  --profile audio-cpp-candidate `
  up -d --no-build --no-deps --force-recreate audio-cpp-candidate
Remove-Item Env:AUDIO_CPP_IMAGE
```

The named voice-library volume survives this recreation. Do not use
`docker compose down -v`: `-v` removes the persisted clone, profile, and Studio
settings library.

## Using Voice Studio

### 1. Load one model

Use the model controls to load either:

- `qwen3-tts-0.6b-base-bf16`; or
- `qwen3-tts-1.7b-base-bf16`.

Switching terminates the old engine process before the new process starts.
**Unload model** releases the TTS model completely. The optional GPU admission
guard can enforce or customize preflight headroom; its default is Disabled so
one chat LLM and one audio.cpp model can intentionally coexist. The
single-resident rule is enforced in every guard mode.

### 2. Create a voice clone

Open **Create > Voice Clone (Base)**, provide a reference recording and the
exact words spoken in that recording, then save the profile. Audio and
transcript are treated as one conditioning pair. A reference-duration limit is
used only when the profile contains a shorter audio excerpt with its own exact
excerpt transcript; otherwise synthesis keeps the complete pair.

CustomVoice preset checkpoints and VoiceDesign checkpoints are not included.
Their tabs remain visible but unavailable so the interface does not imply
support that the Base-only backend does not provide.

### 3. Choose an output path

Voice Studio keeps offline and streaming behavior separate:

| Mode | Behavior | Output |
| --- | --- | --- |
| **Non-streaming (Full Quality)** | One complete offline decoder pass using the dedicated Quality sampler policy | WAV, PCM, FLAC, MP3, AAC, or Opus |
| **Native incremental PCM** | Experimental model-level chunks relayed and played as they arrive | Raw 24 kHz PCM16 |
| **Buffered phrase PCM** | Completes each phrase before PCM playback; retained as the streaming rollback | Raw 24 kHz PCM16 |

Full Quality never inherits streaming block sizes, phrase timing, or temporary
streaming overrides. Its completed 24 kHz PCM16 WAV is the master: WAV is
returned unchanged, PCM is extracted without re-encoding, FLAC is lossless,
MP3 and AAC use 320 kbps final encodes, and Opus uses 256 kbps without
resampling or downmixing.

Native playback uses one continuous AudioWorklet queue across the assistant
turn, starts after the selected first block, and rejects late audio after
cancellation. If native mode is not enabled at runtime, the interface labels
the result as buffered fallback rather than calling it native streaming.

### 4. Tune quality and latency

The built-in **Quality**, **Balanced**, and **Low Latency** profiles are
versioned defaults. Clone a built-in before editing it. Voice Studio and the
Realtime test page share the profile definitions but persist separate active
selections, so changing one surface does not silently change the other.

Profiles expose only runtime-safe controls:

- active raw model requirement;
- maximum reference duration, effective only for a matched excerpt pair;
- first and steady native PCM block sizes;
- text look-ahead and safe phrase-flush timing;
- temperature, top-k, top-p, repetition penalty, and optional uint32 seed; and
- decoder context, kept for compatibility. It only affects the previous
  `windowed` stream decoder; the default `offline_matched` decoder reproduces
  the offline decode block by block and ignores it.

Output transport stays fixed at model-native
24 kHz PCM16. x-vector-only cloning and runtime crossfade are unavailable and
are not forwarded to audio.cpp.

## Realtime test page

The container root at [http://127.0.0.1:8891/](http://127.0.0.1:8891/) is a
separate Hugging Face Realtime integration surface. It can connect microphone
capture and a local OpenAI-compatible multimodal LLM endpoint to the audio.cpp
candidate, then show phrase, TTS, playback, reference-pairing, GPU, and echo
diagnostics.

This page is for integration testing, not a claim that browser acoustic echo
cancellation is finished. It bundles a WebRTC AEC3 AudioWorklet/WASM path, but
silence-at-mic speaker playback, physical device delay, and simultaneous human
speech still require real speaker-loopback validation on each device pair.

## API

The API listens only on `http://127.0.0.1:8890`; its OpenAI-compatible base URL
is `http://127.0.0.1:8890/v1`.

Useful endpoints include:

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Runtime capabilities, active model, GPU policy, and native-mode status |
| `GET /v1/models` | Both bundled model IDs and current selection |
| `GET /v1/backend/models` | Model lifecycle and single-resident status |
| `POST /v1/backend/models/switch` | Load or switch the active model |
| `POST /v1/backend/models/unload` | Release the current model |
| `GET /v1/voices` | Live candidate-local Base clones |
| `GET /v1/voices/profiles` | Editable voice-profile inventory |
| `POST /v1/voices/prepare` | Prepare a clone reference ahead of its first phrase; returns timings, no audio |
| `GET /v1/tuning/profiles` | Built-in and custom tuning definitions |
| `POST /v1/tuning/resolve` | Resolve effective profile behavior and inactive fields |
| `POST /v1/audio/speech` | OpenAI-style speech synthesis and native/buffered PCM |
| `POST /v1/audio/voice-clone` | Full-quality offline clone synthesis in all six formats |
| `GET /v1/audio/outcomes/{id}` | Final result of one speech request, by its `X-TTS-Request-Id` |
| `GET /control/status` | Model state, load timing, engine epoch, recent events, and GPU guard |
| `GET`/`POST /control/remote-access` | Remote access switch and API key (local port only) |
| `GET`/`POST /control/take-selection` | Short-phrase take selection settings (local port only) |

After replacing `PROFILE_ID` with a live clone ID and loading the selected
model, this PowerShell request writes a complete full-quality WAV:

```powershell
$body = @{
  model = 'qwen3-tts-1.7b-base-bf16'
  input = 'The local voice service is ready.'
  voice = 'clone:PROFILE_ID'
  response_format = 'wav'
  stream = $false
} | ConvertTo-Json

Invoke-WebRequest `
  -Uri http://127.0.0.1:8890/v1/audio/speech `
  -Method Post `
  -ContentType 'application/json' `
  -Body $body `
  -OutFile output.wav
```

For native delivery, send `stream: true` with `response_format: "pcm"` to
`/v1/audio/speech`. The response is headerless signed 16-bit little-endian mono
PCM at 24 kHz, so the client must consume chunks incrementally and supply those
format parameters during playback. `stream: false` plus `response_format: "pcm"`
is the separately labeled buffered fallback.

Reference-pairing headers report source duration, requested limit, used
duration, whether the limit was applied, pairing type, and delivery mode. They
never include the transcript content.

## Diagnostics and failure reporting

- Every speech response carries an opaque `X-TTS-Request-Id`. After audio has
  been delivered, `GET /v1/audio/outcomes/{id}` reports whether that request
  `completed`, was `cancelled`, hit its length `limited` cap, or ended in
  `error`. Outcomes hold no text or audio, expire after ten minutes, and at
  most 256 are kept.
- Live native and buffered phrases are bounded by a per-request frame cap
  sized from the text and by a 180-second wall-clock deadline. A request that
  reaches the cap without a natural end fails with `generation-limit`; it is
  never returned as a complete clip.
- Responses carry `X-TTS-Engine-Epoch` and `X-TTS-Supervisor-Instance-Id`. A
  client may send `expected_engine_epoch` and
  `expected_supervisor_instance_id` so a request is refused when the model was
  reloaded or the service restarted in between.
- A client may freeze the exact clone reference for a whole reply by sending a
  `clone_snapshot`, and the exact tuning by sending `tuning.effective` with its
  `profile_revision`.
- When a client disconnects, the service drops its engine request and releases
  its generation lock. A native stream stops at the engine's next audio block;
  a buffered phrase already running inside the engine finishes there first.

## Known limitations

- Only Qwen3-TTS Base full-ICL voice cloning is enabled. CustomVoice,
  VoiceDesign, and x-vector-only clone modes are unavailable.
- Native PCM is experimental and requires the explicit Compose override.
- Runtime crossfade is fixed at zero; decoder continuity comes from the
  model-required causal context and complete codec-frame boundaries.
- AEC3 physical speaker-loopback suppression and double-talk preservation are
  not yet validated across real microphone/output-device pairs.
- The initial self-contained build is large because it compiles CUDA code and
  embeds both unquantized checkpoints.
- GPU guard thresholds are admission checks, not guarantees against contention
  from other applications after synthesis starts.
- Performance comparisons against other TTS backends depend on hardware and
  workload; this project does not promise a universal speedup.

## Short-phrase take selection (opt-in)

Very short phrases ("Okay.", "Got it.") often come out in a voice that is not
the clone: with so little text the model picks a delivery, and no seed or
sampler setting prevents it. Take selection trades latency for the right voice
on those phrases. It is **off by default**.

When a request asks for it, the server finishes a whole take, checks it against
the voice's own reference, and sends it if it passes. If it fails, it generates
another take with a different seed, up to three, and sends the best one.

- **The check** uses the model's own speaker encoder (take against reference)
  and the take's median pitch against the reference's median pitch (from 7
  semitones below to 4.5 above). Both are derived from each voice's reference,
  so nothing is tuned to one voice.
- **Ask per request:** `"take_selection": true` in the body (or
  `{"max_takes": 2}`), or the header `X-TTS-Take-Selection: on`. `false` / `off`
  opts one request out.
- **Or for every short request:** the Voice Studio switch, or `POST
  /control/take-selection` with `{"apply_to_all": true}`; for clients that
  cannot send extra fields. Other settings: `max_takes` (1 to 5), `max_chars`
  (default 40), `max_added_seconds` (default 2: no new take is started once selection has run that long).
- **Applies to:** cloned voices, `response_format: "pcm"` (streamed or not),
  text of at most `max_chars` characters. Everything else is delivered exactly
  as before and says why in `X-TTS-Take-Selection: skipped-<reason>`
  (`long-text`, `format`, `pinned-engine`, `not-a-clone`, `calibrating`,
  `unavailable`).
- **What it costs:** nothing is sent until a take is finished, so the phrase
  starts later. Measured on the 1.7B model over six short phrases: first sound
  about 0.3 s without it; with it, 0.5 to 1.1 s at the median and 0.7 to 1.5 s
  on average (up to about 3 s), because a third to a half of requests need a
  second or third take.
- **What the response says:** `X-TTS-Take-Selection: applied`, `-Takes`,
  `-Picked`, `-Passed`, `-Similarity`, `-Pitch-Hz`, `-Elapsed-Ms`; `X-TTS-Seed`
  is the picked take's seed; `X-TTS-Streaming-Mode: buffered-take-selection`.
  The outcome record and a `take-selection` status event list every take tried.
- **Seeds:** take 1 uses the request's own seed, so a first take that passes is
  the audio the request would have produced anyway; later takes use seeds
  derived from it, so a seeded request is reproducible.
- **First use of a voice:** the first eligible request for a voice is delivered
  the normal way (`skipped-calibrating`) while its reference is measured in the
  background (about one second, kept in memory only). `POST
  /v1/voices/prepare` does that measurement up front.
- **Limits:** it does not fix one-word phrases such as "Yes." reliably, and it
  does nothing about tone differences between full sentences.

## Remote access (other devices)

By default nothing outside this machine can reach the server. To let an agent
on another device use it, the server has a second, gated port for the speech
API only.

1. In Voice Studio, open **Remote access (other devices)**, tick **Allow remote
   devices** and press **Apply**. A key is created and shown once; only its
   SHA-256 is stored (`/voices/remote_access.json`). The same is available on
   the local port: `POST /control/remote-access` with `{"enabled": true}`,
   `{"generate_key": true}` or `{"revoke_key": true}`. A key can also be supplied
   as `AUDIO_CPP_REMOTE_API_KEY`; it still has to be switched on.
2. Publish the port beyond this machine: set `AUDIO_CPP_REMOTE_BIND=0.0.0.0` in
   the compose environment and recreate the container. That opens host port
   `8894` (`AUDIO_CPP_REMOTE_PORT`) on the home network and on a Tailscale
   address alike. A host firewall may also need an inbound rule for that port.
3. Point the client at `http://<this machine's address>:8894/v1` and give it
   the key as its API key (`Authorization: Bearer <key>`).

The remote port answers 503 while remote access is off or has no key, 401
without a valid key, and 403 for anything outside this list: `POST
/v1/audio/speech`, `POST /v1/audio/voice-clone`, `GET /v1/audio/outcomes/{id}`,
`GET /health`, `GET /control/status`, `GET /v1/models`, `GET
/v1/backend/models`, `GET /v1/voices`, `GET /v1/tuning/profiles`, `POST /v1/tuning/resolve`, `POST
/v1/backend/models/switch`. Creating, changing, deleting or selecting voices,
downloading a voice's reference audio, unloading, and every settings route stay
on the local port, as does Voice Studio.

Limits on the remote port: request bodies up to 16 MB, two speech requests at a
time (further ones get 429), 32 connections, request line and headers up to
16 KB. A remote caller can ask for a model to be loaded but cannot replace one
that is in use, and does not see the server's recent-event list.

**What `0.0.0.0` really opens.** Docker Desktop on Windows installs a firewall
rule that allows inbound connections to its published ports on Private *and*
Public networks. Publishing on `0.0.0.0` therefore exposes the port on every
network the machine joins, including public Wi-Fi. To keep it to trusted
networks, block it on Public networks (administrator PowerShell):
`New-NetFirewallRule -DisplayName "Qwen3-TTS remote speech port 8894 (block on
public networks)" -Direction Inbound -Action Block -Protocol TCP -LocalPort 8894
-Profile Public`, or publish on one address only (for example the machine's
Tailscale address).

The keyless local ports accept requests only when the `Host` header names this
machine (`127.0.0.1`, `localhost`, `host.docker.internal`; add more with
`AUDIO_CPP_LOCAL_ALLOWED_HOSTS`), which stops a web page from reaching them by
re-pointing its own hostname at 127.0.0.1.

The port speaks plain HTTP. Over Tailscale the traffic is encrypted by the
tailnet; on an ordinary home network the key and the audio are not. Browser
pages on other devices cannot call it directly (no CORS).

## Operations and rollback

The container is intentionally separate from FasterQwen3TTS and Groxaxo. It
publishes ports `8890` and `8891` on loopback only (and the optional remote
port `8894`, also on loopback until `AUDIO_CPP_REMOTE_BIND` is set), uses the
Compose project name
`audio-cpp`, and stores user state in the named
`speech-to-speech-audio-cpp-voice-library` volume.

Inspect it with:

```powershell
docker compose `
  -p audio-cpp `
  -f integrations/audio-cpp/compose.candidate.yml `
  --profile audio-cpp-candidate `
  ps

docker logs audio-cpp-qwen3-tts-voice-studio
```

To return from native mode to the buffered runtime while keeping the same
image and data, recreate through the regular candidate file only:

```powershell
$env:AUDIO_CPP_IMAGE = 'local/audio-cpp-qwen3-tts-voice-studio:native-development'
docker compose `
  -p audio-cpp `
  -f integrations/audio-cpp/compose.candidate.yml `
  --profile audio-cpp-candidate `
  up -d --no-build --no-deps --force-recreate audio-cpp-candidate
Remove-Item Env:AUDIO_CPP_IMAGE
```

For a retained pre-native recovery image, select the rollback tag explicitly:

```powershell
$env:AUDIO_CPP_IMAGE = 'local/audio-cpp-qwen3-tts-voice-studio:rollback-pre-native-profile-fix-20260805'
docker compose `
  -p audio-cpp `
  -f integrations/audio-cpp/compose.candidate.yml `
  --profile audio-cpp-candidate `
  up -d --no-build --no-deps --force-recreate audio-cpp-candidate
Remove-Item Env:AUDIO_CPP_IMAGE
```

That rollback tag is an operational recovery convention, not an artifact a
fresh clone downloads automatically. Keep at most one deliberate rollback and
never remove an image that a container references.

Existing deployments can use `integrations/audio-cpp/Dockerfile.overlay` to
compile the current pinned engine and copy only the binary and control-plane
sources onto a validated model-bearing base image. The overlay avoids
downloading the checkpoints again; it is not the first-install path. Its base
image has no default: pass `--build-arg AUDIO_CPP_BASE_IMAGE=<tag>` and
`--build-arg AUDIO_CPP_BASE_IMAGE_ID=<image id>`. When only the Python or
browser sources changed, `integrations/audio-cpp/Dockerfile.runtime-overlay`
replaces just those, and refuses to build unless the base image's engine binary
matches its recorded SHA-256.

## Development

The image pins audio.cpp commit
`238ab6a9e321c17de8e120559f57efeedaeb1345` and applies one reviewable Qwen3
native-PCM patch. A multi-stage CUDA build keeps compiler tooling and source
metadata out of the runtime image. Identical tokenizer weights shared by the
two model directories are stored once through internal symlinks without
changing checkpoint data or runtime math.

The main implementation boundaries are:

- `integrations/audio-cpp/`: Docker packaging, engine patch, single-resident
  supervisor, Voice Studio, profile persistence, and contract tests;
- `web/hf-realtime-voice/`: the bundled Realtime test surface and browser audio
  worklets; and
- the named `/voices` volume: persistent clones, tuning definitions, and
  non-secret Studio settings. API keys remain browser-session-only.

Representative checks are:

```powershell
python -m py_compile `
  integrations/audio-cpp/supervisor.py `
  integrations/audio-cpp/profile_library.py `
  integrations/audio-cpp/gradio_voice_studio.py `
  web/hf-realtime-voice/server.py

python -m pytest integrations/audio-cpp/tests
node --check web/hf-realtime-voice/main.js
node --test integrations/audio-cpp/tests/studio_playback.test.mjs
```

Keep engine changes pinned and patch-parity tested. Validate 0.6B and 1.7B
sequentially, preserve the buffered rollback, and do not load both models at
once.

## License

Repository code is licensed under the [Apache License 2.0](LICENSE). The image
also incorporates audio.cpp, Qwen model assets, FFmpeg, CUDA runtime
components, and the bundled AEC3 module; review their upstream licenses and
model terms for your distribution and deployment. The AEC3 source bundle keeps
its third-party license alongside the worklet assets.

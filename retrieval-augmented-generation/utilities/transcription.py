"""
transcription.py
================
Transcribes an audio file using faster-whisper (CTranslate2-optimised Whisper).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRST-TIME SETUP — read before running
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1 — Install the library (one time only):

    pip3 install faster-whisper

Step 2 — Run OFF the Walmart network the FIRST time only.
    The first run downloads the model weights from Hugging Face (~40 MB for tiny).
    Walmart's network blocks Hugging Face, so the download will fail or hang.

    At home   → disconnect VPN before running.
    In office → switch Wi-Fi from "Walmart" to a personal hotspot or guest network.

    After the first run the model is cached locally at:
        ~/.cache/huggingface/hub/
    All subsequent runs work on any network — no download needed.

Step 3 — Run the script:

    python3 transcription.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from pathlib import Path
from faster_whisper import WhisperModel

AUDIO_DIR  = Path(__file__).parent.parent / "data" / "audio-files"
AUDIO_FILE = AUDIO_DIR / "BlackHoles.mp3"

# Model options — larger = more accurate, slower, bigger download:
#   "tiny"   ~40 MB   fastest
#   "base"   ~74 MB
#   "small"  ~244 MB
#   "medium" ~769 MB
#   "large"  ~1.5 GB  most accurate
model = WhisperModel("tiny", device="cpu", compute_type="int8")

segments, info = model.transcribe(
    str(AUDIO_FILE),
    beam_size=5,
)

print(f"Detected language: {info.language}  (confidence: {info.language_probability:.2f})\n")
for seg in segments:
    print(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}")

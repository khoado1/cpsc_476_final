"""CPSC 476 Problem 3: live, offline microphone-to-text recognition.

The audio exists only as PCM bytes in an in-memory queue.
No WAV, MP3, temporary audio file, or prerecorded input is created or used.
Reference: https://github.com/alphacep/vosk-api/blob/master/python/example/test_microphone.py
"""

import argparse
import json
from pathlib import Path
import queue
import sys
import threading

import sounddevice as sd
from vosk import Model, KaldiRecognizer, SetLogLevel


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "vosk-model-en-us-0.22-lgraph"


def device_id(value):
    try:
        return int(value)
    except ValueError:
        return value


def show_result(raw_result, prefix):
    text = json.loads(raw_result).get("text", "").strip()
    if text:
        print(f"{prefix}: {text}", flush=True)
    return text


def main():
    parser = argparse.ArgumentParser(description="Live microphone-to-text ASR")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--device", type=device_id, default=None)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    if not args.model.is_dir():
        parser.error(f"Model directory not found: {args.model}")

    audio_queue = queue.Queue(maxsize=128)
    overflow = threading.Event()

    def callback(indata, frames, time_info, status):
        # The PortAudio buffer is copied before the callback returns.
        # Queue operations never write to disk.
        if status:
            overflow.set()
        try:
            audio_queue.put_nowait(bytes(indata))
        except queue.Full:
            overflow.set()

    device_info = sd.query_devices(args.device, "input")
    # Use the native input rate so that the microphone and recognizer agree.
    sample_rate = int(device_info["default_samplerate"])
    block_size = max(1, int(sample_rate * 0.1))

    SetLogLevel(-1)
    print(f"Loading local ASR model: {args.model.name}", flush=True)
    model = Model(str(args.model))
    recognizer = KaldiRecognizer(model, sample_rate)
    recognizer.SetWords(True)

    print(f"Microphone: {device_info['name']}")
    print(f"Sample rate: {sample_rate} Hz; mono signed 16-bit PCM")
    print("Live microphone recognition. No audio is saved to disk.")
    print("Read the assigned passage. Press Ctrl+C when finished.\n")

    last_partial = ""
    transcript = []

    try:
        with sd.RawInputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=block_size,
            device=args.device,
            callback=callback,
        ):
            while True:
                try:
                    data = audio_queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if overflow.is_set():
                    print("Warning: microphone input overrun.", file=sys.stderr)
                    overflow.clear()

                if recognizer.AcceptWaveform(data):
                    final_text = show_result(recognizer.Result(), "FINAL")
                    if final_text:
                        transcript.append(final_text)
                    last_partial = ""
                else:
                    partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                    if partial and partial != last_partial:
                        print(f"PARTIAL: {partial}", flush=True)
                        last_partial = partial
    except KeyboardInterrupt:
        # The stream is now closed. Decode any remaining queued PCM in RAM.
        while True:
            try:
                data = audio_queue.get_nowait()
            except queue.Empty:
                break
            if recognizer.AcceptWaveform(data):
                text = show_result(recognizer.Result(), "FINAL")
                if text:
                    transcript.append(text)
        text = show_result(recognizer.FinalResult(), "FINAL")
        if text:
            transcript.append(text)
        print("\n=== COMPLETE TRANSCRIPT ===")
        print(" ".join(transcript))
        print("\nStopped. No audio files were created.")


if __name__ == "__main__":
    main()

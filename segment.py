#!/usr/bin/env python3
"""
Speech Segmentation Pipeline

Two-step pipeline for creating bounded-length speech segments from audio recordings:
1. inaSpeechSegmenter — classifies audio into speech/music/noise, tags speaker gender
2. Silero VAD — splits speech regions at natural pauses, respecting a max duration

Based on https://github.com/cawoylel/Segmentation
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import argparse
import json
import sys
import tempfile
import warnings

import pandas as pd
import torchaudio
from pydub import AudioSegment
from inaSpeechSegmenter import Segmenter
from silero_vad import get_speech_timestamps, load_silero_vad

warnings.filterwarnings("ignore", category=RuntimeWarning)

SAMPLING_RATE = 16000
SPEECH_LABELS = {"male", "female", "speech"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".mpeg", ".ogg", ".flac", ".m4a", ".wma", ".aac", ".mp4"}


def parse_args():
    p = argparse.ArgumentParser(
        description="Segment audio files into bounded-length speech clips.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  %(prog)s recording.mp3
  %(prog)s recording.mp3 --max-duration 15 --min-silence 50
  %(prog)s ./my_recordings/ --source-id "Radio Station X"
  %(prog)s ./my_recordings/ --max-duration 10 --min-silence 100 --speech-pad 30
""")
    p.add_argument("input", help="Audio file or directory of audio files")
    p.add_argument("-o", "--output-dir", default="output",
                   help="Output directory (default: output)")
    p.add_argument("--max-duration", type=float, default=15,
                   help="Max segment duration in seconds (default: 15)")
    p.add_argument("--min-duration", type=float, default=1.0,
                   help="Min segment duration in seconds (default: 1.0)")
    p.add_argument("--min-silence", type=int, default=100,
                   help="Min silence duration in ms for split detection (default: 100). "
                        "Lower catches shorter pauses — try 50 for fast speakers.")
    p.add_argument("--speech-pad", type=int, default=30,
                   help="Padding around speech segments in ms (default: 30)")
    p.add_argument("--source-id", type=str, default=None,
                   help="Source identifier added to filenames and manifest "
                        "(e.g. radio station name). When processing a directory, "
                        "defaults to the subdirectory name of each file.")
    return p.parse_args()


def find_audio_files(path):
    files = []
    for root, _, names in os.walk(path):
        for name in sorted(names):
            if os.path.splitext(name)[1].lower() in AUDIO_EXTENSIONS:
                files.append(os.path.join(root, name))
    return files


def convert_to_wav(input_path, wav_path):
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(SAMPLING_RATE)
    audio.export(wav_path, format="wav")
    return audio, len(audio) / 1000


def run_ina_segmenter(input_path, segmenter):
    segmentation = segmenter(input_path)
    df = pd.DataFrame(segmentation, columns=["label", "start", "stop"])
    df["duration"] = df["stop"] - df["start"]
    return df


def resegment_with_silero(wav_path, start_s, stop_s, model,
                          max_duration_s, min_duration_ms,
                          min_silence_ms, speech_pad_ms):
    frame_offset = int(start_s * SAMPLING_RATE)
    num_frames = int((stop_s - start_s) * SAMPLING_RATE)
    waveform, _ = torchaudio.load(wav_path, frame_offset=frame_offset, num_frames=num_frames)
    wav_chunk = waveform.squeeze()

    timestamps = get_speech_timestamps(
        wav_chunk, model,
        sampling_rate=SAMPLING_RATE,
        max_speech_duration_s=max_duration_s,
        min_speech_duration_ms=min_duration_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
    )

    return [
        (start_s + ts["start"] / SAMPLING_RATE, start_s + ts["end"] / SAMPLING_RATE)
        for ts in timestamps
    ]


def build_segments(df_ina, wav_path, silero_model, max_duration_s, min_duration_s,
                   min_silence_ms, speech_pad_ms):
    min_duration_ms = int(min_duration_s * 1000)
    segments = []

    for _, row in df_ina.iterrows():
        label, start, stop = row["label"], row["start"], row["stop"]
        if label not in SPEECH_LABELS or (stop - start) < min_duration_s:
            continue

        sub_segs = resegment_with_silero(
            wav_path, start, stop, silero_model,
            max_duration_s=max_duration_s,
            min_duration_ms=min_duration_ms,
            min_silence_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        for ss, se in sub_segs:
            segments.append({"label": label, "start": ss, "stop": se, "duration": se - ss})

    return pd.DataFrame(segments)


def sanitize(name):
    return name.replace(" ", "_").replace("/", "_").replace(",", "")


def export_segments(df_final, input_path, audio_dir, source_id=None):
    os.makedirs(audio_dir, exist_ok=True)
    audio_pydub = AudioSegment.from_file(input_path)
    basename = sanitize(os.path.splitext(os.path.basename(input_path))[0])
    prefix = f"{sanitize(source_id)}__{basename}" if source_id else basename

    manifest = []
    for idx, row in df_final.iterrows():
        clip = audio_pydub[int(row["start"] * 1000):int(row["stop"] * 1000)]
        fname = f"{prefix}__{idx:04d}_{row['label']}_{row['start']:.2f}-{row['stop']:.2f}.wav"
        clip.export(os.path.join(audio_dir, fname), format="wav",
                    parameters=["-ar", "16000", "-ac", "1"])

        entry = {
            "file": f"audio/{fname}",
            "label": row["label"],
            "start": round(row["start"], 3),
            "stop": round(row["stop"], 3),
            "duration": round(row["duration"], 3),
            "source_file": os.path.basename(input_path),
        }
        if source_id:
            entry["source_id"] = source_id
        manifest.append(entry)

    return manifest


def infer_source_id(filepath, base_dir):
    rel = os.path.relpath(os.path.dirname(filepath), base_dir)
    if rel == ".":
        return None
    return rel.split(os.sep)[0]


def process_file(filepath, audio_dir, args, segmenter, silero_model, base_dir=None):
    source_id = args.source_id
    if source_id is None and base_dir:
        source_id = infer_source_id(filepath, base_dir)

    basename = os.path.basename(filepath)
    tag = f"[{source_id}] " if source_id else ""
    print(f"\n{'='*60}")
    print(f"  {tag}{basename}")
    print(f"{'='*60}")

    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav_path = tmp_wav.name
    tmp_wav.close()

    try:
        _, duration_s = convert_to_wav(filepath, tmp_wav_path)
        print(f"  Duration: {duration_s:.1f}s")

        df_ina = run_ina_segmenter(tmp_wav_path, segmenter)
        speech_count = len(df_ina[df_ina["label"].isin(SPEECH_LABELS)])
        print(f"  inaSpeech: {len(df_ina)} segments ({speech_count} speech)")

        df_final = build_segments(
            df_ina, tmp_wav_path, silero_model,
            max_duration_s=args.max_duration,
            min_duration_s=args.min_duration,
            min_silence_ms=args.min_silence,
            speech_pad_ms=args.speech_pad,
        )

        if df_final.empty:
            print(f"  No speech segments found, skipping.")
            return []

        manifest = export_segments(df_final, filepath, audio_dir, source_id=source_id)
        total = sum(e["duration"] for e in manifest)
        print(f"  Exported {len(manifest)} segments ({total:.1f}s speech)")
        return manifest

    finally:
        if os.path.exists(tmp_wav_path):
            os.unlink(tmp_wav_path)


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"Error: not found: {args.input}")
        sys.exit(1)

    if os.path.isfile(args.input):
        files = [args.input]
        base_dir = None
    else:
        files = find_audio_files(args.input)
        base_dir = args.input
        if not files:
            print(f"No audio files found in {args.input}")
            sys.exit(1)

    audio_dir = os.path.join(args.output_dir, "audio")
    print(f"Files to process: {len(files)}")
    print(f"Settings: max={args.max_duration}s  min={args.min_duration}s  "
          f"silence={args.min_silence}ms  pad={args.speech_pad}ms")

    print("\nLoading models...")
    segmenter = Segmenter()
    silero_model = load_silero_vad()

    all_manifest = []
    for filepath in files:
        entries = process_file(filepath, audio_dir, args, segmenter, silero_model, base_dir)
        all_manifest.extend(entries)

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(all_manifest, f, indent=2)

    total_speech = sum(e["duration"] for e in all_manifest)
    print(f"\n{'='*60}")
    print(f"  DONE — {len(all_manifest)} segments, {total_speech:.0f}s ({total_speech/60:.1f} min)")
    print(f"  Manifest: {manifest_path}")
    print(f"  Audio: {audio_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

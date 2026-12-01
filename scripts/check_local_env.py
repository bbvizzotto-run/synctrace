import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch


def check_gpu():
    print("=== GPU Diagnostic ===")
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available. Check your NVIDIA drivers and PyTorch installation.")
        return False
    
    device_count = torch.cuda.device_count()
    print(f"Detected {device_count} GPU(s).")
    
    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name}")
        print(f"  VRAM: {props.total_memory / 1024**3:.2f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
    
    return True


def check_software():
    print("\n=== Software Diagnostic ===")
    print(f"Python Version: {sys.version}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Version (PyTorch): {torch.version.cuda}")
    
    if shutil.which("ffmpeg") is None:
        print("[ERROR] FFmpeg not found in PATH.")
        return False
    ffmpeg_ver = subprocess.check_output(
        ["ffmpeg", "-version"], text=True).splitlines()[0]
    print(f"FFmpeg: {ffmpeg_ver}")
    try:
        import cv2
        import mediapipe
        import torchaudio
        if not hasattr(mediapipe, "solutions"):
            raise RuntimeError(
                f"MediaPipe {mediapipe.__version__} is incompatible; use 0.10.x")
        print(f"OpenCV: {cv2.__version__}")
        print(f"MediaPipe: {mediapipe.__version__}")
        print(f"TorchAudio: {torchaudio.__version__}")
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"[ERROR] Required multimedia dependency failed to import: {exc}")
        return False
    return True


def check_datasets(fakeavceleb_path, avtimit_path):
    print("\n=== Dataset Diagnostic ===")

    def validate_fakeavceleb(path):
        if not path:
            print("[SKIP] FakeAVCeleb path not provided.")
            return True
        root = Path(path)
        candidates = (
            root / "RealVideo-RealAudio",
            root / "FakeAVCeleb_v1.2" / "RealVideo-RealAudio",
            root / "VideoData" / "Real",
        )
        expected = next((candidate for candidate in candidates
                         if candidate.is_dir()), None)
        if expected is None:
            print(f"[ERROR] FakeAVCeleb NOT found at: {path}")
            print("  Expected one of:")
            for candidate in candidates:
                print(f"    - {candidate}")
            return False
        videos = list(expected.rglob("*.mp4"))
        if not videos:
            print(f"[ERROR] FakeAVCeleb contains no MP4 files under: {expected}")
            return False
        print(f"[OK] FakeAVCeleb: {len(videos)} authentic MP4 file(s) under {expected}")
        return True

    def validate_external(path):
        if not path:
            print("[SKIP] External authentic dataset path not provided.")
            return True
        # Support direct `python scripts/check_local_env.py` invocation.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from src.data.dataloaders import AVLipSyncTIMITLoader
        try:
            clips = AVLipSyncTIMITLoader(Path(path)).load()
        except (ValueError, FileNotFoundError) as error:
            print(f"[ERROR] External authentic manifest: {error}")
            return False
        print(f"[OK] External authentic data: {len(clips)} clips, "
              f"{len({clip.speaker_id for clip in clips})} person IDs")
        return True

    return all((
        validate_fakeavceleb(fakeavceleb_path),
        validate_external(avtimit_path),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SyncTrace Local Environment Diagnostic")
    parser.add_argument("--fakeavceleb", type=str, help="Path to FakeAVCeleb dataset root")
    parser.add_argument("--avtimit", type=str, help="Path to AV-LipSync-TIMIT dataset root")
    args = parser.parse_args()

    ok = all((check_gpu(), check_software(),
              check_datasets(args.fakeavceleb, args.avtimit)))
    if ok:
        print("\nDiagnostic complete: environment is ready.")
    else:
        print("\nDiagnostic failed. Fix the errors above before training.")
        sys.exit(1)

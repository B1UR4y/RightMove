"""Install and verify the GPU models used for sit-ups."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch

from rtm_pose import ORT_CUDA, RTM_CACHE, RTMPOSE_CHECKPOINT, YOLOX_CHECKPOINT, RtmPose


MODEL_SOURCE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
MODEL_SHA256 = {
    RTMPOSE_CHECKPOINT: "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf",
    YOLOX_CHECKPOINT: "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
}


def matches_model(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == expected


def install_model(target, expected):
    if matches_model(target, expected):
        print(f"Using cached {target.name}", flush=True)
        return

    url = MODEL_SOURCE + target.stem + ".zip"
    print(f"Downloading {target.name} from OpenMMLab...", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        archive = Path(folder) / "model.zip"
        model = Path(folder) / target.name
        with urlopen(url, timeout=60) as response, archive.open("wb") as file:
            shutil.copyfileobj(response, file)
        with ZipFile(archive) as source:
            entries = [name for name in source.namelist() if PurePosixPath(name).name == "end2end.onnx"]
            if len(entries) != 1:
                raise ValueError(f"Expected one end2end.onnx in {url}")
            with source.open(entries[0]) as data, model.open("wb") as file:
                shutil.copyfileobj(data, file)
        if not matches_model(model, expected):
            raise ValueError(f"Checksum mismatch: {target.name}")
        model.replace(target)


def verify_gpu():
    model = RtmPose(RTM_CACHE / RTMPOSE_CHECKPOINT, RTM_CACHE / YOLOX_CHECKPOINT, require_cuda=True)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    model.person_box(blank)
    if model.predict(blank, manual_box=True).shape != (26, 3):
        raise RuntimeError("RTMPose did not return 26 keypoints.")
    print(f"RTMPose and YOLOX verified on {model.device}.", flush=True)


def install_runtime():
    cuda = tuple(map(int, (torch.version.cuda or "0.0").split(".")[:2]))
    if cuda[0] == 13:
        runtime = "onnxruntime-gpu>=1.27,<2"
    elif (12, 8) <= cuda < (13, 0):
        runtime = "onnxruntime-gpu>=1.21,<1.27"
    else:
        raise RuntimeError(f"PyTorch CUDA {torch.version.cuda} needs a compatible ONNX Runtime. "
                           "Use the RightMove PyTorch build for CUDA 13.0.")

    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
           "--upgrade", "--target", str(ORT_CUDA), "--no-deps"]
    subprocess.run([*pip, runtime, "flatbuffers", "protobuf>=4.25.8"], check=True)


def main():
    if sys.argv[1:] == ["--verify"]:
        verify_gpu()
        return

    for name, digest in MODEL_SHA256.items():
        install_model(RTM_CACHE / name, digest)

    # Use a fresh process for each probe so DLL imports cannot survive an install.
    verify = [sys.executable, "-m", "tools.install_situp", "--verify"]
    if subprocess.run(verify, capture_output=True).returncode:
        print("Installing ONNX Runtime GPU...", flush=True)
        install_runtime()
        subprocess.run(verify, check=True)
    else:
        print("RTMPose and YOLOX verified on CUDA (ONNX).", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Sit-up setup failed: {exc}") from None

"""Generate the four Russian RightMove coaching clips with Silero TTS."""

import wave
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data" / "silero" / "v5_6_ru.pt"
OUTPUT = ROOT / "web" / "audio"
MODEL_URL = "https://models.silero.ai/models/tts/ru/v5_6_ru.pt"
SPEAKER = "xenia"
SAMPLE_RATE = 24_000
PHRASES = {
    "e1": "Опускайтесь ниже.",
    "e2": "Держите спину вертикально.",
    "e3": "Поднимайте таз и плечи вместе.",
    "e4": "Выпрямляйтесь полностью.",
}


def main():
    if not MODEL.is_file():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Silero model to {MODEL}", flush=True)
        torch.hub.download_url_to_file(MODEL_URL, str(MODEL))
    else:
        print(f"Using local Silero model: {MODEL}", flush=True)

    torch.set_num_threads(4)
    model = torch.package.PackageImporter(str(MODEL)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for code, text in PHRASES.items():
            audio = model.apply_tts(text=text, speaker=SPEAKER, sample_rate=SAMPLE_RATE)
            pcm = (audio.detach().cpu().clamp(-1, 1) * 32767).round()
            samples = pcm.to(torch.int16).numpy().astype("<i2", copy=False)

            path = OUTPUT / f"{code}.wav"
            with wave.open(str(path), "wb") as target:
                target.setnchannels(1)
                target.setsampwidth(2)
                target.setframerate(SAMPLE_RATE)
                target.writeframes(samples.tobytes())
            print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

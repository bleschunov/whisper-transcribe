#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "openai-whisper>=20250625",
#     "pyannote.audio>=3.3",
# ]
# ///
"""Транскрибация аудио/видео через Whisper с таймкодами на каждые 3-4 слова.

Примеры:
    uv run transcribe.py interview.m4a
    uv run transcribe.py -l en -s call.mp3            # с разметкой говорящих
    uv run transcribe.py -m large-v3 -n 2 talk.m4a     # конкретная модель, 2 говорящих
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore")

WHISPER_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper"
MODELS = ["large-v3", "large-v3-turbo"]  # large-v3 точнее, turbo в ~3-5 раз быстрее
SENTENCE_END = (".", "!", "?", "…")


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str | None = None


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def installed_models() -> list[str]:
    if not WHISPER_CACHE.is_dir():
        return []
    return sorted(p.stem for p in WHISPER_CACHE.glob("*.pt"))


def pick_model(requested: str | None, fast: bool) -> str:
    if requested:
        return requested
    return "large-v3-turbo" if fast else "large-v3"


def fmt_ts(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    ms = int(round((sec - int(sec)) * 10))
    if ms == 10:
        ms = 9
    return f"{h:02d}:{m:02d}:{s:02d}.{ms}"


def transcribe(audio, model_name: str, lang: str) -> list[Word]:
    import whisper

    log(f"Модель: {model_name} (CPU). Загрузка…")
    model = whisper.load_model(model_name, device="cpu")
    log("Распознаю речь…")
    result = model.transcribe(
        audio,
        language=lang,
        word_timestamps=True,
        fp16=False,
        verbose=False,
        condition_on_previous_text=False,
    )
    words: list[Word] = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            text = w["word"].strip()
            if text:
                words.append(Word(float(w["start"]), float(w["end"]), text))
    return words


def diarize(audio, words: list[Word], num_speakers: int | None) -> None:
    import torch
    from pyannote.audio import Pipeline

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        sys.exit(
            "Для разметки говорящих нужен токен Hugging Face в переменной HF_TOKEN.\n"
            "1) Создай токен: https://huggingface.co/settings/tokens\n"
            "2) Прими условия: https://huggingface.co/pyannote/speaker-diarization-3.1\n"
            "   и https://huggingface.co/pyannote/segmentation-3.0\n"
            "3) export HF_TOKEN=hf_..."
        )
    log("Определяю говорящих (pyannote)…")
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
    except TypeError:  # pyannote.audio < 4
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", use_auth_token=token
        )
    if pipeline is None:
        sys.exit("Не удалось загрузить pyannote: проверь HF_TOKEN и принятые условия модели.")
    if torch.backends.mps.is_available():
        pipeline.to(torch.device("mps"))

    waveform = torch.from_numpy(audio).unsqueeze(0)
    kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    out = pipeline({"waveform": waveform, "sample_rate": 16000}, **kwargs)
    annotation = getattr(out, "speaker_diarization", out)  # pyannote 4 возвращает обёртку

    turns = [(t.start, t.end, spk) for t, _, spk in annotation.itertracks(yield_label=True)]
    names: dict[str, str] = {}
    for w in words:
        best, best_overlap = None, 0.0
        mid = (w.start + w.end) / 2
        nearest, nearest_dist = None, float("inf")
        for s, e, spk in turns:
            overlap = min(e, w.end) - max(s, w.start)
            if overlap > best_overlap:
                best, best_overlap = spk, overlap
            dist = 0.0 if s <= mid <= e else min(abs(mid - s), abs(mid - e))
            if dist < nearest_dist:
                nearest, nearest_dist = spk, dist
        spk = best or nearest
        if spk is not None:
            names.setdefault(spk, f"Спикер {len(names) + 1}")
            w.speaker = names[spk]


def chunk(words: list[Word], max_words: int, min_words: int, max_gap: float) -> list[list[Word]]:
    chunks: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and (w.speaker != cur[-1].speaker or w.start - cur[-1].end > max_gap):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if len(cur) >= max_words or (len(cur) >= min_words and w.text.endswith(SENTENCE_END)):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def render(chunks: list[list[Word]], with_speakers: bool) -> str:
    lines = []
    for c in chunks:
        prefix = f"[{fmt_ts(c[0].start)} - {fmt_ts(c[-1].end)}]"
        text = " ".join(w.text for w in c)
        if with_speakers:
            prefix += f" {c[0].speaker or '?'}:"
        lines.append(f"{prefix} {text}")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(
        description="Whisper-транскрибация с таймкодами на каждые 3-4 слова.",
    )
    p.add_argument("files", nargs="*", type=Path, help="аудио/видео файлы (всё, что читает ffmpeg)")
    p.add_argument("-l", "--lang", choices=["ru", "en"], default="ru", help="язык речи (по умолчанию ru)")
    p.add_argument(
        "-m", "--model",
        choices=MODELS,
        help="модель Whisper (по умолчанию large-v3; если не скачана, скачается сама)",
    )
    p.add_argument("-f", "--fast", action="store_true", help="то же, что -m large-v3-turbo")
    p.add_argument("-s", "--speakers", action="store_true", help="определять, кто говорит (нужен HF_TOKEN)")
    p.add_argument("-n", "--num-speakers", type=int, help="точное число говорящих (включает -s)")
    p.add_argument("-w", "--words", type=int, default=4, help="макс. слов в строке (по умолчанию 4)")
    p.add_argument("-o", "--out-dir", type=Path, help="куда класть .txt (по умолчанию рядом с файлом)")
    p.add_argument("--list-models", action="store_true", help="показать скачанные модели и выйти")
    args = p.parse_args()

    if args.list_models:
        print("\n".join(installed_models()) or "(нет скачанных моделей)")
        return
    if not args.files:
        p.error("укажи хотя бы один файл")

    with_speakers = args.speakers or args.num_speakers is not None
    model_name = pick_model(args.model, args.fast)

    import whisper

    for i, f in enumerate(args.files, 1):
        tag = f"[{i}/{len(args.files)}]"
        if not f.is_file():
            log(f"{tag} Нет такого файла: {f}")
            continue
        log(f"{tag} {f.name}")
        t0 = time.time()
        audio = whisper.load_audio(str(f))
        words = transcribe(audio, model_name, args.lang)
        if with_speakers:
            diarize(audio, words, args.num_speakers)
        text = render(
            chunk(words, max_words=args.words, min_words=max(1, args.words - 1), max_gap=1.0),
            with_speakers,
        )
        out_dir = args.out_dir or f.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{f.stem}.txt"
        out.write_text(text, encoding="utf-8")
        print(text, end="")
        log(f"{tag} Готово за {time.time() - t0:.0f} с → {out}")


if __name__ == "__main__":
    main()

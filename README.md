# whisper-transcribe

Скрипт транскрибации на Whisper, запускается через [uv](https://docs.astral.sh/uv/): зависимости описаны прямо в скрипте, ставить ничего не нужно.

- модели: `large-v3` (по умолчанию, точнее) и `large-v3-turbo` (быстрее);
- язык: русский (`-l ru`, по умолчанию) или английский (`-l en`);
- по желанию определяет, кто говорит (`-s`);
- вывод: построчно, по 3-4 слова, с таймкодами. Печатается в терминал и сохраняется в `<имя файла>.txt` рядом с исходником.

```
[00:00:00.0 - 00:00:01.6] Привет! Это проверка
[00:00:01.6 - 00:00:03.1] скрипта транскрибации.
```

С говорящими (`-s`):

```
[00:00:00.0 - 00:00:01.6] Спикер 1: Привет! Как дела?
[00:00:01.9 - 00:00:02.8] Спикер 2: Всё отлично, спасибо.
```

## Запуск

Нужны `uv` и `ffmpeg` (`brew install uv ffmpeg`).

```bash
uv run transcribe.py запись.m4a
uv run transcribe.py -l en call.mp3
uv run transcribe.py -f запись.m4a          # large-v3-turbo
uv run transcribe.py -s запись.m4a          # с говорящими
uv run transcribe.py -n 2 запись.m4a        # ровно 2 говорящих
uv run transcribe.py -o ~/texts *.m4a       # несколько файлов, вывод в папку
```

Опции:

| флаг | что делает |
|---|---|
| `-l ru\|en` | язык речи, по умолчанию `ru` |
| `-m large-v3\|large-v3-turbo` | модель, по умолчанию `large-v3` |
| `-f` | быстрая модель, то же что `-m large-v3-turbo` |
| `-s` | определять говорящих |
| `-n N` | точное число говорящих (включает `-s`) |
| `-w N` | максимум слов в строке, по умолчанию 4 |
| `-o DIR` | папка для `.txt`, по умолчанию рядом с файлом |
| `--list-models` | какие модели уже скачаны |

Модели берутся из `~/.cache/whisper`. Если модели там нет, она скачается при первом запуске.

## Короткая команда `wt`

Добавь в `~/.zshrc`:

```bash
source ~/code/whisper-transcribe/transcribe.zsh
```

После этого:

```bash
wt запись.m4a
wt -l en -n 2 call.mp3
```

## Определение говорящих

Используется [pyannote](https://huggingface.co/pyannote/speaker-diarization-3.1). Ему нужен бесплатный токен Hugging Face:

1. Создай токен: https://huggingface.co/settings/tokens (тип Read).
2. Прими условия на страницах [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) и [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
3. Добавь в `~/.zshrc`: `export HF_TOKEN=hf_...`

Без `-s` токен не нужен.

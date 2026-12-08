# Подключение в ~/.zshrc:
#   source ~/code/whisper-transcribe/transcribe.zsh
#
# Даёт команду `wt` (whisper transcribe):
#   wt запись.m4a                 # русский, без говорящих
#   wt -l en call.mp3             # английский
#   wt -s запись.m4a              # с разметкой говорящих (нужен HF_TOKEN)
#   wt -n 2 -m large-v3 a.m4a     # 2 говорящих, конкретная модель
#   wt -h                         # все опции

WHISPER_TRANSCRIBE_DIR="${0:A:h}"

wt() {
  uv run --quiet --script "$WHISPER_TRANSCRIBE_DIR/transcribe.py" "$@"
}

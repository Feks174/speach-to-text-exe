# Speech to Text EXE

Простое приложение для Windows, которое преобразует MP3- и MP4-файлы в текстовый файл TXT.

## Стек

- Python 3.11+
- Tkinter
- faster-whisper
- FFmpeg
- PyInstaller для сборки Windows `.exe`

## Сборка Windows EXE

Установите Python 3.11 или новее и FFmpeg, добавив `ffmpeg.exe` в PATH. Затем выполните в Windows:

```bat
py -m pip install -r requirements.txt pyinstaller
py -m PyInstaller --noconfirm --windowed --name SpeechToText app.py
```

Готовый файл будет находиться в каталоге `dist`.

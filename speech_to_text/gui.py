from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .core import (
    DEFAULT_DIARIZE,
    DEFAULT_MODEL_SIZE,
    TranscriptionCancelled,
    TranscriptionResult,
    is_youtube_url,
    transcribe_file,
    transcribe_url,
)


class SpeechToTextApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.youtube_url = tk.StringVar()
        self.model_size = tk.StringVar(value=DEFAULT_MODEL_SIZE)
        self.diarize = tk.BooleanVar(value=DEFAULT_DIARIZE)
        self.status = tk.StringVar(value="Выберите MP3- или MP4-файл или YouTube-ссылку")
        self.cancel_event = None
        self.running = False
        self.build_interface()

    def build_interface(self) -> None:
        self.root.title("Speech to Text")
        self.root.geometry("680x450")
        self.root.minsize(580, 410)

        container = ttk.Frame(self.root, padding=12)
        container.pack(fill="both", expand=True)
        container.columnconfigure(1, weight=1)

        ttk.Label(container, text="MP3 или MP4:").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=6
        )
        ttk.Entry(container, textvariable=self.input_path).grid(
            row=0, column=1, sticky="ew", pady=6
        )
        ttk.Button(container, text="Выбрать...", command=self.choose_input).grid(
            row=0, column=2, padx=(8, 0), pady=6
        )

        ttk.Label(container, text="TXT файл:").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=6
        )
        ttk.Entry(container, textvariable=self.output_path).grid(
            row=1, column=1, sticky="ew", pady=6
        )
        ttk.Button(container, text="Сохранить...", command=self.choose_output).grid(
            row=1, column=2, padx=(8, 0), pady=6
        )

        ttk.Label(container, text="YouTube ссылка:").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=6
        )
        ttk.Entry(container, textvariable=self.youtube_url).grid(
            row=2, column=1, sticky="ew", pady=6
        )
        self.youtube_button = ttk.Button(
            container, text="По ссылке", command=self.start_youtube
        )
        self.youtube_button.grid(row=2, column=2, padx=(8, 0), pady=6)

        ttk.Label(
            container,
            text=f"Модель: {DEFAULT_MODEL_SIZE} (встроена в EXE)",
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=6)

        ttk.Checkbutton(
            container,
            text="Разделять спикеров по умолчанию (офлайн)",
            variable=self.diarize,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=6)

        buttons = ttk.Frame(container)
        buttons.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(10, 6))
        self.start_button = ttk.Button(
            buttons, text="Транскрибировать файл", command=self.start
        )
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(
            buttons, text="Отмена", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=(8, 0))

        self.progress = ttk.Progressbar(container, mode="determinate", maximum=100)
        self.progress.grid(row=6, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(container, textvariable=self.status, wraplength=640).grid(
            row=7, column=0, columnspan=3, sticky="w", pady=6
        )
        ttk.Label(
            container,
            text="Для YouTube нужен интернет только на скачивание. Модели транскрипции встроены.",
            foreground="#666666",
            wraplength=640,
        ).grid(row=8, column=0, columnspan=3, sticky="w", pady=(16, 0))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def choose_input(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Выберите MP3 или MP4",
            filetypes=(
                ("MP3", "*.mp3"),
                ("MP4", "*.mp4"),
                ("Все файлы", "*.*"),
            ),
        )
        if path:
            self.input_path.set(path)
            if not self.output_path.get():
                self.output_path.set(str(Path(path).with_suffix(".txt")))

    def choose_output(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Сохранить текст",
            defaultextension=".txt",
            filetypes=(("Текстовый файл", "*.txt"),),
        )
        if path:
            self.output_path.set(path)

    def start(self) -> None:
        source = self.input_path.get().strip()
        destination = self.output_path.get().strip()
        if not source or not Path(source).is_file():
            messagebox.showwarning("Файл не выбран", "Выберите существующий MP3- или MP4-файл.")
            return
        if Path(source).suffix.lower() not in {".mp3", ".mp4"}:
            messagebox.showerror("Неподдерживаемый файл", "Поддерживаются только MP3 и MP4.")
            return
        if not destination:
            destination = str(Path(source).with_suffix(".txt"))
        if Path(destination).suffix.lower() != ".txt":
            destination = str(Path(destination).with_suffix(".txt"))
            self.output_path.set(destination)
        self.begin_task(source, destination, False)

    def start_youtube(self) -> None:
        url = self.youtube_url.get().strip()
        destination = self.output_path.get().strip()
        if not is_youtube_url(url):
            messagebox.showwarning(
                "Некорректная ссылка",
                "Вставьте публичную ссылку на видео YouTube.",
            )
            return
        if not destination:
            destination = str(Path.home() / "youtube_transcript.txt")
            self.output_path.set(destination)
        if Path(destination).suffix.lower() != ".txt":
            destination = str(Path(destination).with_suffix(".txt"))
            self.output_path.set(destination)
        self.begin_task(url, destination, True)

    def begin_task(self, source: str, destination: str, youtube: bool) -> None:
        self.cancel_event = threading.Event()
        self.set_running(True)
        self.progress["value"] = 0
        self.status.set("Подготовка...")
        worker = threading.Thread(
            target=self.run_transcription,
            args=(
                source,
                destination,
                self.model_size.get(),
                self.diarize.get(),
                youtube,
            ),
            daemon=True,
        )
        worker.start()

    def run_transcription(
        self,
        source: str,
        destination: str,
        model: str,
        diarize: bool,
        youtube: bool,
    ) -> None:
        try:
            task = transcribe_url if youtube else transcribe_file
            result = task(
                source,
                destination,
                model_size=model,
                diarize=diarize,
                progress_callback=self.progress_update,
                cancel_event=self.cancel_event,
            )
        except TranscriptionCancelled:
            self.call_in_ui(self.finished_cancelled)
        except Exception as exc:
            self.call_in_ui(self.finished_with_error, str(exc))
        else:
            self.call_in_ui(self.finished_successfully, result)

    def progress_update(self, message: str, percent: float) -> None:
        self.call_in_ui(self.set_progress, message, percent)

    def call_in_ui(self, callback, *args) -> None:
        try:
            self.root.after(0, callback, *args)
        except tk.TclError:
            pass

    def set_progress(self, message: str, percent: float) -> None:
        self.status.set(message)
        self.progress["value"] = percent

    def set_running(self, running: bool) -> None:
        self.running = running
        if running:
            self.start_button.state(["disabled"])
            self.youtube_button.state(["disabled"])
            self.cancel_button.state(["!disabled"])
        else:
            self.start_button.state(["!disabled"])
            self.youtube_button.state(["!disabled"])
            self.cancel_button.state(["disabled"])

    def finished_successfully(self, result: TranscriptionResult) -> None:
        self.set_running(False)
        self.progress["value"] = 100
        self.status.set("Готово")
        messagebox.showinfo(
            "Готово",
            f"Текст сохранён:\n{result.output_path}\nСегментов: {result.segments}",
        )

    def finished_with_error(self, message: str) -> None:
        self.set_running(False)
        self.status.set("Ошибка")
        messagebox.showerror("Ошибка транскрибации", message)

    def finished_cancelled(self) -> None:
        self.set_running(False)
        self.progress["value"] = 0
        self.status.set("Отменено")

    def cancel(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status.set("Отмена после текущей операции...")

    def on_close(self) -> None:
        if self.running and self.cancel_event is not None:
            self.cancel_event.set()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SpeechToTextApp(root)
    root.mainloop()

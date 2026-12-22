import sys
from pathlib import Path


def report_error(error: Exception, show_dialog: bool) -> None:
    log_path = Path.home() / "SpeechToText.log"
    try:
        log_path.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
    except Exception:
        pass
    if not show_dialog:
        return
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Speech to Text",
            f"Ошибка запуска:\n{error}\n\nЛог: {log_path}",
        )
        root.destroy()
    except Exception:
        pass


def smoke_test() -> None:
    import tkinter as tk
    import yt_dlp

    from speech_to_text.core import resolve_model_path
    from speech_to_text.diarization import OfflineDiarizer

    root = tk.Tk()
    root.withdraw()
    root.destroy()
    model_path = Path(resolve_model_path("medium"))
    if not (model_path / "model.bin").is_file():
        raise RuntimeError(f"Model not found: {model_path}")
    if not hasattr(yt_dlp, "YoutubeDL"):
        raise RuntimeError("yt_dlp is not available")
    OfflineDiarizer()
    print("SMOKE_TEST_OK")


if __name__ == "__main__":
    try:
        if "--smoke-test" in sys.argv:
            smoke_test()
        else:
            from speech_to_text.gui import main

            main()
    except Exception as exc:
        report_error(exc, "--smoke-test" not in sys.argv)
        raise

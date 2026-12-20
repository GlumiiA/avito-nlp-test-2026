"""Запуск исследовательских ноутбуков из корня проекта в отдельных ядрах."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


class ProgressClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["selector", "repeat", "qa", "cached"])
    mode = parser.parse_args().mode
    selector = mode in {"selector", "repeat"}
    path = Path(__file__).with_name(
        "03_dialogue_selection.ipynb" if selector else "04_extractive_qa.ipynb"
    )
    os.environ.update(
        AVITO_SAVE_OOF="1" if mode == "repeat" else "0",
        AVITO_QA_MODE="cached" if mode == "cached" else "oof",
        AVITO_SHOW_EXAMPLES="0",
    )
    book = nbformat.read(path, as_version=4)
    if mode == "repeat":
        # Для парного сравнения нужен только повторный OOF, без нового holdout.
        end, = [i for i, c in enumerate(book.cells) if "oof-end" in c.metadata.get("tags", [])]
        book.cells = book.cells[:end + 1]
    client = ProgressClient(book, timeout=None, kernel_name="python3", record_timing=False)
    client.execute(cwd=str(path.parent))
    if mode != "repeat":
        nbformat.validate(book)
        tmp = path.with_suffix(".tmp")
        nbformat.write(book, tmp)
        tmp.replace(path)


if __name__ == "__main__":
    main()

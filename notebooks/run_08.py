"""Запуск 08 в отдельном процессе без зависимости от выбранного ядра Jupyter."""

import argparse
import contextlib
import os
import sys
from pathlib import Path

import nbformat


class Stream:
    def __init__(self):
        self.console = sys.stdout
        self.parts = []

    def __getattr__(self, name):
        # Сохраняем интерфейс stdout для Transformers и индикаторов прогресса.
        return getattr(self.console, name)

    def write(self, value):
        self.parts.append(value)
        return self.console.write(value)

    def flush(self):
        self.console.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "cached", "pilot", "oof"], default="oof")
    args = parser.parse_args()
    os.environ["AVITO_QA_MODE"] = args.mode
    path = Path(__file__).resolve().with_name("08_extractive_qa.ipynb")
    os.chdir(path.parent)
    book = nbformat.read(path, as_version=4)
    scope = {"__name__": "__main__"}
    count = 0
    for cell in book.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        stream = Stream()
        with contextlib.redirect_stdout(stream):
            exec(compile(cell.source, f"08 cell {count}", "exec"), scope)
        cell.execution_count = count
        output = "".join(stream.parts)
        cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text=output)] if output else []
    nbformat.validate(book)
    # Не заменяем полный отчёт результатом последующей короткой проверки.
    if args.mode in {"cached", "oof"} or not any(
        c.get("outputs") for c in nbformat.read(path, as_version=4).cells
    ):
        tmp = path.with_suffix(".tmp")
        nbformat.write(book, tmp)
        tmp.replace(path)
    print("Завершён режим", args.mode)


if __name__ == "__main__":
    main()

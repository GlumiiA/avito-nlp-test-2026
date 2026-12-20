"""Запуск ноутбука 06 из Терминала на Mac с выводом прогресса."""

import argparse
import os
import sys
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient


class ProgressClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-only", action="store_true",
                        help="Сохранить оценки четырёх фолдов и выполнить 07 без holdout")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS недоступен. Полный запуск на CPU не начат.")
    import transformers

    print(
        "MPS · PyTorch", torch.__version__, "· Transformers", transformers.__version__
    )
    path = Path(__file__).resolve().with_name("06_dialogue_selection.ipynb")
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    os.environ["AVITO_PILOT_ONLY"] = "0"
    os.environ["AVITO_SAVE_OOF"] = "1" if args.oof_only else "0"
    notebook = nbformat.read(path, as_version=4)
    if args.oof_only:
        end, = [i for i, cell in enumerate(notebook.cells)
                if "oof-end" in cell.metadata.get("tags", [])]
        notebook.cells = notebook.cells[:end + 1]
    client = ProgressClient(
        notebook, timeout=None, kernel_name="python3", record_timing=False
    )
    # Проверяем устройство непосредственно в ядре, даже если его выбрал Jupyter.
    notebook.cells.insert(
        0,
        nbformat.v4.new_code_cell(
            "import torch, transformers\n"
            "assert torch.backends.mps.is_available(), 'Ядро Jupyter не видит MPS'"
        ),
    )
    client.execute(cwd=str(path.parent))
    if args.oof_only:
        path = path.with_name("07_transformer_error_analysis.ipynb")
        notebook = nbformat.read(path, as_version=4)
        ProgressClient(notebook, timeout=None, kernel_name="python3",
                       record_timing=False).execute(cwd=str(path.parent))
        save(notebook, path)
        return
    notebook.cells.pop(0)
    for cell in notebook.cells:
        if cell.cell_type == "code" and cell.execution_count is not None:
            cell.execution_count -= 1
    save(notebook, path)


def save(notebook, path):
    nbformat.validate(notebook)
    temp = path.with_suffix(".tmp")
    temp.write_text(nbformat.writes(notebook), encoding="utf-8")
    temp.replace(path)
    print("Готово. Результаты сохранены в", path.name)


if __name__ == "__main__":
    main()

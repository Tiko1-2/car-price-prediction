"""Последовательная обработка всех порций из data/incoming (шаг process пайплайна DVC).

    python src/process_all.py [data/incoming]

Порции обрабатываются в алфавитном порядке имён файлов, поэтому хронология
подачи сохраняется. Порция с блокирующим нарушением качества пропускается
с записью в журнал, остальные обрабатываются.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import process_batch
from src.quality import QualityError


def main(folder="data/incoming"):
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        print(f"В папке {folder} нет файлов порций")
        return 1
    rejected = 0
    for f in files:
        try:
            print(process_batch.process(f))
        except QualityError as exc:
            print(f"{f}: {exc}")
            rejected += 1
    print(f"Итог: обработано {len(files) - rejected} из {len(files)} порций, отклонено {rejected}")
    return 2 if rejected else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

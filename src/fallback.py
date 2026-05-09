# src/fallback.py

# src/fallback.py
from pathlib import Path

from src.redactor import redact_fixed_region


def load_problem_cases(path="config/problem_cases.txt"):
    """
    Lee nombres de imágenes problemáticas desde un txt.
    Ignora líneas vacías y comentarios que empiezan con #.
    """
    path = Path(path)

    if not path.exists():
        return set()

    problem_cases = set()

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith("#"):
                continue

            problem_cases.add(line)

    return problem_cases


def apply_fallback_redaction(img):
    """
    Fallback de seguridad para casos donde queda PII visible.
    Redacta una región superior izquierda más amplia.
    Ajustaremos estos valores según revisión visual.
    """
    return redact_fixed_region(
        img,
        x1=0,
        y1=0,
        x2=230,
        y2=75,
        color=0
    )
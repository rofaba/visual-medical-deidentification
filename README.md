# Treelogic - Desidentificación Visual de Imágenes Médicas

Sistema auditable de desidentificación visual para radiografías de tórax,
con preservación del valor diagnóstico y trazabilidad completa del proceso.

## Stack
- Python 3.10+
- OpenCV (redacción de regiones)
- EasyOCR (validación post-hoc)
- Streamlit (interfaz)

## Estructura
- `pipeline.py` — orquestador principal
- `src/` — módulos del sistema
- `data/raw/` — dataset original (no modificar)
- `outputs/` — imágenes anonimizadas + metadata

## Uso
```bash
python pipeline.py --split train --limit 5
```

## Autores
Rodrigo - IABiomed Hackathon 2026
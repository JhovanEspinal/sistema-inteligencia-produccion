# Evidencia de las pruebas

**Esta carpeta todavía no tiene capturas ni resultados.** Solo pueden salir de una ejecución real con una clave de LLM, Pinecone, Redis y Phoenix, y esa ejecución aún no se ha hecho. No se agregan imágenes ni resultados simulados.

## Cómo generarla

1. Levanta el sistema con `docker compose up --build`.
2. Ejecuta `python scripts/pruebas_sistema.py`. El script crea `resultados_pruebas.json` en esta carpeta, con el `job_id` de cada prueba.
3. Abre Phoenix en http://localhost:6006, proyecto `sistema-inteligencia`, y ubica cada traza por el `job_id` de sus metadatos.
4. Guarda aquí las capturas:

| Archivo | Qué debe mostrar |
|---|---|
| `01_opiniones_analisis.png` | Traza del escenario 1: supervisor, researcher, analyst, validator y synthesizer |
| `02_rag_documentacion.png` | Traza del escenario 2, con el span de `buscar_documentacion` y sus fragmentos |
| `03_rag_y_resenas.png` | Traza del escenario 3, con herramientas del catálogo y de la documentación |
| `04_conversacion_dos_turnos.png` | Las dos trazas del escenario 4, con la misma `conversacion_id` |
| `05_aprobacion_humana.png` | Traza del escenario 5, detenida en `human_approval` y reanudada |
| `06_tokens_costo_latencia.png` | Vista del proyecto con tokens, costo y latencia de las ejecuciones |

Phoenix calcula el costo a partir de los tokens y del precio de cada modelo. Si un modelo no tiene precio en su tabla, el costo aparece vacío o en cero, como pasa con Ollama.

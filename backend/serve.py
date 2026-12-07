"""Produkcyjny entry point: serwuje `app` przez Waitress (WSGI) zamiast
deweloperskiego serwera Flask. Używane przez usługę Windows (patrz
`deploy/`) — `python app.py` nadal służy do lokalnej pracy deweloperskiej.

Host/port konfigurowalne zmiennymi środowiskowymi, żeby nie trzeba było
edytować kodu przy zmianie portu na serwerze:
  PERCEPTRON_HOST (domyślnie 0.0.0.0 — nasłuch na wszystkich interfejsach)
  PERCEPTRON_PORT (domyślnie 8000)
"""
import os

from waitress import serve

from app import app

HOST = os.environ.get("PERCEPTRON_HOST", "0.0.0.0")
PORT = int(os.environ.get("PERCEPTRON_PORT", "8000"))

if __name__ == "__main__":
    # ASCII-only: logi usługi Windows (NSSM) mogą być zapisywane w kodowaniu
    # konsoli (cp1252), które nie obsługuje polskich znaków diakrytycznych.
    print(f"Perceptron_Testing: listening on http://{HOST}:{PORT}")
    serve(app, host=HOST, port=PORT)

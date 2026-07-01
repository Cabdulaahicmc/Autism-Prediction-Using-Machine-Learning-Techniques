"""Vercel serverless entrypoint for the Nafis Flask app.

Vercel's @vercel/python runtime serves the module-level `app` (a WSGI callable).
The project directory is read-only on Vercel, so the SQLite database is pointed
at /tmp, the only writable location.
"""
import os
import sys

os.environ.setdefault('DATABASE_PATH', '/tmp/neuroscreen.db')

# Make the project root (where app.py lives) importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app  # noqa: E402

# `app` is the WSGI application Vercel will invoke.

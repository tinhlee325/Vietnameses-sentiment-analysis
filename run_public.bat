@echo off
set HOST=0.0.0.0
set PORT=5000
set WAITRESS_THREADS=8
python wsgi.py

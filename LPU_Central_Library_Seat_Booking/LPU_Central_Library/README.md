# LPU Central Library — A Seat to Study

A Streamlit prototype for theatre-style study-seat booking.

## Included
- Six levels: Ground Floor, Floors 1–4, and a special Underground Floor.
- 100 numbered seats per level (600 seats total).
- Theatre-style 10 × 10 seat picker on every floor.
- Date and start/end time booking.
- Overlap prevention: a seat cannot be double-booked for intersecting time ranges.
- Student-ID-based booking lookup and cancellation.
- Library insights dashboard.
- TF-IDF + Logistic Regression study-mode suggestion (Quiet vs Collaborative).
- SQLite database created automatically in the project folder.

## Run on Windows
1. Install Python 3.10+ and enable **Add Python to PATH** during installation.
2. Extract the ZIP file.
3. Double-click `START_LPU_LIBRARY.bat`.

Or run manually in PowerShell from this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit will print a local URL, normally http://localhost:8501.

## Important prototype notes
- The project is a demonstration and is not connected to LPU's real student login, library access control, occupancy sensors, or official booking system.
- The TF-IDF classifier is trained on small illustrative examples. It suggests Quiet or Collaborative study mode; it is not trained on real student survey data.
- The SQLite database is local to the machine running the app. For a multi-user production deployment, use a hosted database, authentication, server-side authorization, and deployment hardening.
- The uploaded “A Seat to Study” concept deck informed the product direction: real-time visibility, quiet/collaborative separation, smart filters, and seat/room booking.

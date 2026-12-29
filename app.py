"""Run:  python app.py   ->  open http://127.0.0.1:8050"""
from regression.models import fit_all
from regression.dashboard import build_app

if __name__ == "__main__":
    print("Training models (a few seconds)...")
    results = fit_all()
    build_app(results).run(debug=False)

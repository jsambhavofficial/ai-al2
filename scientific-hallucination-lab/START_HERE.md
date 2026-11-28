# Quick start (Windows PowerShell)

1. Unzip this folder to a SHORT path with no spaces and outside OneDrive, e.g.  C:\proj\scientific-hallucination-lab
2. Open PowerShell in that folder, then:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    copy .env.example .env          # then open .env and paste your GEMINI_API_KEY (no key = mock mode)
    python -m streamlit run app.py  # in the sidebar choose verifier "auto" or "improved"

Always use `python -m pip ...` / `python -m streamlit ...` (avoids the "uv trampoline" launcher error).
If `pip install -r requirements.txt` stops at `torch==2.14.1+cpu`, run:
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
and delete that line from requirements.txt.

The trained improved engine is already included (models/improved/engine.joblib). If it does not load on your machine
it retrains itself automatically (about 4 minutes, once).

Re-run the evaluation:   python -m experiments.evaluate_claim_verification --systems legacy_baseline improved
Run the tests:           python -m pytest -q
Read:                    IMPROVEMENTS.md   (what changed, real numbers, what still needs verifying)

## The answer-level benchmark (the one that tests the project's title)
Needs your Gemini key in .env. Free-tier safe: it prints how many calls it needs, saves progress after every call, and stops
cleanly when the quota is used up (rerun the SAME command the next day; nothing is repeated).
    python -m experiments.answer_level_benchmark --n 20 --arms A D1      # pilot, 40 calls
    python -m experiments.answer_level_benchmark --n 60                  # all arms (Gemini alone, 2 metacognitive reviews, evidence, RARR-style, CoVe-lite), 420 calls
    python -m experiments.answer_level_benchmark --n 60 --analyze-only   # re-print tables, no calls
    python -m experiments.answer_level_benchmark --dataset pubmedqa --n 20 --arms A D1   # PubMedQA pilot, 40 calls (first run builds a 127 MB engine, ~5 min)
See IMPROVEMENTS.md section 9.


# Contributing

Found an error in the maths, a bug in the code, or a question you were asked that isn't here? Open an issue with:

- the chapter and section,
- what's wrong or missing (for new questions: the company/loop, round, and the question as asked),
- for code: the script, your Python version, and the traceback.

Edits to the interactive site go in `build/templates/` (and `build/muse.py` for the illustrations); run `python build/build.py` to regenerate `docs/index.html`. Every script must keep running cleanly under `pytest -q`.

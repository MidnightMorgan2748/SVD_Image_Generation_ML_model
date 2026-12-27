"""One-command launcher for the SVD-Powered Reality Engine."""

import uvicorn

if __name__ == "__main__":
    print("\n  SVD Reality Engine — Reconstructing the World from Broken Data")
    print("  Open in your browser: http://127.0.0.1:8000\n")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

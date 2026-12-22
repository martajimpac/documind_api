"""Development tool: shows the best-chunk similarity of each question, to choose RAG_MIN_SIMILARITY.

Run from backend/ with SUPABASE_URL, SUPABASE_SECRET_KEY and MODEL_DIR set (the model is in the
Docker image; locally point MODEL_DIR to a copy of it):

    python -m scripts.calibrate_similarity <user_id> <notebook_id> in_scope.txt out_of_scope.txt

Each text file has one question per line (about 10 each, Spanish and English). The threshold should
sit below the lowest in-scope value and above the highest out-of-scope one when there is a gap;
otherwise prefer the lower value (the model can still answer NOT_FOUND). Questions are only printed
to this terminal, never logged or stored.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.core.config import get_settings
from app.repositories.supabase_repository import SupabaseRepository
from app.services.embedder import Embedder


def best_similarity(repository, embedder, user_id: str, notebook_id: str, question: str) -> float:
    vector = embedder.embed([question])[0]
    chunks = repository.match_chunks(user_id, notebook_id, vector, 6)
    return max((c.similarity for c in chunks), default=0.0)


def main(user_id: str, notebook_id: str, in_scope: Path, out_of_scope: Path) -> None:
    settings = get_settings()
    repository = SupabaseRepository(settings.supabase_url, settings.supabase_secret_key)
    embedder = Embedder(settings.model_dir)
    results: dict[str, list[float]] = {}
    for label, path in (("in scope", in_scope), ("out of scope", out_of_scope)):
        questions = [q.strip() for q in path.read_text(encoding="utf-8").splitlines() if q.strip()]
        values = [best_similarity(repository, embedder, user_id, notebook_id, q) for q in questions]
        results[label] = values
        print(f"\n{label}")
        for question, value in sorted(zip(questions, values), key=lambda pair: pair[1]):
            print(f"  {value:.3f}  {question}")
    low, high = min(results["in scope"]), max(results["out of scope"])
    print(f"\nlowest in scope: {low:.3f}   highest out of scope: {high:.3f}")
    print("gap: pick a value between them" if low > high else "no gap: prefer a value just below the lowest in scope")
    repository.close()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))

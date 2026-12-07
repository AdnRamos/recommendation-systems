"""Download and split the official GroupLens MovieLens 1M ratings."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from ssl import SSLCertVerificationError, create_default_context, CERT_NONE
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "ml-1m.zip"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
RATINGS_COUNT = 1_000_209


def verified_archive(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            downloaded = Path(temporary) / path.name
            try:
                response = urlopen(URL, timeout=60)
            except URLError as exc:
                if not isinstance(exc.reason, SSLCertVerificationError):
                    raise
                # GroupLens may serve an incomplete certificate chain. This
                # one public archive is accepted only after SHA-256 verification.
                context = create_default_context()
                context.check_hostname = False
                context.verify_mode = CERT_NONE
                response = urlopen(URL, timeout=60, context=context)
            with response, downloaded.open("wb") as output:
                copyfileobj(response, output)
            check_hash(downloaded)
            downloaded.replace(path)
    else:
        check_hash(path)
    return path


def check_hash(path: Path) -> None:
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"SHA-256 inválido para {path}. Use o ZIP oficial do GroupLens.")


def load_ratings(path: Path) -> np.ndarray:
    """Read only ratings.dat (user, movie, rating, timestamp)."""
    with ZipFile(path) as archive, archive.open("ml-1m/ratings.dat") as rows:
        ratings = np.fromiter(
            (int(field) for row in rows for field in row.split(b"::", 3)[:3]),
            dtype=np.int32,
        ).reshape(-1, 3)
    if len(ratings) != RATINGS_COUNT:
        raise ValueError(f"Esperadas {RATINGS_COUNT} avaliações no MovieLens 1M.")
    return ratings


def split_ratings(ratings: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw a global 80/20 holdout and return disjoint user-by-movie matrices."""
    # The sorted IDs give a deterministic secondary order for ties.
    users, user_indices = np.unique(ratings[:, 0], return_inverse=True)
    movies, movie_indices = np.unique(ratings[:, 1], return_inverse=True)
    if np.unique(user_indices * len(movies) + movie_indices).size != len(ratings):
        raise ValueError("A base contém pares usuário-filme duplicados.")
    order = np.random.default_rng(seed).permutation(len(ratings))
    split = len(ratings) * 4 // 5
    train = np.zeros((len(users), len(movies)), dtype=np.float32)
    test = np.zeros_like(train)
    for matrix, selected in ((train, order[:split]), (test, order[split:])):
        matrix[user_indices[selected], movie_indices[selected]] = ratings[selected, 2]
    return train, test

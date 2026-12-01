"""In-memory track catalog with deterministic lookup, search, and filtering."""

from __future__ import annotations

from collections.abc import Iterable

from soundscope.models import Track


def _in_range(
    value: float | None,
    min_val: float | None,
    max_val: float | None,
) -> bool:
    """Return True if value satisfies optional bounds; None fails any active bound."""
    if min_val is None and max_val is None:
        return True
    if value is None:
        return False
    if min_val is not None and value < min_val:
        return False
    if max_val is not None and value > max_val:
        return False
    return True


class Catalog:
    """Searchable collection of validated Track objects."""

    def __init__(self, tracks: Iterable[Track]) -> None:
        self._tracks: list[Track] = list(tracks)
        self._by_id: dict[str, Track] = {}
        for track in self._tracks:
            if track.track_id is not None:
                self._by_id[track.track_id] = track

    def __len__(self) -> int:
        return len(self._tracks)

    @property
    def tracks(self) -> list[Track]:
        """Return a shallow copy of all tracks in catalog order."""
        return list(self._tracks)

    def get(self, track_id: str) -> Track | None:
        """Look up a track by track_id."""
        return self._by_id.get(track_id)

    def search(
        self,
        query: str | None = None,
        genre: str | None = None,
        min_tempo: float | None = None,
        max_tempo: float | None = None,
        min_energy: float | None = None,
        max_energy: float | None = None,
        min_valence: float | None = None,
        max_valence: float | None = None,
        min_acousticness: float | None = None,
        max_acousticness: float | None = None,
        rankable_only: bool = False,
    ) -> list[Track]:
        """Filter tracks by text query, genre tag, and optional numeric bounds."""
        norm_query = " ".join(query.lower().split()) if query else None
        norm_genre = " ".join(genre.lower().split()) if genre else None

        results: list[Track] = []
        for track in self._tracks:
            if rankable_only and not track.is_rankable:
                continue
            if norm_query and (
                norm_query not in track.title.lower()
                and norm_query not in track.artist.lower()
            ):
                continue
            if norm_genre and norm_genre not in track.genres:
                continue
            if not _in_range(track.tempo, min_tempo, max_tempo):
                continue
            if not _in_range(track.energy, min_energy, max_energy):
                continue
            if not _in_range(track.valence, min_valence, max_valence):
                continue
            if not _in_range(track.acousticness, min_acousticness, max_acousticness):
                continue
            results.append(track)
        return results

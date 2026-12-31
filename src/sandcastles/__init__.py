"""Score Sandcastles castles from photos."""

from .model import STAR_COLORS, Castle, Tile
from .scoring import Score, score

__all__ = ["STAR_COLORS", "Castle", "Score", "Tile", "read_castle", "score"]


def read_castle(image, config=None):
    """Run the vision pipeline on a BGR image (or path). Returns a PipelineResult."""
    from .pipeline import CastleReader

    return CastleReader(config).read(image)

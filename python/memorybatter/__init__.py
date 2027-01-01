# SPDX-License-Identifier: GPL-3.0-only
"""Local hybrid retrieval. The default client needs no third-party Python packages."""
from .client import MemoryDB, MemoryDBError
from .encoder import Encoder
from .archive import Archive
from .tuning import calibrate
from .relevance import fit_ranking
from .library import MediaDB
from .vision import OCR, VisionEncoder
from .speech import WhisperTranscriber

__all__ = ["Archive", "Encoder", "MemoryDB", "MemoryDBError", "MediaDB", "VisionEncoder",
           "OCR", "WhisperTranscriber", "calibrate", "fit_ranking"]
__version__ = "0.3.0"

from importlib.metadata import PackageNotFoundError, version

from .api import evaluate, load, make, resume, save, train
from .checkpoints import checkpoint_info
from .export import export_onnx
from .gym import GymGame as from_gym
from .imitation import imitate
from .portable import export_csharp
from .selection import PolicySelector
from .unity import from_unity
from .validation import check_game

try:
    __version__ = version("playagents")
except PackageNotFoundError:
    __version__ = "0+source"

__all__ = [
    "PolicySelector",
    "__version__",
    "check_game",
    "checkpoint_info",
    "evaluate",
    "export_csharp",
    "export_onnx",
    "from_gym",
    "from_unity",
    "imitate",
    "load",
    "make",
    "resume",
    "save",
    "train",
]

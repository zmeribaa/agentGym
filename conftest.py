"""Put the project root on sys.path so `import agentgym` works in tests without install."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

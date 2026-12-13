import os
import tempfile

# Tests must not read or evict the real mesh cache.
os.environ["PRONG_CACHE_DIR"] = tempfile.mkdtemp(prefix="prong-test-cache-")

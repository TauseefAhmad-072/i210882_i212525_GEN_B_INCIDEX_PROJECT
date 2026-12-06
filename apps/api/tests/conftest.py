import os
import tempfile

os.environ["INCIDEX_DATA_DIR"] = tempfile.mkdtemp(prefix="incidex_test_")
os.environ["INCIDEX_LLM_BACKEND"] = "rules"

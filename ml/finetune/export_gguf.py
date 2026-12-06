#!/usr/bin/env python
"""Convert the merged model to GGUF (q8_0, ~3.3 GB for 3B) and register it in Ollama as 'incidex-3b'."""
import subprocess
import sys
from pathlib import Path

H = Path(__file__).parent
merged, llama, gguf = H / "merged", H / "llama.cpp", H / "incidex-3b-q8_0.gguf"


def run(*a):
    print("+", *a)
    subprocess.check_call([str(x) for x in a])


if not merged.exists():
    sys.exit("Run merge_lora.py first")
if not llama.exists():
    run("git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", llama)
run(sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf", "numpy")
run(sys.executable, llama / "convert_hf_to_gguf.py", merged, "--outfile", gguf, "--outtype", "q8_0")
(H / "Modelfile").write_text(f'''FROM ./{gguf.name}
TEMPLATE """{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0
''', encoding="utf-8")
run("ollama", "create", "incidex-3b", "-f", H / "Modelfile")
print("Done. Set INCIDEX_MODEL=incidex-3b (or INCIDEX_MODEL_EXTRACT / _CLASSIFY) in .env and restart the API.")

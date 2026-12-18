mkdir -p p5_RAG
cd p5_RAG

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install ollama chromadb pypdf


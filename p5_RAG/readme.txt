mkdir -p p5_RAG
cd p5_RAG

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install ollama chromadb pypdf

# Check ollama
ollama --version

# Pull model
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text


# Easier ollama setup
curl -fsSL https://ollama.com/install.sh | sh

ollama list


python -u DoKhoaProb5RAG.py | tee rag-output.txt
python -u DoKhoaProb5RAG-2.py | tee rag-output-2.txt
.PHONY: backend check-ollama pull-model setup clean

PYTHON    := $(shell pyenv root 2>/dev/null && echo "$$(pyenv root)/versions/3.12.13/bin/python3" || which python3.12 || which python3)
VENV_DIR  := .venv
VENV_PY   := $(VENV_DIR)/bin/python
VENV_PIP  := $(VENV_DIR)/bin/pip
OLLAMA_MODEL ?= llama3.2

# Create virtualenv if it does not exist
$(VENV_DIR):
	@echo "==> Creating virtual environment in $(VENV_DIR)..."
	@$(PYTHON) -m venv $(VENV_DIR)
	@echo "  [ok] venv created."

# Install only missing Python dependencies into the venv
backend: $(VENV_DIR)
	@echo "==> Checking Python dependencies..."
	@unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; \
	$(VENV_PIP) install --quiet --upgrade pip
	@while IFS= read -r pkg || [ -n "$$pkg" ]; do \
		[ -z "$$pkg" ] && continue; \
		case "$$pkg" in \#*) continue ;; esac; \
		name=$$(echo "$$pkg" | sed 's/[>=<!].*//' | tr '[:upper:]' '[:lower:]'); \
		if $(VENV_PY) -c "import importlib, sys; \
			override = {'pymupdf': 'fitz', 'faiss-cpu': 'faiss', 'sentence-transformers': 'sentence_transformers'}; \
			mod = override.get('$$name', '$$name'.replace('-','_')); \
			sys.exit(0 if importlib.util.find_spec(mod) else 1)" 2>/dev/null; then \
			echo "  [ok]     $$pkg"; \
		else \
			echo "  [installing] $$pkg"; \
			unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && $(VENV_PIP) install --quiet "$$pkg"; \
		fi; \
	done < requirements.txt
	@echo "==> Python dependencies ready."
	@echo "==> Starting Notebook RAG..."
	@$(VENV_DIR)/bin/streamlit run app.py

# Check that Ollama binary is available
check-ollama:
	@echo "==> Checking for Ollama..."
	@command -v ollama >/dev/null 2>&1 || { \
		echo "  [error] Ollama not found. Install from https://ollama.com then re-run."; \
		exit 1; \
	}
	@echo "  [ok] Ollama is installed."

# Pull the Ollama model if not already present
pull-model: check-ollama
	@echo "==> Checking Ollama model '$(OLLAMA_MODEL)'..."
	@ollama list 2>/dev/null | grep -q "$(OLLAMA_MODEL)" && \
		echo "  [ok]  model '$(OLLAMA_MODEL)' already pulled." || \
		(echo "  [pulling] ollama pull $(OLLAMA_MODEL)..." && ollama pull $(OLLAMA_MODEL))

# Full setup: venv + deps + model
setup: backend pull-model
	@echo ""
	@echo "==> Setup complete. Start Ollama with:  ollama serve"
	@echo "==> Then launch the app with:           $(VENV_DIR)/bin/streamlit run app.py"

# Remove venv, caches and .pyc files
clean:
	@echo "==> Cleaning..."
	rm -rf $(VENV_DIR)
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "  [done]"

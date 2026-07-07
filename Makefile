.PHONY: help venv install test cov demo clean

PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin

help:
	@echo "Targets:"
	@echo "  make install   Create a venv and install the package (editable) + dev deps"
	@echo "  make test      Run the pytest suite"
	@echo "  make cov       Run tests with a coverage report"
	@echo "  make demo      Analyze the bundled sample review"
	@echo "  make clean     Remove build/venv/cache artifacts"

$(VENV):
	$(PYTHON) -m venv $(VENV)

install: $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

test:
	$(BIN)/python -m pytest

cov:
	$(BIN)/python -m pytest --cov=nlp_insights --cov-report=term-missing

demo:
	$(BIN)/nlp-insights analyze samples/review.txt

clean:
	rm -rf $(VENV) build dist *.egg-info .pytest_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

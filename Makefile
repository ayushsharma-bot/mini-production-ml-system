# Convenience targets (Linux/macOS). On Windows run the commands in README.md directly.
PY ?= python

.PHONY: install data eda train evaluate robustness all serve benchmark drift test

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.data_pipeline

train:
	$(PY) -m src.train

evaluate:
	$(PY) -m src.evaluate

robustness:
	$(PY) -m src.robustness

eda:
	$(PY) -m src.eda

all: data eda train evaluate robustness drift benchmark test

serve:
	uvicorn serving.app:app --host 0.0.0.0 --port 8000

benchmark:
	$(PY) -m serving.benchmark --spawn-server

drift:
	$(PY) -m monitoring.drift --scenarios

test:
	$(PY) -m pytest

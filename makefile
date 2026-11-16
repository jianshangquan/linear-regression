PYTHON ?= python3

LEARNING_RATE ?= 0.05
EPOCHS ?= 200
SEED ?= 42

.PHONY: install data run notebook clean

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) src/main.py data --seed $(SEED)

run:
	$(PYTHON) src/main.py run --learning-rate $(LEARNING_RATE) --epochs $(EPOCHS) --seed $(SEED)

notebook:
	jupyter notebook jupyter-notebook/linear_regression.ipynb

# Remove generated artifacts (keeps source).
clean:
	rm -rf output
	rm -f dataset/regression.csv dataset/true_params.csv
	find . -type d -name '__pycache__' -exec rm -rf {} +
	find . -type d -name '.ipynb_checkpoints' -exec rm -rf {} +

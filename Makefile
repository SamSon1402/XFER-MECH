.PHONY: install test data train transfer compare notebook clean

install:
	pip install -e ".[dev,notebook]"

test:
	pytest

data:
	python scripts/generate_data.py --config configs/quick.yaml

train:
	python scripts/train.py --config configs/quick.yaml --model xfermech --run-name xfermech_quick

transfer:
	python scripts/transfer_benchmark.py --config configs/quick.yaml --checkpoint runs/xfermech_quick/best.pt

compare:
	python scripts/compare_models.py --config configs/quick.yaml

notebook:
	jupyter notebook notebooks/inspect_cross_embodiment_transfer.ipynb

clean:
	rm -rf runs data/*.npz

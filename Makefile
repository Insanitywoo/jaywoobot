.PHONY: check-env

check-env:
	uv run python scripts/check_env.py


.PHONY: inspect-dataset

inspect-dataset:
	uv run python scripts/inspect_dataset.py


.PHONY: read-sample

read-sample:
	uv run python scripts/read_sample.py


.PHONY: test-dataloader

test-dataloader:
	uv run python scripts/test_dataloader.py

# Reproducibility targets for National Bridge Inspection Audit
#
#   make test          -- run synthetic unit tests across alg and cgm_ml
#   make verify-paper  -- verify all 185 manuscript checks and 0 privacy findings on Source_Data.xlsx
#                         and regenerate manuscript/SI LaTeX tables from docs/research/measurements/

.PHONY: test verify-paper

test:
	cd ml && uv run --group dev --group analysis --group report pytest

verify-paper:
	cd ml && uv run --group analysis --group report python ../docs/paper/paper_national/scripts/source_data.py --check
	@mkdir -p tmp_verify
	cd ml && PYTHONPATH=src:../alg uv run --group analysis python ../docs/paper/paper_national/scripts/table_confirm.py
	cd ml && PYTHONPATH=src:../alg uv run --group analysis python ../docs/paper/paper_national/scripts/table_si_expert.py
	cd ml && PYTHONPATH=src:../alg uv run --group analysis python ../docs/paper/paper_national/scripts/table_si_institutional.py
	@rm -rf tmp_verify
	@echo "OK: 185/185 Source Data checks and table generators verified from committed aggregate JSONs."

.PHONY: reproduce
reproduce:
	python src/report.py
	python src/plot.py
	python -m unittest discover -s tests -v

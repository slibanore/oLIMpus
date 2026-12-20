.PHONY: init install dev version clean

init:
	pip install -r requirements.txt

install:
	pip install .

dev:
	pip install -e .

version:
	@python -c "g={'__file__':'oLIMpus/_version.py'}; exec(open('oLIMpus/_version.py').read(), g); print(g['get_version']())"

clean:
	rm -rf build dist *.egg-info
	find . -name __pycache__ -type d -exec rm -rf {} +

.PHONY: setup run test eval build-ui

ifeq ($(OS),Windows_NT)
	PYTHON_SYS := python
else
	PYTHON_SYS := python3.12
endif

setup:
	$(PYTHON_SYS) scripts/tasks.py setup

build-ui:
	$(PYTHON_SYS) scripts/tasks.py build-ui

run:
	$(PYTHON_SYS) scripts/tasks.py run

test:
	$(PYTHON_SYS) scripts/tasks.py test

eval:
	$(PYTHON_SYS) scripts/tasks.py eval

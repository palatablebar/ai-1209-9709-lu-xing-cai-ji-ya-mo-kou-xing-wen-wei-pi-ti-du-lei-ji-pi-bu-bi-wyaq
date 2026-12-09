PYTHONPATH := src

.PHONY: test demo bench press-check press-bench fault-replay serve

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli bench --items 1500 --batch-size 50

press-check:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli press-check --items 120

press-bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli press-bench --items 1000 --batch-size 50

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli serve --host 0.0.0.0 --port 8000

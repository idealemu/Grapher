# Simple Grapher for CSV data

Tried of making a new Matplotlib or Plotly script every time you have
another random CSV you want to visualise ?
That was my case.

So I made this basic generalized graphing script to address this issue.

The script takes any CSV (with headers), and a config.toml file which
specifies how to produce the graph.

Both Matplotlib and Plotly backends are available.

## Setup
I recommend using a virtual environment: `python3 -m venv venv`
then `source venv/bin/activate.yourShell` and finally `pip install -r requirements.txt`.

## Template config generation
You can create a template configuration file using:
`python3 graph.py --create`
Then edit the file (you can look at `Tests/test_config.toml` for inspiration) 
to your liking.

## Example usage:
```
Grapher/Test main*
venv ❯ python3 graph.py test.csv --backend plotly
```

## AI Disclaimer
Since this is a simple tooling script only, it was written with the assistance 
of an LLM.

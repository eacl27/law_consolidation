"""Helpers shared by the analysis scripts (standard library only, Python 3.10 or later).

Modules:
  files  read and write CSV, JSON, JSONL and text files with explicit format options
  keys   statutes and unit keys
  stats  cluster bootstrap

A script in ``analysis/<folder>/`` imports them after putting the repository root on
``sys.path``::

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from analysis.common import files, keys, stats
"""

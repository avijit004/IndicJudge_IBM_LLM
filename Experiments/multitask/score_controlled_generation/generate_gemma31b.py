"""Generate Gemma 31B examples; accepts all generate.py options."""
import sys
from generate import cli_entry

if __name__ == '__main__':
    sys.exit(cli_entry('gemma31b'))

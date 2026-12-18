"""Compile the LaTeX paper from the project directory."""
import subprocess
from pathlib import Path

if __name__ == '__main__':
    subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','report.tex'],
                   cwd=Path(__file__).resolve().parent, check=True)

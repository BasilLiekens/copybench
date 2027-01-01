# Copybench

This repository contains some simple benchmark code that is used for [Scipy issue #24340](https://github.com/scipy/scipy/issues/24340) and [SciPy issue #27385](https://github.com/scipy/scipy/issues/27385). 
It contains a number of "copy-and-transpose" techniques that allow to investigate the impact of these different techniques alongside the impact of lumping finiteness checks in them.
Since the code is used to investigate performance of functions that are intended to be used inside of SciPy, a lot of code in this repository is either copied from or heavily inspired by code from the [SciPy repository](https://github.com/scipy/scipy).

## Folder structure
The source code for the package can be found under `src`. This can be installed through `pip install .` which will automatically install all required dependencies. 
The main script `main.py` is located in the folder `scripts` and can thus be ran using `python scripts/main.py`.
A very basic testsuite has been included in the folder `tests`.

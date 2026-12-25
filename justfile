@_default:
    @just --list

# build java stubs into ./typings
build-stubs:
    uv run scripts/stubgen.py 'org.openmicroscopy:formats-gpl:RELEASE' --prefix loci --prefix ome --prefix java

# run tests quickly with coverage
test *ARGS:
    uv run pytest -n 6 --cov --cov-report=xml --cov-report=term-missing {{ARGS}}
    uv run diff-cover coverage.xml --compare-branch=upstream/main

# run linting and type checking
check:
    uv run prek -a --hook-stage=manual

# clone bioformats repository
clone-bioformats:
    git clone https://github.com/ome/bioformats

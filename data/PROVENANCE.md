# Data provenance

## What the data is

**NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation) turbofan engine degradation data, the four **training** sets FD001 to FD004. Each file is a fleet of simulated engines run from a healthy start to failure. Every row is one operating cycle of one engine: unit number, cycle number, three operational settings and 21 sensor channels, space separated, 26 columns, no header.

The data are produced by a physics-based simulator, not recorded from physical engines. They are the standard public run-to-failure benchmark for prognostics, but they are simulated, noise is injected, and the fault models are simple. See Limitations in the README.

| Subset | Engines | Rows | Operating conditions | Fault modes |
|---|---:|---:|---:|---|
| FD001 | 100 | 20,631 | 1 | HPC degradation |
| FD002 | 260 | 53,759 | 6 | HPC degradation |
| FD003 | 100 | 24,720 | 1 | HPC and fan degradation |
| FD004 | 249 | 61,249 | 6 | HPC and fan degradation |

The counts in this table were computed from the committed files (parsed engine counts: FD001 100, FD002 260, FD003 100, FD004 249; see `tests/test_data.py`). NASA's `readme.txt` lists 248 training and 249 test trajectories for FD004. The file here has 249 training engines. As an extra check I counted engines in the upstream mirror's `test_FD004.txt` (not committed, not used in this project): it has 248, so the readme's two FD004 numbers are swapped relative to the files. This was verified from the mirror's files only; I could not check NASA's own server. The data were used as found.

The official `test_FD00x.txt` files (truncated trajectories) and `RUL_FD00x.txt` files are **not used**. Alerts need the full path to failure to be scored, which only the training files contain.

## Where it came from

| | |
|---|---|
| Original publisher | NASA Prognostics Center of Excellence (PCoE), NASA Ames Research Center |
| Original page | <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data> (download `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`) |
| Copy used here | GitHub mirror <https://github.com/edwardzjl/CMAPSSData>, branch `master`, commit `ed40e40e38f95fcfb84a8f48972a3f22a46fbb1d` (the commit recorded in the zip downloaded from `codeload.github.com` on 2026-12-23) |
| Fetch URLs | `https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/train_FD00{1,2,3,4}.txt` |
| Cross-check | The four files were compared byte for byte (SHA-256) with a second, independent GitHub copy (`ericlrf/rul`, `CMAPSSData/`, commit `32a349561afcdbb18fe1bd87dc0680f1975de17a`). All four hashes are identical. I could not reach the NASA server from my build environment, so I have **not** compared against NASA's own zip. Row counts and engine counts match the published description of the benchmark. |

## Citation

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", *Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08)*, Denver, CO, October 2008.

## Licence and terms

The NASA catalogue page lists the licence as "not specified" and the access level as public. NASA data are generally works of the US government, which are not subject to copyright in the United States, but **that is my reading, not a licence grant**, and the mirror repository carries no licence file either. I redistribute the four training files, unmodified in content, in gzip form for reproducibility and ask that you cite the paper above. If you reuse the data, check NASA's current terms. The MIT licence in this repository covers my code only, not the data.

## Files in `data/raw/` and their checksums

The committed files are the upstream text files compressed with gzip (level 9, header timestamp zeroed). The SHA-256 of the **decompressed** bytes must equal the upstream hash; `tests/test_data.py` and `python -m predmaint.fetch --verify` check this.

| File | SHA-256 of upstream text file (decompressed) | Bytes (decompressed) |
|---|---|---:|
| `train_FD001.txt.gz` | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` | 3,515,356 |
| `train_FD002.txt.gz` | `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f` | 9,082,480 |
| `train_FD003.txt.gz` | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` | 4,213,862 |
| `train_FD004.txt.gz` | `27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218` | 10,350,705 |
| `NASA_readme.txt` | `4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b` | 2,442 |

Total committed data is about 7 MB. `python -m predmaint.fetch` re-downloads the uncompressed files from the URLs above into `data/raw_download/` (git-ignored) and verifies them against these hashes, so a reader can confirm the committed copy matches upstream.

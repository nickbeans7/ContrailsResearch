# PyContrails Research Instructions

This repository contains Python scripts for investigating aviation fuel properties, nvPM emissions, contrail ice crystal formation, lifetime, and climate forcing.

## Official source code

The official PyContrails repository is cloned to:
/tmp/pycontrails-source

Official documentation:
https://py.contrails.org

When explaining or modifying PyContrails functionality:
- Inspect the official source code.
- Verify functions against the installed package version.
- Read relevant tests and documentation.
- Cite source file paths and function names.
- Never invent function arguments or output variables.
- Do not modify the official source repository.

## Research project

My scripts are located in scripts/.
Fuel data is in data/.
Scientific publications are in references/.

Important models:
Cocip, Emissions, PSFlight, ERA5, JetA,
HistogramMatching.

## Research priorities

- Predict nvPM EI from fuel properties.
- Calculate initial contrail ice crystal numbers.
- Calculate contrail lifetime and energy forcing.
- Compare fuels with ECLIF and NEOFUELS data.
- Validate results against Wang et al. (2026).

## Coding rules

Keep existing aircraft, flight paths, meteorology,
and model parameters unchanged unless requested.

Distinguish measured data from model predictions.
Explain physical assumptions and calculation units.
Report any differences between PyContrails versions.

Do not execute expensive ERA5 downloads or full
CoCiP simulations without explicit instruction.

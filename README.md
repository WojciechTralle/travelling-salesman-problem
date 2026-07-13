# Travelling Salesman Problem

This repository contains Python implementations of several classical algorithms for solving the **Travelling Salesman Problem (TSP)**, one of the best-known combinatorial optimization problems.

## Algorithms

The repository includes implementations of:

- **Brute-force search** (exact algorithm)
  - Enumerates all possible tours.
  - Time complexity: **O(n!)**

- **Held–Karp dynamic programming** (exact algorithm)
  - Uses dynamic programming with bit masking.
  - Time complexity: **O(n² 2ⁿ)**

- **MST approximation algorithm** (approximation algorithm)
  - Based on a Minimum Spanning Tree.
  - Produces a tour whose length is at most twice the optimal tour for metric TSP.
  - Time complexity: **O(n²)** (depending on the MST implementation)

## Repository contents

- `brute_force.py` — brute-force TSP solver
- `held_karp.py` — Held–Karp dynamic programming algorithm
- `mst_approximation.py` — MST-based approximation algorithm
- `travelling_salesman_problem_report.pdf` — project report
- `travelling_salesman_problem_python_implementations.pdf` — implementation details

## Requirements

The programs use standard Python together with several scientific libraries.

Install the dependencies with

```bash
pip install matplotlib networkx numpy
```

(if required by your local environment).

## Background

This project was completed as part of a university algorithms course and explores both **exact** and **approximation** methods for the Travelling Salesman Problem. The accompanying report discusses the underlying theory and compares the implemented algorithms.

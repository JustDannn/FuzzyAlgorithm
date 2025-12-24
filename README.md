# Fuzzy Logic System - Credit Risk & Scholarship Eligibility

Implementation of Fuzzy Logic Systems for **Credit Risk Assessment** and **Scholarship Eligibility** using Mamdani Inference Method without external fuzzy libraries.

> **Course:** Artificial Intelligence  
> **Institution:** Telkom University  
> **Project Type:** Final Project

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [System 1: Credit Risk Assessment](#system-1-credit-risk-assessment)
- [System 2: Scholarship Eligibility](#system-2-scholarship-eligibility)
- [Methodology](#methodology)
- [Results](#results)
- [Technologies](#technologies)

---

## Overview

This project implements two fuzzy logic systems from scratch (without using fuzzy libraries like scikit-fuzzy) to demonstrate the understanding of fuzzy logic concepts:

1. **Credit Risk Assessment System** - Evaluates 50 loan applicants and selects the top 10 with the lowest credit risk
2. **Scholarship Eligibility System** - Determines student eligibility for scholarships based on academic and financial criteria

Both systems implement:

- Custom membership functions (Trapezoidal, Triangular, Linear)
- Mamdani inference with Min-Max operators
- Centroid defuzzification
- Comprehensive visualizations

---

## Project Structure

```
RisikoKreditFuzzyfication/
│
├── 📓 resiko_kredit.ipynb          # Credit Risk Analysis Notebook
├── 📓 pemberian_beasiswa.ipynb     # Scholarship Eligibility Notebook
│
├── 📊 resiko_kredit.csv            # Credit risk input data (50 applicants)
├── 📊 mahasiswa_cpb.csv            # Student scholarship data (10 students)
│
├── 📈 peringkat.csv                # Credit risk ranking output
├── 📈 hasil_kelayakan_beasiswa.csv # Scholarship eligibility output
│
└── 📄 README.md                    # This file
```

---

## Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Setup

1. **Clone or download the project**

   ```bash
   cd RisikoKreditFuzzyfication
   ```

2. **Create virtual environment (optional but recommended)**

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # or
   .venv\Scripts\activate     # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install pandas numpy matplotlib seaborn jupyter
   ```

4. **Run Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

---

## System 1: Credit Risk Assessment

### Objective

Select **10 loan applicants** with the **lowest credit risk scores** from 50 applicants.

### Input Variables

| Variable             | Range            | Linguistic Terms       |
| -------------------- | ---------------- | ---------------------- |
| **Gaji (Salary)**    | 0-30 million IDR | RENDAH, SEDANG, TINGGI |
| **Cicilan (Loan %)** | 0-100%           | KECIL, SEDANG, BESAR   |

### Output Variable

| Variable          | Range | Linguistic Terms       |
| ----------------- | ----- | ---------------------- |
| **Risiko (Risk)** | 0-100 | RENDAH, SEDANG, TINGGI |

### Membership Functions

```
GAJI (Salary):
├── RENDAH:  Trapezoid (0, 0, 5, 10)
├── SEDANG:  Triangle  (7, 13, 19)
└── TINGGI:  Trapezoid (15, 22, 30, 30)

CICILAN (Loan Percentage):
├── KECIL:   Trapezoid (0, 0, 15, 30)
├── SEDANG:  Triangle  (20, 40, 60)
└── BESAR:   Trapezoid (50, 65, 100, 100)

RISIKO (Risk Score):
├── RENDAH:  Trapezoid (0, 0, 20, 40)
├── SEDANG:  Triangle  (30, 50, 70)
└── TINGGI:  Trapezoid (60, 80, 100, 100)
```

### Fuzzy Rules (9 Rules)

| Rule | IF Gaji | AND Cicilan | THEN Risiko |
| ---- | ------- | ----------- | ----------- |
| R1   | RENDAH  | KECIL       | SEDANG      |
| R2   | RENDAH  | SEDANG      | TINGGI      |
| R3   | RENDAH  | BESAR       | TINGGI      |
| R4   | SEDANG  | KECIL       | RENDAH      |
| R5   | SEDANG  | SEDANG      | SEDANG      |
| R6   | SEDANG  | BESAR       | TINGGI      |
| R7   | TINGGI  | KECIL       | RENDAH      |
| R8   | TINGGI  | SEDANG      | RENDAH      |
| R9   | TINGGI  | BESAR       | SEDANG      |

### Method Comparison

The system also implements and compares three fuzzy inference methods:

- **Mamdani** - Uses Min for implication, Centroid for defuzzification
- **Sugeno** - Uses weighted average with constant outputs
- **Tsukamoto** - Uses monotonic membership functions with inverse calculation

---

## System 2: Scholarship Eligibility

### Objective

Determine scholarship eligibility for students based on academic performance and family income.

### Input Variables

| Variable             | Range    | Linguistic Terms                   |
| -------------------- | -------- | ---------------------------------- |
| **TOEFL**            | 250-500  | RENDAH, MENENGAH, TINGGI           |
| **IPK (GPA)**        | 1-4      | KURANG, CUKUP, BAGUS               |
| **Penghasilan Ortu** | 0-2M IDR | KECIL, SEDANG, BESAR, SANGAT BESAR |

### Output Variable

| Variable            | Range | Linguistic Terms |
| ------------------- | ----- | ---------------- |
| **Nilai Kelayakan** | 0-100 | RENDAH, TINGGI   |

### Output Membership Functions

```
KELAYAKAN (Eligibility Score):
├── RENDAH: μ=1 for x∈[0,50], linear decrease (50→80), μ=0 for x∈[80,100]
└── TINGGI: μ=0 for x∈[0,50], linear increase (50→80), μ=1 for x∈[80,100]
```

### Fuzzy Rules (5 Rules)

| Rule | Condition                                         | Output |
| ---- | ------------------------------------------------- | ------ |
| R1   | IPK BAGUS AND (Penghasilan KECIL OR SEDANG)       | TINGGI |
| R2   | IPK BAGUS AND (Penghasilan BESAR OR SANGAT BESAR) | RENDAH |
| R3   | IPK CUKUP AND (Penghasilan KECIL OR SEDANG)       | RENDAH |
| R4   | TOEFL TINGGI AND (Penghasilan KECIL OR SEDANG)    | TINGGI |
| R5   | TOEFL MENENGAH AND (Penghasilan KECIL OR SEDANG)  | TINGGI |

### Eligibility Criteria

- **LAYAK (Eligible)**: Score ≥ 50
- **TIDAK LAYAK (Not Eligible)**: Score < 50

---

## Methodology

### 1. Fuzzification

Converts crisp input values into fuzzy membership degrees using membership functions.

```python
def trapesium(x, a, b, c, d):
    # Trapezoidal membership function

def segitiga(x, a, b, c):
    # Triangular membership function

def linear_naik(x, a, b):
    # Linear increasing membership function

def linear_turun(x, a, b):
    # Linear decreasing membership function
```

### 2. Inference (Mamdani)

- **AND operator**: MIN (intersection)
- **OR operator**: MAX (union)
- **Implication**: MIN (clipping)
- **Aggregation**: MAX (combining rule outputs)

### 3. Defuzzification (Centroid)

Calculates the center of gravity of the aggregated fuzzy set:

$$z^* = \frac{\int z \cdot \mu_{agg}(z) \, dz}{\int \mu_{agg}(z) \, dz}$$

Discrete approximation:
$$z^* = \frac{\sum_{i} z_i \cdot \mu_{agg}(z_i)}{\sum_{i} \mu_{agg}(z_i)}$$

---

## Results

### Credit Risk Assessment

- Successfully ranked 50 applicants by credit risk score
- Top 10 lowest risk applicants identified for loan approval
- Comparison shows consistent results across Mamdani, Sugeno, and Tsukamoto methods

### Scholarship Eligibility

- Evaluated 10 students for scholarship eligibility
- Clear separation between eligible and non-eligible candidates
- Students with high GPA/TOEFL and low family income prioritized

### Output Files

- `peringkat.csv` - Credit risk ranking results
- `hasil_kelayakan_beasiswa.csv` - Scholarship eligibility results

---

<p align="center">
  <i>Built with ❤️ avv</i>
</p>

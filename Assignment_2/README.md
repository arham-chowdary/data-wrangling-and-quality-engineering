# Assignment 2 — Data cleansing, audit and transformation

A collaborative workflow for diagnosing and repairing dirty commerce data, recovering missing values using business rules, and removing anomalous delivery-charge records using seasonal regression residuals.

## Methods

- Least-squares product price inference from shopping carts.
- Four season-specific delivery-charge regression models.
- VADER sentiment verification, single-field repair and rule-based imputation.
- Field-level audit trail, read-back validation and deliberately damaged negative tests.
- Customer profiling and comparison of standardisation, min-max scaling and nonlinear transformations; no clustering model is fitted.

## Run locally

Install `requirements.txt` and Jupyter. Restore the authorised `Group018_A2/` input package beside the notebook, including its frozen NLTK resources. Run `Group018_solution.ipynb` from this directory. The helper module and script are retained in their submitted layout. The notebook generates three cleaned CSVs and `audit_log.csv` in this directory. Submitted notebook narrative reports 500 dirty, 500 missing and 475 retained outlier-batch records. This portfolio copy has not been rerun.

Individual contribution: foundation, EDA, price inference and seasonal models (as recorded in the submitted contribution table).

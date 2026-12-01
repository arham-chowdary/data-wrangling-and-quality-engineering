# Assignment 1 — Multi-source commerce integration

Integrate JSON commerce records and XML operations records into six relational tables. The submitted workflow maps 111 fields, normalises types, cleans multilingual narratives, reconciles overlapping business keys, and checks arithmetic, temporal and referential integrity.

| Table | Rows reported in project | Fields |
|---|---:|---:|
| orders | 5,000 | 23 |
| order_items | 15,618 | 6 |
| customers | 500 | 20 |
| deliveries | 5,000 | 20 |
| products | 1,000 | 21 |
| product_reviews | 7,000 | 21 |

## Files and execution

- `Group018_solution.ipynb` and `.py`: integration and validation workflow.
- `Group018_text_functions.py`: reusable text utilities.
- `Group018_source_to_target_mapping.csv`: field lineage.
- `Group018_EDA.ipynb`: collaborative exploratory analysis of sales, reviews and delivery performance.

Run from this directory with authorised `raw_input/` and `templates/` files restored as required by the notebook, including the data dictionary. Install pandas, numpy, matplotlib and Jupyter, plus any additional dependencies imported by the notebooks. Run the solution before EDA. Generated CSVs belong in `outputs/`. This portfolio copy has not been rerun.

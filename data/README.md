# Data

`features/` holds the prepared dataset, with one row per completed order, split by date:

| File | Period | Orders |
|---|---|---|
| `train.csv` | January 2015 to December 2016 | 39,950 |
| `validation.csv` | January to June 2017 | 9,876 |
| `test.csv` | July 2017 to January 2018 | 13,068 |

This is all the app needs to run.

## Rebuilding it from the original

The original files are too large for this repository. To rebuild the dataset:

1. Download `DataCoSupplyChainDataset.csv` from [Mendeley Data](https://data.mendeley.com/datasets/8gx2fvg2k6/5) and place it in `data/raw/`.
2. From the project root, run:

   ```bash
   python -m src.cleaning
   python -m src.pipeline
   ```

Cleaning removes cancelled orders, suspected fraud and three records with broken addresses, then combines order lines into orders.

## Source

Constante, Fabian; Silva, Fernando; Pereira, António (2019), "DataCo Smart Supply Chain for Big Data Analysis", Mendeley Data, V5, doi: [10.17632/8gx2fvg2k6.5](https://doi.org/10.17632/8gx2fvg2k6.5). Licensed under CC BY 4.0.

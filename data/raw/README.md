# data/raw

Leave this folder empty to use the built-in synthetic demo data (it is generated
automatically the first time you run the app or `python -m src.bootstrap`).

To analyse real data, put CSV files here instead and rebuild
(`python -m src.bootstrap --force`, or the "Rebuild data & model" button in the app):

* **Olist** (Kaggle "Brazilian E-Commerce Public Dataset by Olist"): copy the
  `olist_*.csv` files plus `product_category_name_translation.csv` here.
* **Your own data**: `orders.csv` with at least a customer id, an order date and an
  amount (or unit price) column, plus optional `customers.csv`. Common column names
  are recognised automatically (e.g. `CustomerID`, `InvoiceDate`, `UnitPrice`, `price`,
  `revenue`, `rating`, `customer_city`). See the README section "Use your own data".

Delete the generated `customers.csv`, `orders.csv` and `SYNTHETIC_DATA.txt` first,
otherwise the synthetic files are used.

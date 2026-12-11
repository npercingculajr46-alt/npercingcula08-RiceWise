RiceWise | Lawrence C. Resomadero | BSIS | Agusan del Sur State University
Proposed locale: Rosario, Agusan del Sur
SYNTHETIC DEMONSTRATION DATA ONLY. No actual retailers, transactions, local prices or suppliers are represented.
Period: 2023-01-01 to 2025-12-31 inclusive (1096 days).
15 retailers, 6 products, 10 suppliers, 98,640 daily sales records, 14,095 completed deliveries.
Each sale record is a retailer-product-day summary, not an individual transaction. All quantities are kg; monetary amounts are PHP.
Join on retailer_id, product_id, supplier_id. delivery_id links received stock to completed deliveries; blanks mean no delivery that day. delivery_days is blank on non-delivery days. previous_day_sales_kg is blank on the first date per retailer/product.
Inventory: opening + received - sold = remaining; next opening = previous remaining. stockout_status=1 if closing stock is zero (not necessarily unmet demand). estimated_demand_kg = quantity_sold_kg + unmet_orders_kg (simulated attempted demand).
Purchase price in daily_sales is a simulated reference unit price, not actual inventory cost or a FIFO valuation. Delivery cost is quantity times simulated delivery price. Revenue is sold times selling price.
Simulation uses fixed random seed 42, seasonal and weekday demand, price variation, replenishment thresholds and variable supplier lead times. Orders not received by end of 2025 are excluded from deliveries.
Modeling: use chronological train/test splits, lagged sales and known future calendar/price inputs; do not use same-day closing stock, unmet orders or actual sales as predictors of same-day demand. Compare forecasts against naive/seasonal baselines. Fit models only on training data. Synthetic model scores do not establish real-world accuracy.
Validation: unique sales/delivery IDs, continuous daily inventory, nonnegative stock, balanced demand, linked delivery IDs and matching total received quantities verified.
Replace with authorized local records before drawing research conclusions. Avoid uploading identifiable or confidential business records to public apps.

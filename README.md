# Bad Debt Risk Explorer

The frontend sends a customer ID to the FastAPI app. The app finds that customer's record, prepares its features, and passes them through the trained CatBoost model to estimate the risk of bad debt.

The app also runs the record through bootstrap model refits to calculate a 95% prediction interval. It returns the customer details, raw risk score, interval, and a verdict: **Bad** at a score of 0.5 or higher; otherwise **Good**. The frontend displays these results.

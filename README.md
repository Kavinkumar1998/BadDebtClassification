# Bad Debt Risk Explorer

The frontend offers six synthetic demo customer IDs. The FastAPI app creates the selected profile's features and passes them through the saved preprocessing and feature-selection steps before scoring it with the trained CatBoost model.

The app also scores the profile with bootstrap model refits to calculate a 95% interval. It displays the profile, raw risk score, interval, and verdict: **Bad** at 0.5 or higher; otherwise **Good**. The demo profiles are synthetic; the trained model artifact must be installed at runtime for predictions.

# Numeric yield on unseen substrates

The 19 eligible released holdouts span all ten iterations and reproduce the Request 100 row counts for both scopes. Across those partitions, there are 52,427 unseen and 148,737 total test observations, counting repeats. Eligibility requires at least 100 test rows with both aryl halide and amine absent from training, and both released binary success labels present in this subset. The regressor predicts numeric yield.

D+U improves mean unseen R² by 0.0373 (−0.4177 to −0.3804), with nine positive iteration differences and a paired Wilcoxon p of 0.0059. Mean unseen RMSE declines by 0.3864 yield points. Both unseen R² values are negative, so both models underperform the unseen test-set mean by that metric.

# Customer Churn Prediction

Predicting which bank customers are about to leave, and choosing the model by
what the business would do with the prediction rather than by accuracy alone.

**Data.** A bank customer churn dataset: credit score, geography, gender, age,
tenure, balance, number of products, credit card and active membership flags,
estimated salary. Roughly 20% of customers churned.

**Approach.**
1. Exploratory analysis of every feature against churn, written up cell by cell.
   Age, number of products, active membership and the German market stood out.
2. Feature engineering and standard scaling.
3. Logistic regression, random forest, AdaBoost and gradient boosting compared.
4. Random undersampling of the majority class to deal with the imbalance.

**Result.** Gradient boosting. The first model reached 0.87 accuracy but only
0.50 precision on the churners, meaning half of the customers flagged for a
retention campaign were not actually at risk. Since the cost of that model is
wasted campaign budget, the work went into precision: the final model reaches
**0.79 precision** on churners at 0.81 accuracy, trading away some recall.
Age, number of products and balance carry most of the signal.

**Run it.** Put the dataset in `data/` and open `churn_prediction.ipynb`.
Requires pandas, numpy, scikit-learn, imbalanced-learn, seaborn, matplotlib.

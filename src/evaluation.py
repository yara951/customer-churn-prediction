import pandas as pd
from sklearn.model_selection import cross_validate
def evaluation_model(pipeline, X, y, cv, scoring):

    results = cross_validate(
        estimator=pipeline,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    results_df = pd.DataFrame(results)

    summary = results_df.agg(["mean", "std"]).T

    return summary
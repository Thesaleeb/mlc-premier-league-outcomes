"""Fail if a review accidentally fits an estimator or requests predictions."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


@contextmanager
def block_model_calls():
    classes = [KMeans, ColumnTransformer, DummyClassifier, GradientBoostingClassifier,
               RandomForestClassifier, SimpleImputer, LogisticRegression, GridSearchCV,
               Pipeline, OneHotEncoder, StandardScaler, DecisionTreeClassifier]
    methods = ['fit', 'fit_transform', 'fit_predict', 'partial_fit', 'predict', 'predict_proba']
    with ExitStack() as stack:
        blocked_methods = []
        for cls in classes:
            for method in methods:
                if hasattr(cls, method):
                    blocked = stack.enter_context(patch.object(cls, method, side_effect=RuntimeError(
                        f'Forbidden during saved-evidence review: {cls.__name__}.{method}')))
                    blocked_methods.append(blocked)
        yield blocked_methods

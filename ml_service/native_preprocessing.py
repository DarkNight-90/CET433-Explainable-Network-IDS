"""Shared ordered, data-only categorical transform for native LightGBM."""

import numpy as np
import pandas as pd


class NativeCategories:
    def __init__(self, vocabulary, feature_columns):
        self.vocabulary = vocabulary
        self.feature_names_in_ = np.array(feature_columns)

    def transform(self, frame):
        return frame.assign(**{
            key: pd.Categorical(frame[key], categories=categories).codes.astype(float)
            for key, categories in self.vocabulary.items()
        }).replace({key: {-1: np.nan} for key in self.vocabulary})

    def get_feature_names_out(self):
        return self.feature_names_in_

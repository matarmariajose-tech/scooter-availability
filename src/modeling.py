from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def build_pipeline():
    num_features = ['temp', 'temp_felt', 'humidity', 'windspeed', 'co', 'hour_sin', 'hour_cos']
    cat_features = ['holiday', 'weather', 'weekday', 'season', 'is_weekend', 'month']
    
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ])
    
    model = RandomForestRegressor(random_state=42)
    
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', model)])
    return pipeline

def split_data(df, features, target):
    train_size = int(len(df) * 0.7)
    test_size = int(len(df) * 0.2)
    train = df.iloc[:train_size]
    test = df.iloc[train_size:train_size + test_size]
    holdout = df.iloc[train_size + test_size:]
    
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]
    X_holdout, y_holdout = holdout[features], holdout[target]
    
    return X_train, y_train, X_test, y_test, X_holdout, y_holdout

def train_and_evaluate(X_train, y_train, X_test, y_test, X_holdout, y_holdout):
    pipeline = build_pipeline()
    param_grid = {'model__n_estimators': [50, 100], 'model__max_depth': [10, 20]}
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='neg_mean_absolute_error')
    grid_search.fit(X_train, y_train)
    
    # Eval on Test
    y_pred_test = grid_search.predict(X_test)
    print("Test Metrics:")
    print(f"MAE: {mean_absolute_error(y_test, y_pred_test):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.2f}")
    print(f"R2: {r2_score(y_test, y_pred_test):.2f}")
    
    # Final Eval on Holdout
    y_pred_holdout = grid_search.predict(X_holdout)
    print("Holdout Metrics:")
    print(f"MAE: {mean_absolute_error(y_holdout, y_pred_holdout):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_holdout, y_pred_holdout)):.2f}")
    print(f"R2: {r2_score(y_holdout, y_pred_holdout):.2f}")
    
    return grid_search
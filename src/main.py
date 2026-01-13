from .data import load_and_clean_data
from .eda import perform_eda
from .modeling import split_data, train_and_evaluate

if __name__ == "__main__":
    # Load and clean data
    df = load_and_clean_data()
    
    # Perform EDA
    perform_eda(df)
    
    # Features and Target
    features = ['hour', 'holiday', 'weather', 'temp', 'temp_felt', 'humidity', 'windspeed', 'co',
                'year', 'month', 'day', 'weekday', 'is_weekend', 'season', 'hour_sin', 'hour_cos']
    target = 'type_ab'
    
    # Split data
    X_train, y_train, X_test, y_test, X_holdout, y_holdout = split_data(df, features, target)
    
    # Train and evaluate model
    model = train_and_evaluate(X_train, y_train, X_test, y_test, X_holdout, y_holdout)
    
    print("Analysis complete. Plots saved in outputs/. Model ready for predictions.")
    # For unseen: df_new = load_and_clean_data('new.csv'); preds = model.predict(df_new[features])
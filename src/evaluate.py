import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
import sys
import os

# adding src to path so we can import preprocess
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess


def load_model_and_data(model_path, data_path):
    # loading the best saved model and the original dataset
    # we use the saved model so evaluation is completely independent of training
    # this simulates real world deployment — model is trained once, evaluated separately

    print("Loading model and data...")
    model = tf.keras.models.load_model(model_path)

    # loading original dataframe for subgroup analysis
    # we need the original feature values (age, gender etc) to group patients
    df = pd.read_csv(data_path)

    # preprocessing data — same steps as training
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess(data_path)

    print("Model and data loaded successfully!")
    return model, df, X_test, y_test, scaler


def get_predictions(model, X_test, y_test):
    # getting predictions from the model on test set
    # converting back from 0-1 scale to actual percentages

    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred = y_pred_scaled.flatten() * 100
    y_actual = y_test * 100
    errors = y_pred - y_actual

    return y_actual, y_pred, errors


def overall_metrics(y_actual, y_pred):
    # calculating overall performance metrics
    # these give a high level summary of how well the model performs

    mse = mean_squared_error(y_actual, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_actual, y_pred)
    r2 = r2_score(y_actual, y_pred)

    print("\n" + "="*60)
    print("OVERALL MODEL PERFORMANCE ON TEST SET")
    print("="*60)
    print(f"MSE  (Mean Squared Error):       {mse:.4f}")
    print(f"RMSE (Root Mean Squared Error):  {rmse:.4f}%")
    print(f"MAE  (Mean Absolute Error):      {mae:.4f}%")
    print(f"R²   (R-squared Score):          {r2:.4f}")
    print(f"\nOn average predictions are off by {mae:.2f}%")
    print(f"Model explains {r2*100:.2f}% of variance in heart disease risk")

    return mse, rmse, mae, r2


def prediction_confidence_analysis(y_actual, y_pred):
    # checking what percentage of predictions fall within different error margins
    # this gives a practical, clinically interpretable measure of reliability
    # a doctor wants to know: "how often is this model within 1%, 2%, 5%?"

    errors = np.abs(y_pred - y_actual)

    within_1 = np.mean(errors <= 1.0) * 100
    within_2 = np.mean(errors <= 2.0) * 100
    within_5 = np.mean(errors <= 5.0) * 100

    print("\n" + "="*60)
    print("PREDICTION CONFIDENCE ANALYSIS")
    print("="*60)
    print(f"Predictions within 1% of actual:  {within_1:.2f}% of patients")
    print(f"Predictions within 2% of actual:  {within_2:.2f}% of patients")
    print(f"Predictions within 5% of actual:  {within_5:.2f}% of patients")

    return within_1, within_2, within_5


def risk_category_analysis(y_actual, y_pred, df):
    # splitting patients into three risk categories and checking model performance in each
    # this is important because a model might be accurate overall
    # but perform poorly for high risk patients — which is clinically dangerous

    # defining risk categories
    # low: 0-33%, medium: 33-66%, high: 66-100%
    categories = {
        'Low Risk (0-33%)': (y_actual <= 33),
        'Medium Risk (33-66%)': ((y_actual > 33) & (y_actual <= 66)),
        'High Risk (66-100%)': (y_actual > 66)
    }

    print("\n" + "="*60)
    print("PERFORMANCE BY RISK CATEGORY")
    print("="*60)

    results = {}
    for category, mask in categories.items():
        if mask.sum() > 0:
            cat_mae = mean_absolute_error(y_actual[mask], y_pred[mask])
            cat_r2 = r2_score(y_actual[mask], y_pred[mask])
            count = mask.sum()
            print(f"\n{category}:")
            print(f"  Patients: {count}")
            print(f"  MAE: {cat_mae:.4f}%")
            print(f"  R²:  {cat_r2:.4f}")
            results[category] = {'mae': cat_mae, 'r2': cat_r2, 'count': count}

    return results


def gender_subgroup_analysis(y_actual, y_pred, df):
    # checking if the model performs equally well for male and female patients
    # gender bias in medical AI is a real and important issue
    # a model that works well for men but poorly for women is clinically dangerous

    # getting gender values for test patients
    # test set is the last 1500 rows (15% of 10000)
    test_df = df.iloc[-1500:].reset_index(drop=True)

    print("\n" + "="*60)
    print("PERFORMANCE BY GENDER")
    print("="*60)

    results = {}
    for gender_val, gender_name in [(0, 'Female'), (1, 'Male')]:
        mask = test_df['GENDER'].values == gender_val
        if mask.sum() > 0:
            gender_mae = mean_absolute_error(y_actual[mask], y_pred[mask])
            gender_r2 = r2_score(y_actual[mask], y_pred[mask])
            count = mask.sum()
            print(f"\n{gender_name}:")
            print(f"  Patients: {count}")
            print(f"  MAE: {gender_mae:.4f}%")
            print(f"  R²:  {gender_r2:.4f}")
            results[gender_name] = {'mae': gender_mae, 'r2': gender_r2, 'count': count}

    return results


def age_group_analysis(y_actual, y_pred, df):
    # checking if the model performs equally well across different age groups
    # age is one of the most important factors in heart disease
    # we want to make sure the model isn't biased towards any age group

    test_df = df.iloc[-1500:].reset_index(drop=True)

    age_groups = {
        'Young (30-50)': (test_df['AGE'].values <= 50),
        'Middle (51-65)': ((test_df['AGE'].values > 50) & (test_df['AGE'].values <= 65)),
        'Older (66-79)': (test_df['AGE'].values > 65)
    }

    print("\n" + "="*60)
    print("PERFORMANCE BY AGE GROUP")
    print("="*60)

    results = {}
    for age_group, mask in age_groups.items():
        if mask.sum() > 0:
            age_mae = mean_absolute_error(y_actual[mask], y_pred[mask])
            age_r2 = r2_score(y_actual[mask], y_pred[mask])
            count = mask.sum()
            print(f"\n{age_group}:")
            print(f"  Patients: {count}")
            print(f"  MAE: {age_mae:.4f}%")
            print(f"  R²:  {age_r2:.4f}")
            results[age_group] = {'mae': age_mae, 'r2': age_r2, 'count': count}

    return results


def worst_predictions_analysis(y_actual, y_pred, df):
    # finding the 10 patients the model got most wrong
    # understanding where the model fails is just as important as knowing where it succeeds
    # these edge cases can reveal patterns the model hasn't learned well

    errors = np.abs(y_pred - y_actual)
    worst_indices = np.argsort(errors)[-10:][::-1]

    test_df = df.iloc[-1500:].reset_index(drop=True)

    print("\n" + "="*60)
    print("TOP 10 WORST PREDICTIONS")
    print("="*60)
    print(f"{'#':<4} {'Actual':>8} {'Predicted':>10} {'Error':>8} {'Age':>6} {'Gender':>8}")
    print("-"*50)

    for i, idx in enumerate(worst_indices):
        actual = y_actual[idx]
        predicted = y_pred[idx]
        error = errors[idx]
        age = test_df['AGE'].iloc[idx]
        gender = 'Male' if test_df['GENDER'].iloc[idx] == 1 else 'Female'
        print(f"{i+1:<4} {actual:>8.2f} {predicted:>10.2f} {error:>8.2f} {age:>6} {gender:>8}")


def residual_analysis(y_actual, y_pred):
    # plotting residuals (errors) against predicted values
    # in a well behaved model, residuals should be randomly scattered around 0
    # with no visible pattern
    # if there IS a pattern, it means the model is systematically wrong
    # for example — consistently overestimating high risk patients

    residuals = y_pred - y_actual

    plt.figure(figsize=(10, 5))
    plt.scatter(y_pred, residuals, alpha=0.3, color='steelblue', s=10)
    plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
    plt.title('Residual Analysis — Predicted vs Errors', fontweight='bold')
    plt.xlabel('Predicted Risk (%)')
    plt.ylabel('Residual (Predicted - Actual)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/residual_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Residual analysis plot saved!")


def subgroup_comparison_plot(risk_results, gender_results, age_results):
    # plotting MAE comparison across all subgroups in one clean chart
    # this makes it easy to spot if any group has significantly higher error

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # risk category comparison
    categories = list(risk_results.keys())
    maes = [risk_results[c]['mae'] for c in categories]
    short_labels = ['Low\n(0-33%)', 'Medium\n(33-66%)', 'High\n(66-100%)']
    axes[0].bar(short_labels, maes, color='steelblue', edgecolor='white')
    axes[0].set_title('MAE by Risk Category', fontweight='bold')
    axes[0].set_ylabel('MAE (%)')
    axes[0].grid(axis='y')

    # gender comparison
    genders = list(gender_results.keys())
    gender_maes = [gender_results[g]['mae'] for g in genders]
    axes[1].bar(genders, gender_maes, color=['tomato', 'steelblue'], edgecolor='white')
    axes[1].set_title('MAE by Gender', fontweight='bold')
    axes[1].set_ylabel('MAE (%)')
    axes[1].grid(axis='y')

    # age group comparison
    age_groups = list(age_results.keys())
    age_maes = [age_results[a]['mae'] for a in age_groups]
    short_age_labels = ['Young\n(30-50)', 'Middle\n(51-65)', 'Older\n(66-79)']
    axes[2].bar(short_age_labels, age_maes, color='steelblue', edgecolor='white')
    axes[2].set_title('MAE by Age Group', fontweight='bold')
    axes[2].set_ylabel('MAE (%)')
    axes[2].grid(axis='y')

    plt.suptitle('Model Performance Across Patient Subgroups', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/subgroup_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Subgroup comparison plot saved!")


def print_final_conclusion(mae, r2, within_1, within_2, risk_results, gender_results, age_results):
    # writing a clinical conclusion based on all the analysis
    # this translates technical numbers into meaningful clinical language
    # this is what separates a data scientist from a researcher who understands the domain

    # checking for gender bias
    gender_maes = [gender_results[g]['mae'] for g in gender_results]
    gender_diff = abs(gender_maes[0] - gender_maes[1])

    # checking for age bias
    age_maes = [age_results[a]['mae'] for a in age_results]
    age_diff = max(age_maes) - min(age_maes)

    # checking risk category performance
    risk_maes = {k: v['mae'] for k, v in risk_results.items()}
    worst_category = max(risk_maes, key=risk_maes.get)

    print("\n" + "="*60)
    print("FINAL CLINICAL CONCLUSION")
    print("="*60)
    print(f"""
The HeartWise model demonstrates strong predictive performance on 
the test set with an R² of {r2:.4f} and MAE of {mae:.2f}%, indicating 
that predictions are on average within {mae:.2f} percentage points 
of the actual heart disease risk.

Confidence Analysis:
{within_1:.1f}% of predictions fall within 1% of the actual value, 
and {within_2:.1f}% fall within 2%, suggesting high reliability 
for clinical screening purposes.

Subgroup Fairness:
Gender analysis shows a difference of {gender_diff:.4f}% MAE between 
male and female patients, indicating {"minimal gender bias." if gender_diff < 0.5 else "some gender bias that warrants attention."}

Age group analysis shows a maximum MAE difference of {age_diff:.4f}% 
across age groups, suggesting {"consistent performance across age groups." if age_diff < 1.0 else "some variation across age groups."}

Risk Category Performance:
The model shows slightly higher error in {worst_category} patients. 
This is expected as extreme risk values are less common in the 
training data. Further validation with real clinical data is 
recommended before deployment, particularly for high risk cases.

Limitations:
This model was developed on a synthetic dataset. While results 
are promising, real world performance may differ. Clinical 
validation on actual patient data from diverse populations 
is strongly recommended before any deployment.
    """)


if __name__ == "__main__":
    # making sure results folder exists
    os.makedirs('results', exist_ok=True)

    # loading model and data
    model, df, X_test, y_test, scaler = load_model_and_data(
        model_path='best_model.keras',
        data_path='data/heart_disease_risk.csv'
    )

    # getting predictions
    y_actual, y_pred, errors = get_predictions(model, X_test, y_test)

    # running all analyses
    mse, rmse, mae, r2 = overall_metrics(y_actual, y_pred)
    within_1, within_2, within_5 = prediction_confidence_analysis(y_actual, y_pred)
    risk_results = risk_category_analysis(y_actual, y_pred, df)
    gender_results = gender_subgroup_analysis(y_actual, y_pred, df)
    age_results = age_group_analysis(y_actual, y_pred, df)
    worst_predictions_analysis(y_actual, y_pred, df)

    # plotting
    residual_analysis(y_actual, y_pred)
    subgroup_comparison_plot(risk_results, gender_results, age_results)

    # final conclusion
    print_final_conclusion(mae, r2, within_1, within_2, risk_results, gender_results, age_results)

    print("\nEvaluation complete!")
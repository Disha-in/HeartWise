import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import sys
import os

# adding src to path so we can import preprocess
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess


def build_model(input_shape):
    # building the neural network architecture
    # input: 13 features
    # hidden layers: 64 -> 32 -> 16 neurons (getting smaller each time)
    # output: 1 neuron (predicting one risk percentage value)
    # sigmoid activation in output layer keeps prediction between 0 and 1

    model = keras.Sequential([

        # layer 1 — 64 neurons
        # input_shape tells the model how many features to expect (13)
        keras.layers.Dense(units=64, input_shape=(input_shape,), activation='relu'),
        keras.layers.BatchNormalization(),
        # dropout randomly switches off 20% of neurons during training
        # this forces the network to not rely too heavily on any single neuron
        # and helps prevent overfitting
        keras.layers.Dropout(0.2),

        # layer 2 — 32 neurons
        keras.layers.Dense(units=32, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.2),

        # layer 3 — 16 neurons
        keras.layers.Dense(units=16, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.2),

        # output layer — 1 neuron
        # sigmoid keeps the output strictly between 0 and 1
        # we multiply by 100 later to get the actual risk percentage
        keras.layers.Dense(units=1, activation='sigmoid')
    ])

    return model


def compile_model(model):
    # setting up how the model learns

    # adam optimizer — adjusts the learning rate automatically
    # learning rate 0.001 means weights move in small steps during updates
    # small steps = stable learning, less chance of overshooting
    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    # loss function — MSE (mean squared error)
    # this measures how far off the predictions are from actual values
    # the model tries to minimize this during training
    # we also track MAE (mean absolute error) as an extra metric
    # MAE is easier to interpret — it tells us the average error in percentage points
    model.compile(
        optimizer=optimizer,
        loss='mean_squared_error',
        metrics=['mean_absolute_error']
    )

    print(model.summary())
    return model


def train_model(model, X_train, y_train, X_val, y_val):
    # setting up callbacks — these run automatically during training

    # earlystopping — stops training if validation loss doesn't improve
    # patience=15 means we wait 15 epochs before giving up
    # this prevents the model from training too long and overfitting
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        mode='min',
        restore_best_weights=True,
        verbose=1
    )

    # modelcheckpoint — saves the best model during training
    # we save based on validation loss, not training loss
    # because we care about how well it performs on unseen data
    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath='best_model.keras',
        monitor='val_loss',
        save_best_only=True,
        mode='min',
        verbose=1
    )

    # training the model
    # epochs=150 — maximum number of times the model sees the full training data
    # batch_size=32 — 32 patients processed at a time before weights are updated
    # validation_data — model is evaluated on this after every epoch
    # callbacks — earlystopping and modelcheckpoint run after every epoch
    print("\nTraining started...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=32,
        callbacks=[early_stopping, model_checkpoint],
        verbose=1
    )

    print("\nTraining complete!")
    return history


def evaluate_model(model, X_test, y_test):
    # evaluating the final model on the test set
    # test set is completely unseen data — never used during training or validation
    # this gives us the most honest measure of real world performance

    # getting predictions
    y_pred_scaled = model.predict(X_test, verbose=0)

    # converting back from 0-1 scale to actual percentages (0-100)
    y_pred = y_pred_scaled.flatten() * 100
    y_actual = y_test * 100

    # calculating regression metrics
    mse = mean_squared_error(y_actual, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_actual, y_pred)
    r2 = r2_score(y_actual, y_pred)

    print("\n" + "="*50)
    print("MODEL EVALUATION ON TEST SET")
    print("="*50)
    print(f"MSE  (Mean Squared Error):       {mse:.4f}")
    print(f"RMSE (Root Mean Squared Error):  {rmse:.4f}%")
    print(f"MAE  (Mean Absolute Error):      {mae:.4f}%")
    print(f"R²   (R-squared Score):          {r2:.4f}")
    print("="*50)
    print(f"\nOn average the model's predictions are off by {mae:.2f}%")
    print(f"The model explains {r2*100:.2f}% of the variance in heart disease risk")

    return y_actual, y_pred, mse, rmse, mae, r2


def plot_training_history(history):
    # plotting training and validation loss over epochs
    # this helps us see if the model is learning properly
    # if training loss keeps going down but validation loss goes up = overfitting

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # loss plot
    axes[0].plot(history.history['loss'], label='Train Loss', color='steelblue')
    axes[0].plot(history.history['val_loss'], label='Validation Loss', color='tomato')
    axes[0].set_title('Training vs Validation Loss', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].legend()
    axes[0].grid(True)

    # MAE plot
    axes[1].plot(history.history['mean_absolute_error'], label='Train MAE', color='steelblue')
    axes[1].plot(history.history['val_mean_absolute_error'], label='Validation MAE', color='tomato')
    axes[1].set_title('Training vs Validation MAE', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE (%)')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Training history plot saved!")


def plot_predictions(y_actual, y_pred):
    # plotting actual vs predicted values
    # in a perfect model all points would fall on the diagonal line
    # the closer the points are to the line, the better the model

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # scatter plot — actual vs predicted
    axes[0].scatter(y_actual, y_pred, alpha=0.3, color='steelblue', s=10)
    axes[0].plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect prediction')
    axes[0].set_title('Actual vs Predicted Risk Percentage', fontweight='bold')
    axes[0].set_xlabel('Actual Risk (%)')
    axes[0].set_ylabel('Predicted Risk (%)')
    axes[0].legend()
    axes[0].grid(True)

    # error distribution — how far off are predictions
    errors = y_pred - y_actual
    axes[1].hist(errors, bins=50, color='steelblue', edgecolor='white')
    axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
    axes[1].set_title('Prediction Error Distribution', fontweight='bold')
    axes[1].set_xlabel('Prediction Error (%)')
    axes[1].set_ylabel('Count')
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('results/predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Predictions plot saved!")


if __name__ == "__main__":
    # creating results folder if it doesn't exist
    os.makedirs('results', exist_ok=True)

    # step 1 — preprocess the data
    print("Loading and preprocessing data...")
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess("data/heart_disease_risk.csv")

    # step 2 — build the model
    print("\nBuilding model...")
    model = build_model(input_shape=X_train.shape[1])

    # step 3 — compile the model
    print("\nCompiling model...")
    model = compile_model(model)

    # step 4 — train the model
    history = train_model(model, X_train, y_train, X_val, y_val)

    # step 5 — evaluate on test set
    y_actual, y_pred, mse, rmse, mae, r2 = evaluate_model(model, X_test, y_test)

    # step 6 — plot results
    plot_training_history(history)
    plot_predictions(y_actual, y_pred)

    print("\nAll done!")
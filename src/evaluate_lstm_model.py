# src/evaluate_lstm_model.py

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(history_path):
    history = pd.read_csv(history_path)

    plt.figure(figsize=(8, 5))
    plt.plot(history['loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('LSTM Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()


def evaluate_performance(history_path):
    history = pd.read_csv(history_path)
    final_train_loss = history['loss'].min()
    final_val_loss = history['val_loss'].min()

    print(f"Minimum Training Loss (MSE): {final_train_loss:.6f}")
    print(f"Minimum Validation Loss (MSE): {final_val_loss:.6f}")
    print(f"RMSE (Validation): {np.sqrt(final_val_loss):.6f}")


if __name__ == "__main__":
    history_path = 'models/lstm_training_history.csv'
    plot_loss_curves(history_path)
    evaluate_performance(history_path)

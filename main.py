from train import main as train_model
from utils import plot_results
import json

if __name__=='__main__':
    results=train_model()

    plot_results(results['GRU'],results['LSTM'])

    print("\n_________Summery__________")
    print(f"GRU Parameters {results['GRU']['Parameters']}")
    print(f"\nLSTM Parameters {results['LSTM']['Parameters']}")

    if results['GRU']['Parameters']>results['LSTM']['Parameters']:
        print("\nGRU is better than LSTM")
    else:
        print("\nLSTM is better than GRU")
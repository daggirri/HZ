import numpy as np
import matplotlib.pyplot as plt

ket_0 = np.array([[1], [0]], dtype = complex)
ket_1 = np.array([[0], [1]], dtype = complex)

H = 1/np.sqrt(2) * np.array([[1, 1], [1, -1]], dtype = complex)
I = np.array([[1, 0], [0, 1]], dtype = complex)

tens = np.kron(ket_0, ket_0)
BH = np.kron(H, I)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype = complex)

Bell = CNOT@BH@tens

probs = (np.abs(Bell) ** 2).flatten()

if __name__ == "__main__":
    samples = np.random.choice(['00', '01', '10', '11'], size = 1000, p = probs)

    labels, count = np.unique(samples, return_counts=True)

    plt.bar(labels, count)
    plt.show()
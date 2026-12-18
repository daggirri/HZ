import numpy as np
import matplotlib.pyplot as plt

H = 1/np.sqrt(2) * np.array([[1, 1], [1, -1]], dtype = complex)
I = np.array([[1, 0], [0, 1]], dtype = complex)

def create_zero_state(n_qubits):
    state = ket_0

    for _ in range(n_qubits - 1):
        state = np.kron(state, ket_0)

    return state  

def apply_single_qubit_gate(gate, target, n_qubits):
    if not isinstance(n_qubits, (int, np.integer)) or n_qubits < 1:
        raise ValueError("n_qubits must be positive")
    
    if not isinstance(target, (int, np.integer)) or not 0 <= target < n_qubits:
        raise ValueError("target must be from (0, ..., n_qubits - 1)")

    gate = np.asarray(gate, dtype=complex)

    if gate.shape != (2, 2):
        raise ValueError("entrance matrix must have shape (2, 2)")

    operator = np.array([[1]], dtype=complex)
    
    for i in range(n_qubits):
        if i == target:
            operator = np.kron(operator, gate)
        else:
            operator = np.kron(operator, np.eye(2, dtype=complex))

    return operator

ket_0 = np.array([[1], [0]], dtype = complex)
ket_1 = np.array([[0], [1]], dtype = complex)

tens = create_zero_state(2)
BH = np.kron(H, I)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype = complex)

Bell = CNOT@BH@tens

probs = (np.abs(Bell) ** 2).flatten()

if __name__ == "__main__":
    samples = np.random.choice(['00', '01', '10', '11'], size = 1000, p = probs)

    labels, count = np.unique(samples, return_counts=True)

    plt.bar(labels, count)
    plt.show()
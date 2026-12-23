import numpy as np
import matplotlib.pyplot as plt

ket_0 = np.array([[1], [0]], dtype = complex)
ket_1 = np.array([[0], [1]], dtype = complex)

p0 = ket_0 @ ket_0.conj().T
p1 = ket_1 @ ket_1.conj().T

H = 1/np.sqrt(2) * np.array([[1, 1], [1, -1]], dtype = complex)
I = np.array([[1, 0], [0, 1]], dtype = complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)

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

def build_cnot(control, target, n_qubits):
    if not isinstance(n_qubits, (int, np.integer)) or n_qubits < 2:
        raise ValueError("qubit number must be at least 2")
    
    if not isinstance(control, (int, np.integer)) or not 0 <= control < n_qubits:
        raise ValueError("wrong control index")

    if not isinstance(target, (int, np.integer)) or not 0 <= target < n_qubits:
        raise ValueError("wrong target index")

    if control == target:
        raise ValueError("control and target must be different")

    term_0 = np.array([[1]], dtype=complex)
    term_1 = np.array([[1]], dtype=complex)

    for i in range(n_qubits):
        if i == control:
            term_0 = np.kron(term_0, p0)
            term_1 = np.kron(term_1, p1)
        elif i == target:
            term_0 = np.kron(term_0, I)
            term_1 = np.kron(term_1, X)
        else:
            term_0 = np.kron(term_0, I)
            term_1 = np.kron(term_1, I)

    operator = term_0 + term_1

    return operator

def create_ghz_state(n_qubits):
    if not isinstance(n_qubits, (int, np.integer)) or n_qubits < 2:
        raise ValueError("qubit number must be at least 2")

    register = create_zero_state(n_qubits)
    h_0 = apply_single_qubit_gate(H, 0, n_qubits)
    register = h_0 @ register

    for i in range(1, n_qubits):
        cnot = build_cnot(0, i, n_qubits)
        register = cnot @ register

    return register

def measure_state(state, shots=1000, seed=None):
    if not isinstance(shots, (int, np.integer)) or shots < 1 or isinstance(shots, bool):
        raise ValueError("shots number must be positive integer")

    if not isinstance(state, np.ndarray):
        raise ValueError("state must be a vector")

    if state.ndim != 2 or state.shape[1] != 1:
        raise ValueError("state must be a column vector N x 1")

    dim = state.shape[0]
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError("state length must be at least 2 and be power of 2")

    probs = (np.abs(state) ** 2).flatten()
    total_prob = np.sum(probs)
    if not np.isclose(total_prob, 1.0):
        raise ValueError("state's probabilities sum must be equal 1")

    probs = probs / total_prob

    n_qubits = int(np.log2(dim))
    labels = [f"{i:0{n_qubits}b}" for i in range(dim)]

    rng = np.random.default_rng(seed)
    sample = rng.choice(labels, size=shots, p=probs)
    unique_labels, counts = np.unique(sample, return_counts=True)
    result = {str(label): int(count) for label, count in zip(unique_labels, counts)}

    return result

tens = create_zero_state(2)
BH = np.kron(H, I)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype = complex)

Bell = CNOT@BH@tens

if __name__ == "__main__":
    state = create_ghz_state(3)
    counts = measure_state(state, shots=1000)

    plt.bar(list(counts.keys()), list(counts.values()))
    plt.show()

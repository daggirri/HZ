import numpy as np
from simulator import H, I, probs, create_zero_state, apply_single_qubit_gate

def test_hadamard_unitary():
    h_dag= H.conj().T
    result = H @ h_dag
    assert np.allclose(result, I)

def test_bell_normalization():
    assert np.allclose(sum(probs),  1)

def test_bell_entanglement():
    assert np.allclose([probs[1], probs[2]], 0)

def test_create_zero_state():
    state = create_zero_state(3)
    assert state.shape == (8, 1)
    assert state[0] == 1.0
    assert sum(state[1:]) == 0, 0

def test_apply_single_qubit_gate():
    m1 = apply_single_qubit_gate(H, 0, 2)
    assert np.allclose(m1, np.kron(H, I))
    assert m1.shape == (4, 4)
    m2 = apply_single_qubit_gate(H, 1, 3)
    assert np.allclose(np.eye(8, dtype=complex), m2@m2.conj().T)
    assert np.allclose(m2, np.kron(np.kron(I, H), I))
    assert m2.shape == (8, 8)
import numpy as np
import pytest
from simulator import H, I, CNOT, Bell, create_zero_state, apply_single_qubit_gate, build_cnot, create_ghz_state, measure_state
def test_hadamard_unitary():
    h_dag= H.conj().T
    result = H @ h_dag
    assert np.allclose(result, I)

def test_bell_normalization():
    probs = (np.abs(Bell) ** 2).flatten()
    assert np.allclose(np.sum(probs), 1.0)

def test_bell_entanglement():
    probs = (np.abs(Bell) ** 2).flatten()
    assert np.allclose([probs[1], probs[2]], 0.0)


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

def test_build_cnot():
    ket_01 = np.array([[0], [1], [0], [0]], dtype=complex)
    ket_11 = np.array([[0], [0], [0], [1]], dtype=complex)
    ket_10 = np.array([[0], [0], [1], [0]], dtype=complex)

    u = build_cnot(0, 1, 2)
    assert np.allclose(u, CNOT)

    v = build_cnot(1, 0, 2)
    assert np.allclose(v @ ket_01, ket_11)
    assert np.allclose(v @ ket_10,ket_10)

    l = build_cnot(0, 1, 3)
    assert l.shape == (8, 8)
    assert np.allclose(np.eye(8, dtype=complex), l@l.conj().T)

def test_create_ghz_state():
    ghz2 = create_ghz_state(2)
    assert np.allclose(Bell, ghz2)
    
    ghz3 = create_ghz_state(3)
    assert ghz3.shape == (8, 1)
    assert np.allclose(np.sum(np.abs(ghz3) ** 2), 1.0)
    assert np.allclose(ghz3[0], 1 / np.sqrt(2))
    assert np.allclose(ghz3[-1], 1 / np.sqrt(2))
    assert np.allclose(ghz3[1:-1], 0.0)
    with pytest.raises(ValueError):
        create_ghz_state(1)

def test_measure_state():
    counts = measure_state(create_zero_state(3), shots=500)
    assert counts == {'000': 500}

    shots = 2000
    counts = measure_state(create_ghz_state(3), shots=shots, seed=42)
    assert sum(counts.values()) == shots
    assert set(counts.keys()) == {'000', '111'}
    assert np.isclose(counts['000'] / shots, 0.5, atol=0.05)

    counts1 = measure_state(create_ghz_state(3), shots=2000, seed=123)
    counts2 = measure_state(create_ghz_state(3), shots=2000, seed=123)
    assert counts1 == counts2

    counts = measure_state(create_zero_state(2))
    assert sum(counts.values()) == 1000

    with pytest.raises(ValueError):
        measure_state(create_zero_state(2), shots=0)

    with pytest.raises(ValueError):
        measure_state(create_zero_state(2), shots=True)

    with pytest.raises(ValueError):
        measure_state(create_zero_state(2), shots=False)

    with pytest.raises(ValueError):
        measure_state([[1], [0]])

    with pytest.raises(ValueError):
        measure_state(np.array([1, 0], dtype=complex))

    with pytest.raises(ValueError):
        measure_state(np.array([[1], [1], [1]], dtype=complex))

    with pytest.raises(ValueError):
        measure_state(np.array([[1], [1]], dtype=complex))

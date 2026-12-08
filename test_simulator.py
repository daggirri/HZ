import numpy as np
from simulator import H, I, probs, create_zero_state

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
    assert np.allclose(state.shape, (8, 1))
    assert np.allclose(state[0], 1.0)
    assert np.allclose(sum(state[1:]), 0.0)
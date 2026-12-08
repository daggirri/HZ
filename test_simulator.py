import numpy as np
from simulator import H, I, probs

def test_hadamard_unitary():
    h_dag= H.conj().T
    result = H @ h_dag
    assert np.allclose(result, I)

def test_bell_normalization():
    assert np.allclose(sum(probs),  1)

def test_bell_entanglement():
    assert np.allclose([probs[1], probs[2]], 0)
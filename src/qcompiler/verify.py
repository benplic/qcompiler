import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from .ir import LayoutMap

def build_permutation_matrix(final_layout: LayoutMap, num_qubits: int) -> np.ndarray:
    dim = 2 ** num_qubits
    perm = np.zeros((dim, dim), dtype=complex)
    for k_virt in range(dim):
        k_phys = 0
        for v in range(num_qubits):
            bit = (k_virt >> v) & 1
            p = final_layout.to_physical(v)
            k_phys |= (bit << p)
        perm[k_phys, k_virt] = 1.0
    return perm

def verify_equivalence(
    original_qc: QuantumCircuit,
    compiled_qc: QuantumCircuit,
    final_layout: LayoutMap,
    initial_layout: LayoutMap | None = None,
    atol: float = 1e-7,
) -> bool:
    u_orig = Operator(original_qc).data
    u_comp = Operator(compiled_qc).data
    num_qubits = original_qc.num_qubits

    init_layout = (
        initial_layout
        if initial_layout is not None
        else LayoutMap({i: i for i in range(num_qubits)})
    )
    p_init = build_permutation_matrix(init_layout, num_qubits)
    p_final = build_permutation_matrix(final_layout, num_qubits)

    u_expected = p_final @ u_orig @ p_init.T
    dim = 2 ** num_qubits
    fidelity = np.abs(np.trace(u_expected.conj().T @ u_comp)) / dim
    return bool(np.isclose(fidelity, 1.0, atol=atol))

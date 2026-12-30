import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from qcompiler.emitter import emit_qiskit_circuit
from qcompiler.hardware import HardwareTarget
from qcompiler.layout import compute_initial_layout, compute_trivial_layout
from qcompiler.parser import parse_qiskit_circuit
from qcompiler.routing import route_circuit
from qcompiler.synthesis import synthesize_circuit
from qcompiler.verify import build_permutation_matrix


def check(label: str, qc: QuantumCircuit, smart_layout: bool) -> None:
    hw = HardwareTarget.linear_4q(native_2q="cz")
    ir = parse_qiskit_circuit(qc, max_qubits=hw.num_qubits)
    ir.initial_layout = (
        compute_initial_layout(ir, hw) if smart_layout else compute_trivial_layout(ir)
    )
    routed = route_circuit(ir, hw)
    native = synthesize_circuit(routed, hw)
    comp = emit_qiskit_circuit(native)

    u_orig, u_comp = Operator(qc).data, Operator(comp).data
    init_layout = native.initial_layout if native.initial_layout else compute_trivial_layout(ir)
    p_final = build_permutation_matrix(native.final_layout, qc.num_qubits)
    p_init = build_permutation_matrix(init_layout, qc.num_qubits)
    u_exp = p_final @ u_orig @ p_init.T
    fid = float(np.abs(np.trace(u_exp.conj().T @ u_comp)) / (2 ** qc.num_qubits))

    init_map = native.initial_layout.v2p if native.initial_layout else None
    final_map = native.final_layout.v2p if native.final_layout else None
    print(f"{label:22s} fid={fid:.8f}  init={init_map}  final={final_map}")


qc1 = QuantumCircuit(4); qc1.h(0); qc1.ry(1.2, 1); qc1.t(2); qc1.x(3)
qc2 = QuantumCircuit(4); qc2.h(0); qc2.cx(0, 1)
qc3 = QuantumCircuit(4); qc3.h(0); qc3.cx(0, 3)

check("1) 1Q gates only", qc1, False)
check("2) Adj CX (0->1)", qc2, False)
check("3) Non-adj CX (0->3)", qc3, False)
check("4) Non-adj + layout", qc3, True)

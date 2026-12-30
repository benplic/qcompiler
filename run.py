from collections import Counter
from qiskit import QuantumCircuit

from qcompiler.hardware import HardwareTarget
from qcompiler.parser import parse_qiskit_circuit
from qcompiler.layout import compute_initial_layout
from qcompiler.routing import route_circuit
from qcompiler.synthesis import synthesize_circuit

# 1. Build a small test circuit with non-adjacent and 3-qubit gates
qc = QuantumCircuit(4)
qc.h(0)
qc.cx(0, 3)       # Non-adjacent on linear 0-1-2-3 -> triggers SWAP routing
qc.ccx(0, 1, 2)   # 3-qubit gate -> unrolled in parser
qc.rz(0.75, 3)

# 2. Run the passes you've built so far
hw = HardwareTarget.linear_4q(native_2q="cz")
print(str(qc))
ir = parse_qiskit_circuit(qc, max_qubits=hw.num_qubits)
ir.initial_layout = compute_initial_layout(ir, hw)
routed = route_circuit(ir, hw)
native = synthesize_circuit(routed, hw)

# 3. Inspect the output
print("Initial layout (v->p):", ir.initial_layout.v2p)
print("Final layout   (v->p):", native.final_layout.v2p)
print("Gate counts:", dict(Counter(op.name for op in native.ops)))
print(f"\nFirst 10 compiled ops (of {len(native.ops)} total):")
for op in native.ops[:10]:
    print(f"  {op.name:3s} qubits={op.qubits} params={op.params}")

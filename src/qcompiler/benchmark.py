from dataclasses import dataclass
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from .hardware import HardwareTarget

VIRTUAL_1Q_GATES = frozenset({"rz"})
NON_GATE_OPS = frozenset({"barrier", "delay", "snapshot"})

@dataclass
class BenchmarkMetrics:
    compiler: str
    depth: int
    total_gates: int
    two_q_gates: int
    estimated_fidelity: float
    pulse_depth: int = 0
    physical_1q_gates: int = 0
    virtual_rz_count: int = 0

    @property
    def one_q_gates(self) -> int:
        """Total native 1Q gates (physical + virtual) for backward compatibility."""
        return self.physical_1q_gates + self.virtual_rz_count


def evaluate_circuit(
    qc: QuantumCircuit,
    target: HardwareTarget,
    compiler: str,
) -> BenchmarkMetrics:
    """Compute native gate counts, total vs. pulse depth, and physical-pulse fidelity."""
    physical_1q_gates = 0
    virtual_rz_count = 0
    two_q_gates = 0
    qubit_layers = {q: 0 for q in qc.qubits}

    for inst in qc.data:
        name = inst.operation.name
        if name in NON_GATE_OPS:
            continue

        if len(inst.qubits) == 1:
            if name not in target.native_1q_gates:
                continue
            if name in VIRTUAL_1Q_GATES:
                virtual_rz_count += 1
                continue  # Virtual Z: zero-duration phase shift, zero pulse error
            physical_1q_gates += 1
        elif len(inst.qubits) == 2:
            if name not in target.native_2q_gates:
                continue
            two_q_gates += 1
        else:
            raise ValueError(f"Unexpected {len(inst.qubits)}-qubit op '{name}' in benchmark.")

        next_layer = max(qubit_layers[q] for q in inst.qubits) + 1
        for q in inst.qubits:
            qubit_layers[q] = next_layer

    total_gates = physical_1q_gates + virtual_rz_count + two_q_gates
    pulse_depth = max(qubit_layers.values(), default=0)
    estimated_fidelity = (
        ((1.0 - target.error_1q) ** physical_1q_gates)
        * ((1.0 - target.error_2q) ** two_q_gates)
    )

    return BenchmarkMetrics(
        compiler=compiler,
        depth=qc.depth(),
        total_gates=total_gates,
        two_q_gates=two_q_gates,
        estimated_fidelity=estimated_fidelity,
        pulse_depth=pulse_depth,
        physical_1q_gates=physical_1q_gates,
        virtual_rz_count=virtual_rz_count,
    )

def run_qiskit_transpiler(qc: QuantumCircuit, target: HardwareTarget, opt_level: int) -> QuantumCircuit:
    # Build bidirectional edge list for Qiskit's directed CouplingMap
    directed_edges = [(u, v) for u, v in target.edges] + [(v, u) for u, v in target.edges]
    cmap = CouplingMap(directed_edges)
    basis = list(target.native_1q_gates | target.native_2q_gates)
    return transpile(qc, coupling_map=cmap, basis_gates=basis, optimization_level=opt_level, seed_transpiler=42)

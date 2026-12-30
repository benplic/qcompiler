import math
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.synthesis.qft import synth_qft_full
from qiskit.circuit.library import QFT, MCMTGate, ZGate

from qcompiler.benchmark import BenchmarkMetrics, evaluate_circuit, run_qiskit_transpiler
from qcompiler.emitter import emit_qiskit_circuit
from qcompiler.hardware import HardwareTarget
from qcompiler.layout import compute_initial_layout
from qcompiler.parser import parse_qiskit_circuit
from qcompiler.routing import route_circuit
from qcompiler.synthesis import synthesize_circuit
from qcompiler.verify import verify_equivalence


def build_4q_grover_circuit() -> QuantumCircuit:
    """Construct a 4-qubit Grover iteration marking |1111> with all-to-all multi-controlled gates."""
    qc = QuantumCircuit(4)
    qc.h(range(4))

    # Oracle marking |1111>: multi-controlled Z across all 4 qubits
    qc.append(MCMTGate(ZGate(), num_ctrl_qubits=3, num_target_qubits=1), [0, 1, 2, 3])

    # Grover Diffusion Operator: H^4 -> X^4 -> MCZ -> X^4 -> H^4
    qc.h(range(4))
    qc.x(range(4))
    qc.append(MCMTGate(ZGate(), num_ctrl_qubits=3, num_target_qubits=1), [0, 1, 2, 3])
    qc.x(range(4))
    qc.h(range(4))
    return qc


def build_4q_qpe_circuit(phase_theta: float = 0.375) -> QuantumCircuit:
    """Construct a 4-qubit QPE circuit (3 counting qubits + 1 eigenstate qubit)."""
    qc = QuantumCircuit(4)
    qc.x(3)               # Prepare eigenstate |1> on q3
    qc.h([0, 1, 2])       # Superposition on counting register

    # Controlled-U^(2^k) phase kickbacks from eigenstate q3 onto q0, q1, q2
    for idx, ctrl in enumerate([0, 1, 2]):
        qc.cp(2 * math.pi * phase_theta * (2 ** idx), ctrl, 3)

    # Inverse QFT on counting register (introduces SWAPs and cross-qubit controlled phases)
    qc.append(synth_qft_full(num_qubits=3, inverse=True, do_swaps=True), [0, 1, 2])
    return qc


def compile_with_qcompiler(qc: QuantumCircuit, target: HardwareTarget) -> tuple[QuantumCircuit, bool]:
    """Run the full custom compilation pipeline and verify unitary equivalence."""
    ir = parse_qiskit_circuit(qc, max_qubits=target.num_qubits)
    ir.initial_layout = compute_initial_layout(ir, target)
    routed = route_circuit(ir, target)
    native = synthesize_circuit(routed, target)
    compiled = emit_qiskit_circuit(native)

    if native.final_layout is None:
        raise RuntimeError("Missing final_layout after synthesis.")
    valid = verify_equivalence(
        qc,
        compiled,
        final_layout=native.final_layout,
        initial_layout=native.initial_layout,
    )
    return compiled, valid


def plot_benchmark_results(
    results: dict[str, list[BenchmarkMetrics]],
    output_path: str = "benchmark_results.png",
) -> None:
    """Save a 3-panel bar chart comparing depth, 2Q gate count, and estimated fidelity."""
    circuit_names = list(results.keys())
    compiler_names = [m.compiler for m in next(iter(results.values()))]
    x = np.arange(len(circuit_names))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    panels = [
        ("pulse_depth", "Pulse Depth (excl. virtual Rz)", None),
        ("two_q_gates", "2Q Gate Count (lower is better)", None),
        ("estimated_fidelity", "Estimated Fidelity (physical pulses)", (0.0, 1.05)),
    ]

    for ax, (attr, title, ylim) in zip(axes, panels):
        for idx, comp_name in enumerate(compiler_names):
            offset = (idx - (len(compiler_names) - 1) / 2) * width
            values = [
                next(getattr(m, attr) for m in results[name] if m.compiler == comp_name)
                for name in circuit_names
            ]
            bars = ax.bar(x + offset, values, width, label=comp_name)
            fmt = "{:.3f}" if attr == "estimated_fidelity" else "{:.0f}"
            ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=3, fontsize=8)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(circuit_names)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if ylim is not None:
            ax.set_ylim(*ylim)

    axes[0].legend()
    fig.suptitle("4-Qubit Linear Topology Benchmark: qcompiler vs. Qiskit", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    target = HardwareTarget.linear_4q(native_2q="cz")
    workloads = [
        ("4Q Grover", build_4q_grover_circuit()),
        ("4Q QPE", build_4q_qpe_circuit()),
    ]

    print(
        f"{'Circuit':<12} {'Compiler':<12} {'Depth':>6} {'PDepth':>6} "
        f"{'Total':>6} {'Phys1Q':>6} {'vRz':>5} {'2Q':>4} {'Est. Fid':>10} {'Valid':>6}"
    )
    print("-" * 82)

    all_results: dict[str, list[BenchmarkMetrics]] = {}
    for circuit_name, qc in workloads:
        ours, valid = compile_with_qcompiler(qc, target)
        q1 = run_qiskit_transpiler(qc, target, opt_level=1)
        q3 = run_qiskit_transpiler(qc, target, opt_level=3)

        metrics_list = [
            evaluate_circuit(ours, target, "qcompiler"),
            evaluate_circuit(q1, target, "Qiskit O1"),
            evaluate_circuit(q3, target, "Qiskit O3"),
        ]
        all_results[circuit_name] = metrics_list

        for metrics, ok_str in zip(metrics_list, [str(valid), "-", "-"]):
            print(
                f"{circuit_name:<12} {metrics.compiler:<12} {metrics.depth:>6} "
                f"{metrics.pulse_depth:>6} {metrics.total_gates:>6} "
                f"{metrics.physical_1q_gates:>6} {metrics.virtual_rz_count:>5} "
                f"{metrics.two_q_gates:>4} {metrics.estimated_fidelity:>10.4f} {ok_str:>6}"
            )


    output_path = "benchmark_results.png"
    plot_benchmark_results(all_results, output_path=output_path)
    print(f"\nSaved comparison plot to {output_path}")


if __name__ == "__main__":
    main()
